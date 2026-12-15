"""Phase 3 orchestrator: benchmark v1 vs v2 vs v3 across Tracks A-G, 3D Consensus, and interactive dashboard."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from gffd.compute import init_jax
from gffd.dashboard import build_interactive_dashboard
from gffd.methods.base import (
    TrackResult,
    load_digital_twin_blind,
    load_stem_split,
    score_against_heldout,
    score_against_twin,
)
from gffd.methods.consensus import (
    build_consensus_force_field,
    build_consensus_force_field_v3,
    compute_parameter_specific_twin_weights,
    compute_twin_calibrated_weights,
)
from gffd.methods.elastic_dipole import run_track_d, run_track_d_v2, run_track_d_v3
from gffd.methods.force_balance import run_track_c, run_track_c_v2, run_track_c_v3
from gffd.methods.ibi_bondorder import run_track_b, run_track_b_v2, run_track_b_v3
from gffd.methods.langevin_msm import run_track_f, run_track_f_v2, run_track_f_v3
from gffd.methods.latent3d_symbolic import run_track_g, run_track_g_v2, run_track_g_v3
from gffd.methods.pmf_deconv import run_track_a, run_track_a_v2, run_track_a_v3
from gffd.methods.score_matching import run_track_e, run_track_e_v2, run_track_e_v3
from gffd.plotting_phase3 import (
    plot_accuracy_vs_compute_pareto,
    plot_consensus_3d_potential_and_forces,
    plot_v1_vs_v2_improvements,
)


def _evaluate_result(
    res: TrackResult,
    val_frames: dict[int, dict[str, np.ndarray]],
    kbt_eval_eV: float,
    sigma_loc_A: float,
    truth_dict: dict[str, Any] | None = None,
    truth_curves: dict[str, np.ndarray] | None = None,
) -> TrackResult:
    w1_sic, w1_cc = score_against_heldout(
        res, val_frames, kbt_eval_eV=kbt_eval_eV, sigma_loc_A=sigma_loc_A
    )
    res.heldout_w1_sic_A = w1_sic
    res.heldout_w1_cc_A = w1_cc
    if truth_dict is not None and truth_curves is not None:
        r0_err, k_rel_err, f_rmse = score_against_twin(res, truth_dict, truth_curves)
        res.twin_r0_err_A = r0_err
        res.twin_k_rel_err = k_rel_err
        res.twin_force_rmse_eV_A = f_rmse
    return res


def _timed_call(fn, *args, deps: list[TrackResult] | None = None, **kwargs) -> TrackResult:
    """Execute a track function, storing both self_runtime_s and cumulative pipeline runtime_s."""
    t0 = time.perf_counter()
    res: TrackResult = fn(*args, **kwargs)
    self_dt = float(time.perf_counter() - t0)
    res.self_runtime_s = self_dt
    dep_dt = sum(
        float(d.self_runtime_s if d.self_runtime_s is not None else d.runtime_s)
        for d in (deps or [])
    )
    res.runtime_s = float(self_dt + dep_dt)
    res.extras["self_runtime_s"] = self_dt
    res.extras["pipeline_runtime_s"] = res.runtime_s
    return res


def _run_v1_suite(
    dataset_name: str,
    train_frames: dict[int, dict[str, np.ndarray]],
    val_frames: dict[int, dict[str, np.ndarray]],
    sigma_loc_A: float,
    truth_dict: dict[str, Any] | None = None,
    truth_curves: dict[str, np.ndarray] | None = None,
) -> tuple[list[TrackResult], float]:
    print(f"\n--- Running v1 baselines on [{dataset_name}] ---")
    res_a = _timed_call(run_track_a, train_frames, dataset_name, sigma_loc_A=sigma_loc_A)
    kbt_eff = float(res_a.kbt_eff_eV or 0.20)
    m_a = res_a.extras["bic_comparison"]["morse"]
    pmf_init = (m_a["r0"], m_a["de"], m_a["alpha"])

    res_b = _timed_call(
        run_track_b,
        train_frames,
        dataset_name,
        kbt_eff_eV=kbt_eff,
        pmf_init_params=pmf_init,
        sigma_loc_A=sigma_loc_A,
        deps=[res_a],
    )
    res_c = _timed_call(run_track_c, train_frames, dataset_name, kbt_ref_eV=kbt_eff)
    res_d = _timed_call(run_track_d, train_frames, dataset_name)
    res_e = _timed_call(run_track_e, train_frames, dataset_name)
    res_f = _timed_call(
        run_track_f, train_frames, val_frames, dataset_name, kbt_eff_eV=kbt_eff, deps=[res_a]
    )
    res_g = _timed_call(
        run_track_g,
        train_frames,
        dataset_name,
        kbt_eff_eV=kbt_eff,
        sigma_loc_A=sigma_loc_A,
        reference_f_sic=res_a.f_sic_eV_A,
        deps=[res_a],
    )

    results = [res_a, res_b, res_c, res_d, res_e, res_f, res_g]
    for res in results:
        res.variant = "v1"
        kbt_eval = res.kbt_eff_eV if res.kbt_eff_eV is not None else kbt_eff
        _evaluate_result(res, val_frames, kbt_eval, sigma_loc_A, truth_dict, truth_curves)
        print(
            f"  [v1] {res.track_id}: r0={res.r0_sic_A:.4f} A | k={res.k_sic_eV_A2:.2f} | "
            f"W1={res.heldout_w1_sic_A:.4f} | t_self={res.self_runtime_s:.2f}s | t_pipe={res.runtime_s:.2f}s"
        )
    return results, kbt_eff


def _run_v2_suite(
    dataset_name: str,
    train_frames: dict[int, dict[str, np.ndarray]],
    val_frames: dict[int, dict[str, np.ndarray]],
    sigma_loc_A: float,
    truth_dict: dict[str, Any] | None = None,
    truth_curves: dict[str, np.ndarray] | None = None,
) -> tuple[list[TrackResult], float]:
    print(f"\n--- Running v2 refined tracks on [{dataset_name}] ---")
    res_a = _timed_call(run_track_a_v2, train_frames, dataset_name, sigma_loc_A=sigma_loc_A)
    kbt_eff = float(res_a.kbt_eff_eV or 0.19)

    res_b = _timed_call(
        run_track_b_v2,
        train_frames,
        dataset_name,
        kbt_eff_eV=kbt_eff,
        sigma_loc_A=sigma_loc_A,
        deps=[res_a],
    )
    z_est = float(res_b.buckling_z_A or 0.60)
    res_c = _timed_call(run_track_c_v2, train_frames, dataset_name, z_buckling_A=z_est, deps=[res_a, res_b])
    res_d = _timed_call(run_track_d_v2, train_frames, dataset_name)
    res_e = _timed_call(run_track_e_v2, train_frames, dataset_name, kbt_ref_eV=kbt_eff, deps=[res_a])
    res_f = _timed_call(
        run_track_f_v2,
        train_frames,
        val_frames,
        dataset_name,
        kbt_eff_eV=kbt_eff,
        sigma_loc_A=sigma_loc_A,
        deps=[res_a],
    )
    res_g = _timed_call(
        run_track_g_v2,
        train_frames,
        dataset_name,
        kbt_eff_eV=kbt_eff,
        sigma_loc_A=sigma_loc_A,
        reference_f_sic=res_b.f_sic_eV_A,
        deps=[res_a, res_b],
    )

    results = [res_a, res_b, res_c, res_d, res_e, res_f, res_g]
    for res in results:
        res.variant = "v2"
        kbt_eval = res.kbt_eff_eV if res.kbt_eff_eV is not None else kbt_eff
        _evaluate_result(res, val_frames, kbt_eval, sigma_loc_A, truth_dict, truth_curves)
        print(
            f"  [v2] {res.track_id}: r0={res.r0_sic_A:.4f} A | k={res.k_sic_eV_A2:.2f} | "
            f"W1={res.heldout_w1_sic_A:.4f} | t_self={res.self_runtime_s:.2f}s | t_pipe={res.runtime_s:.2f}s"
        )
    return results, kbt_eff


def _run_v3_suite(
    dataset_name: str,
    train_frames: dict[int, dict[str, np.ndarray]],
    val_frames: dict[int, dict[str, np.ndarray]],
    sigma_loc_A: float,
    truth_dict: dict[str, Any] | None = None,
    truth_curves: dict[str, np.ndarray] | None = None,
) -> tuple[list[TrackResult], float]:
    print(f"\n--- Running v3 upgraded tracks on [{dataset_name}] ---")
    res_a = _timed_call(run_track_a_v3, train_frames, dataset_name, sigma_loc_A=sigma_loc_A)
    kbt_eff = float(res_a.kbt_eff_eV or 0.19)

    res_b = _timed_call(
        run_track_b_v3,
        train_frames,
        dataset_name,
        kbt_eff_eV=kbt_eff,
        sigma_loc_A=sigma_loc_A,
        deps=[res_a],
    )
    # Track C v3 and Track D v3 are fully standalone and temperature-free
    res_c = _timed_call(run_track_c_v3, train_frames, dataset_name, sigma_loc_A=sigma_loc_A)
    res_d = _timed_call(run_track_d_v3, train_frames, dataset_name)
    res_e = _timed_call(run_track_e_v3, train_frames, dataset_name, kbt_ref_eV=kbt_eff, deps=[res_a])
    res_f = _timed_call(
        run_track_f_v3,
        train_frames,
        val_frames,
        dataset_name,
        kbt_eff_eV=kbt_eff,
        sigma_loc_A=sigma_loc_A,
        deps=[res_a],
    )
    # Track G v3 uses Track A kBT_eff and Track D temperature-free (r0, k) anchor
    res_g = _timed_call(
        run_track_g_v3,
        train_frames,
        dataset_name,
        kbt_eff_eV=kbt_eff,
        sigma_loc_A=sigma_loc_A,
        r0_prior_A=res_d.r0_sic_A,
        r0_prior_err_A=res_d.r0_sic_err_A,
        k_prior_eV_A2=res_d.k_sic_eV_A2,
        k_prior_err_eV_A2=res_d.k_sic_err_eV_A2,
        deps=[res_a, res_d],
    )

    results = [res_a, res_b, res_c, res_d, res_e, res_f, res_g]
    for res in results:
        res.variant = "v3"
        kbt_eval = res.kbt_eff_eV if res.kbt_eff_eV is not None else kbt_eff
        _evaluate_result(res, val_frames, kbt_eval, sigma_loc_A, truth_dict, truth_curves)
        print(
            f"  [v3] {res.track_id}: r0={res.r0_sic_A:.4f} A | k={res.k_sic_eV_A2:.2f} | De={res.de_sic_eV:.2f} | "
            f"W1={res.heldout_w1_sic_A:.4f} | t_self={res.self_runtime_s:.2f}s | t_pipe={res.runtime_s:.2f}s"
        )
    return results, kbt_eff


def _save_curves_bundle(results: list[TrackResult], out_npz: Path) -> dict[str, np.ndarray]:
    bundle: dict[str, np.ndarray] = {}
    for res in results:
        key = f"{res.dataset}_{res.track_id}_{res.variant}"
        bundle[f"{key}_r"] = res.r_grid_A
        bundle[f"{key}_u_sic"] = res.u_sic_eV
        bundle[f"{key}_f_sic"] = res.f_sic_eV_A
        bundle[f"{key}_u_cc"] = res.u_cc_eV
        bundle[f"{key}_f_cc"] = res.f_cc_eV_A
    np.savez(out_npz, **bundle)
    return bundle


def main() -> None:
    jax_info = init_jax()
    print(f"JAX initialized: v{jax_info['jax_version']} | backend={jax_info['backend']} | x64={jax_info['x64_enabled']}")

    out_dir = Path("results/phase3")
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # --- 1. Digital Twin Suite (v1, v2, v3 + Consensus) ---
    dt_train, dt_val, truth_dict, truth_curves = load_digital_twin_blind()
    sigma_dt = float(truth_dict["params"]["sigma_loc_A"])
    twin_v1, _ = _run_v1_suite("digital_twin", dt_train, dt_val, sigma_dt, truth_dict, truth_curves)
    twin_v2, kbt_dt2 = _run_v2_suite("digital_twin", dt_train, dt_val, sigma_dt, truth_dict, truth_curves)
    twin_v3, kbt_dt3 = _run_v3_suite("digital_twin", dt_train, dt_val, sigma_dt, truth_dict, truth_curves)

    twin_w_v2 = compute_twin_calibrated_weights(twin_v2)
    twin_cons_v2, twin_cons_sum_v2 = build_consensus_force_field(
        twin_v2, dataset_name="digital_twin", twin_weights=twin_w_v2
    )
    _evaluate_result(twin_cons_v2, dt_val, kbt_dt2, sigma_dt, truth_dict, truth_curves)

    twin_w_v3 = compute_parameter_specific_twin_weights(twin_v3)
    print(f"\nTwin-calibrated v3 parameter weights (r0/k/de/z): { {k: {t: round(v, 3) for t, v in d.items()} for k, d in twin_w_v3.items()} }")
    twin_cons_v3, twin_cons_sum_v3 = build_consensus_force_field_v3(
        twin_v3, dataset_name="digital_twin", twin_param_weights=twin_w_v3
    )
    _evaluate_result(twin_cons_v3, dt_val, kbt_dt3, sigma_dt, truth_dict, truth_curves)
    print(
        f"  [Cons-v3] digital_twin: r0={twin_cons_v3.r0_sic_A:.4f}±{twin_cons_v3.r0_sic_err_A:.4f} A | "
        f"k={twin_cons_v3.k_sic_eV_A2:.2f}±{twin_cons_v3.k_sic_err_eV_A2:.2f} | De={twin_cons_v3.de_sic_eV:.2f} | "
        f"|dr0|={twin_cons_v3.twin_r0_err_A:.4f} | F_RMSE={twin_cons_v3.twin_force_rmse_eV_A:.3f} | "
        f"t_pipe={twin_cons_v3.runtime_s:.2f}s (agg={twin_cons_v3.self_runtime_s:.3f}s)"
    )

    # --- 2. Real HAADF-STEM Suite (v1, v2, v3 + Consensus) ---
    stem_train, stem_val, _ = load_stem_split()
    sigma_stem = 0.038
    stem_v1, _ = _run_v1_suite("real_stem", stem_train, stem_val, sigma_stem)
    stem_v2, kbt_st2 = _run_v2_suite("real_stem", stem_train, stem_val, sigma_stem)
    stem_v3, kbt_st3 = _run_v3_suite("real_stem", stem_train, stem_val, sigma_stem)

    stem_cons_v2, stem_cons_sum_v2 = build_consensus_force_field(
        stem_v2, dataset_name="real_stem", twin_weights=twin_w_v2
    )
    _evaluate_result(stem_cons_v2, stem_val, kbt_st2, sigma_stem)

    stem_cons_v3, stem_cons_sum_v3 = build_consensus_force_field_v3(
        stem_v3, dataset_name="real_stem", twin_param_weights=twin_w_v3
    )
    _evaluate_result(stem_cons_v3, stem_val, kbt_st3, sigma_stem)
    print(
        f"  [Cons-v3] real_stem: r0={stem_cons_v3.r0_sic_A:.4f}±{stem_cons_v3.r0_sic_err_A:.4f} A | "
        f"k={stem_cons_v3.k_sic_eV_A2:.2f}±{stem_cons_v3.k_sic_err_eV_A2:.2f} eV/A^2 | "
        f"De={stem_cons_v3.de_sic_eV:.2f}±{stem_cons_v3.de_sic_err_eV:.2f} eV | z={stem_cons_v3.buckling_z_A:.3f} A | "
        f"W1={stem_cons_v3.heldout_w1_sic_A:.4f} A | t_pipe={stem_cons_v3.runtime_s:.2f}s (agg={stem_cons_v3.self_runtime_s:.3f}s)"
    )

    all_results = (
        twin_v1 + twin_v2 + twin_v3 + [twin_cons_v2, twin_cons_v3]
        + stem_v1 + stem_v2 + stem_v3 + [stem_cons_v2, stem_cons_v3]
    )
    records = [r.to_summary_dict() for r in all_results]
    with open(out_dir / "comparison_v1_v2.json", "w") as f:
        json.dump(records, f, indent=2)

    consensus_all = {
        "digital_twin": twin_cons_sum_v2,
        "real_stem": stem_cons_sum_v2,
        "digital_twin_v3": twin_cons_sum_v3,
        "real_stem_v3": stem_cons_sum_v3,
    }
    with open(out_dir / "consensus_summary.json", "w") as f:
        json.dump(consensus_all, f, indent=2)

    rows = []
    for r in all_results:
        rows.append(
            {
                "dataset": r.dataset,
                "track": r.track_id,
                "variant": r.variant,
                "3d": r.is_3d_deprojected,
                "r0_sic_A": round(r.r0_sic_A, 4),
                "k_sic_eV_A2": round(r.k_sic_eV_A2, 2),
                "de_sic_eV": round(r.de_sic_eV, 3),
                "fmax_sic_eV_A": round(r.fmax_sic_eV_A, 3),
                "buckling_z_A": round(r.buckling_z_A, 3) if r.buckling_z_A is not None else None,
                "heldout_w1_sic_A": round(r.heldout_w1_sic_A, 4) if r.heldout_w1_sic_A is not None else None,
                "heldout_ks_sic": round(float(r.extras.get("heldout_ks_sic", 0.0)), 4),
                "heldout_nll_sic": round(float(r.extras.get("heldout_nll_sic", 0.0)), 4),
                "twin_r0_err_A": round(r.twin_r0_err_A, 4) if r.twin_r0_err_A is not None else None,
                "twin_k_rel_err": round(r.twin_k_rel_err, 3) if r.twin_k_rel_err is not None else None,
                "twin_force_rmse_eV_A": round(r.twin_force_rmse_eV_A, 3) if r.twin_force_rmse_eV_A is not None else None,
                "runtime_s": round(r.runtime_s, 3),
                "self_runtime_s": round(r.self_runtime_s if r.self_runtime_s is not None else r.runtime_s, 3),
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "comparison_v1_v2_v3.csv", index=False)
    df.to_csv(out_dir / "comparison_v1_v2.csv", index=False)

    curves_bundle = _save_curves_bundle(all_results, out_dir / "curves_v1_v2.npz")

    print("\nGenerating Phase 3 summary figures and interactive HTML dashboard...")
    plot_v1_vs_v2_improvements(
        twin_v1,
        twin_v2,
        stem_v1,
        stem_v2,
        fig_dir / "01_v1_vs_v2_improvements.png",
        twin_v3=twin_v3,
        stem_v3=stem_v3,
    )
    plot_consensus_3d_potential_and_forces(
        twin_v3,
        twin_cons_v3,
        stem_v3,
        stem_cons_v3,
        truth_dict,
        truth_curves,
        fig_dir / "02_consensus_3d_potential_and_forces.png",
    )
    plot_accuracy_vs_compute_pareto(
        twin_v1,
        twin_v2,
        twin_cons_v3,
        stem_v1,
        stem_v2,
        stem_cons_v3,
        fig_dir / "03_accuracy_vs_compute_pareto.png",
        twin_v3=twin_v3,
        stem_v3=stem_v3,
    )
    dash_path = build_interactive_dashboard(
        records=records,
        curves_dict=curves_bundle,
        consensus_summary=consensus_all,
        truth_dict=truth_dict,
        truth_curves=truth_curves,
        output_html=out_dir / "dashboard.html",
    )
    print(f"Phase 3 v1/v2/v3 benchmark complete. Dashboard saved to {dash_path}")


if __name__ == "__main__":
    main()
