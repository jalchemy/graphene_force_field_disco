"""Phase 3 orchestrator: benchmark v1 vs v2 across Tracks A-G, 3D Consensus, and interactive dashboard."""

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
    compute_twin_calibrated_weights,
)
from gffd.methods.elastic_dipole import run_track_d, run_track_d_v2
from gffd.methods.force_balance import run_track_c, run_track_c_v2
from gffd.methods.ibi_bondorder import run_track_b, run_track_b_v2
from gffd.methods.langevin_msm import run_track_f, run_track_f_v2
from gffd.methods.latent3d_symbolic import run_track_g, run_track_g_v2
from gffd.methods.pmf_deconv import run_track_a, run_track_a_v2
from gffd.methods.score_matching import run_track_e, run_track_e_v2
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


def _timed_call(fn, *args, **kwargs) -> TrackResult:
    t0 = time.perf_counter()
    res: TrackResult = fn(*args, **kwargs)
    dt = float(time.perf_counter() - t0)
    res.runtime_s = dt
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
    res_a.variant = "v1"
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
    )
    res_c = _timed_call(run_track_c, train_frames, dataset_name, kbt_ref_eV=kbt_eff)
    res_d = _timed_call(run_track_d, train_frames, dataset_name)
    res_e = _timed_call(run_track_e, train_frames, dataset_name)
    res_f = _timed_call(run_track_f, train_frames, val_frames, dataset_name, kbt_eff_eV=kbt_eff)
    res_g = _timed_call(
        run_track_g,
        train_frames,
        dataset_name,
        kbt_eff_eV=kbt_eff,
        sigma_loc_A=sigma_loc_A,
        reference_f_sic=res_a.f_sic_eV_A,
    )

    results = [res_a, res_b, res_c, res_d, res_e, res_f, res_g]
    for res in results:
        res.variant = "v1"
        kbt_eval = res.kbt_eff_eV if res.kbt_eff_eV is not None else kbt_eff
        _evaluate_result(res, val_frames, kbt_eval, sigma_loc_A, truth_dict, truth_curves)
        print(
            f"  [v1] {res.track_id}: r0={res.r0_sic_A:.4f} A | k={res.k_sic_eV_A2:.2f} | "
            f"W1={res.heldout_w1_sic_A:.4f} | t={res.runtime_s:.2f}s"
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
    )
    z_est = float(res_b.buckling_z_A or 0.60)
    res_c = _timed_call(run_track_c_v2, train_frames, dataset_name, z_buckling_A=z_est)
    res_d = _timed_call(run_track_d_v2, train_frames, dataset_name)
    res_e = _timed_call(run_track_e_v2, train_frames, dataset_name, kbt_ref_eV=kbt_eff)
    res_f = _timed_call(
        run_track_f_v2,
        train_frames,
        val_frames,
        dataset_name,
        kbt_eff_eV=kbt_eff,
        sigma_loc_A=sigma_loc_A,
    )
    # Pass Track B 3D force curve as clean physical reference for symbolic BIC discovery
    res_g = _timed_call(
        run_track_g_v2,
        train_frames,
        dataset_name,
        kbt_eff_eV=kbt_eff,
        sigma_loc_A=sigma_loc_A,
        reference_f_sic=res_b.f_sic_eV_A,
    )

    results = [res_a, res_b, res_c, res_d, res_e, res_f, res_g]
    for res in results:
        res.variant = "v2"
        kbt_eval = res.kbt_eff_eV if res.kbt_eff_eV is not None else kbt_eff
        _evaluate_result(res, val_frames, kbt_eval, sigma_loc_A, truth_dict, truth_curves)
        print(
            f"  [v2] {res.track_id}: r0={res.r0_sic_A:.4f} A | k={res.k_sic_eV_A2:.2f} | "
            f"W1={res.heldout_w1_sic_A:.4f} | t={res.runtime_s:.2f}s"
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

    dt_train, dt_val, truth_dict, truth_curves = load_digital_twin_blind()
    sigma_dt = float(truth_dict["params"]["sigma_loc_A"])
    twin_v1, _ = _run_v1_suite("digital_twin", dt_train, dt_val, sigma_dt, truth_dict, truth_curves)
    twin_v2, kbt_dt = _run_v2_suite("digital_twin", dt_train, dt_val, sigma_dt, truth_dict, truth_curves)

    twin_weights = compute_twin_calibrated_weights(twin_v2)
    print(f"\nTwin-calibrated 3D consensus weights: { {k: round(v, 3) for k, v in twin_weights.items()} }")

    twin_cons, twin_cons_summary = build_consensus_force_field(
        twin_v2, dataset_name="digital_twin", twin_weights=twin_weights
    )
    _evaluate_result(twin_cons, dt_val, kbt_dt, sigma_dt, truth_dict, truth_curves)
    print(
        f"  [Cons-3D] digital_twin: r0={twin_cons.r0_sic_A:.4f}±{twin_cons.r0_sic_err_A:.4f} A | "
        f"k={twin_cons.k_sic_eV_A2:.2f}±{twin_cons.k_sic_err_eV_A2:.2f} | "
        f"|dr0|={twin_cons.twin_r0_err_A:.4f} | dk={twin_cons.twin_k_rel_err:.3f} | "
        f"F_RMSE={twin_cons.twin_force_rmse_eV_A:.3f}"
    )

    stem_train, stem_val, _ = load_stem_split()
    sigma_stem = 0.038
    stem_v1, _ = _run_v1_suite("real_stem", stem_train, stem_val, sigma_stem)
    stem_v2, kbt_stem = _run_v2_suite("real_stem", stem_train, stem_val, sigma_stem)
    stem_cons, stem_cons_summary = build_consensus_force_field(
        stem_v2, dataset_name="real_stem", twin_weights=twin_weights
    )
    _evaluate_result(stem_cons, stem_val, kbt_stem, sigma_stem)
    print(
        f"  [Cons-3D] real_stem: r0={stem_cons.r0_sic_A:.4f}±{stem_cons.r0_sic_err_A:.4f} A | "
        f"k={stem_cons.k_sic_eV_A2:.2f}±{stem_cons.k_sic_err_eV_A2:.2f} eV/A^2 | "
        f"De={stem_cons.de_sic_eV:.2f}±{stem_cons.de_sic_err_eV:.2f} eV | "
        f"z={stem_cons.buckling_z_A:.3f} A | W1={stem_cons.heldout_w1_sic_A:.4f} A"
    )

    all_results = twin_v1 + twin_v2 + [twin_cons] + stem_v1 + stem_v2 + [stem_cons]
    records = [r.to_summary_dict() for r in all_results]
    with open(out_dir / "comparison_v1_v2.json", "w") as f:
        json.dump(records, f, indent=2)

    consensus_all = {"digital_twin": twin_cons_summary, "real_stem": stem_cons_summary}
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
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "comparison_v1_v2.csv", index=False)

    curves_bundle = _save_curves_bundle(all_results, out_dir / "curves_v1_v2.npz")

    print("\nGenerating Phase 3 summary figures and interactive HTML dashboard...")
    plot_v1_vs_v2_improvements(
        twin_v1, twin_v2, stem_v1, stem_v2, fig_dir / "01_v1_vs_v2_improvements.png"
    )
    plot_consensus_3d_potential_and_forces(
        twin_v2,
        twin_cons,
        stem_v2,
        stem_cons,
        truth_dict,
        truth_curves,
        fig_dir / "02_consensus_3d_potential_and_forces.png",
    )
    plot_accuracy_vs_compute_pareto(
        twin_v1,
        twin_v2,
        twin_cons,
        stem_v1,
        stem_v2,
        stem_cons,
        fig_dir / "03_accuracy_vs_compute_pareto.png",
    )
    dash_path = build_interactive_dashboard(
        records=records,
        curves_dict=curves_bundle,
        consensus_summary=consensus_all,
        truth_dict=truth_dict,
        truth_curves=truth_curves,
        output_html=out_dir / "dashboard.html",
    )
    print(f"Phase 3 complete. Dashboard saved to {dash_path}")


if __name__ == "__main__":
    main()
