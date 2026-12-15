"""Phase 2 orchestrator: breadth-first evaluation of Tracks A-G on Digital Twin & Real STEM."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from gffd.compute import init_jax
from gffd.methods.base import (
    TrackResult,
    load_digital_twin_blind,
    load_stem_split,
    score_against_heldout,
    score_against_twin,
)
from gffd.methods.elastic_dipole import run_track_d
from gffd.methods.force_balance import run_track_c
from gffd.methods.ibi_bondorder import run_track_b
from gffd.methods.langevin_msm import run_track_f
from gffd.methods.latent3d_symbolic import run_track_g
from gffd.methods.pmf_deconv import run_track_a
from gffd.methods.score_matching import run_track_e
from gffd.plotting_phase2 import (
    plot_digital_twin_blind_recovery,
    plot_dynamics_and_latent3d_summary,
    plot_left_field_mechanics_deepdive,
    plot_real_stem_all_tracks_comparison,
)


def _run_suite_on_dataset(
    dataset_name: str,
    train_frames: dict[int, dict[str, np.ndarray]],
    val_frames: dict[int, dict[str, np.ndarray]],
    sigma_loc_A: float,
    truth_dict: dict[str, Any] | None = None,
    truth_curves: dict[str, np.ndarray] | None = None,
) -> list[TrackResult]:
    print(f"\n--- Running Tracks A-G on [{dataset_name}] ---")

    print("  Track A: Deconvolved Boltzmann PMF...")
    res_a = run_track_a(train_frames, dataset_name, sigma_loc_A=sigma_loc_A)
    kbt_eff = float(res_a.kbt_eff_eV or 0.20)
    m_a = res_a.extras["bic_comparison"]["morse"]
    pmf_init = (m_a["r0"], m_a["de"], m_a["alpha"])

    print("  Track B: Many-Body IBI & 3D Forward-Projection Inversion...")
    res_b = run_track_b(train_frames, dataset_name, kbt_eff_eV=kbt_eff, pmf_init_params=pmf_init, sigma_loc_A=sigma_loc_A)

    print("  Track C: Athermal Force Balance (Graphene-as-Dynamometer) & YBG...")
    res_c = run_track_c(train_frames, dataset_name, kbt_ref_eV=kbt_eff)

    print("  Track D: Eshelby / Kanzaki Elastic Dipole Inversion...")
    res_d = run_track_d(train_frames, dataset_name)

    print("  Track E: E(2)-Invariant Denoising Score Matching (JAX/Equinox)...")
    res_e = run_track_e(train_frames, dataset_name)

    print("  Track F: Overdamped Langevin Force Matching & MSM...")
    res_f = run_track_f(train_frames, val_frames, dataset_name, kbt_eff_eV=kbt_eff)

    print("  Track G: Hierarchical Latent-3D Bayesian & Symbolic Discovery...")
    # Feed Track C dynamometer or Track A force to symbolic BIC discovery
    res_g = run_track_g(
        train_frames,
        dataset_name,
        kbt_eff_eV=kbt_eff,
        sigma_loc_A=sigma_loc_A,
        reference_f_sic=res_a.f_sic_eV_A,
    )

    results = [res_a, res_b, res_c, res_d, res_e, res_f, res_g]
    for res in results:
        kbt_eval = res.kbt_eff_eV if res.kbt_eff_eV is not None else kbt_eff
        w1_sic, w1_cc = score_against_heldout(res, val_frames, kbt_eval_eV=kbt_eval, sigma_loc_A=sigma_loc_A)
        res.heldout_w1_sic_A = w1_sic
        res.heldout_w1_cc_A = w1_cc
        if truth_dict is not None and truth_curves is not None:
            r0_err, k_rel_err, f_rmse = score_against_twin(res, truth_dict, truth_curves)
            res.twin_r0_err_A = r0_err
            res.twin_k_rel_err = k_rel_err
            res.twin_force_rmse_eV_A = f_rmse

    return results


def main() -> None:
    jax_info = init_jax()
    print(f"JAX initialized: v{jax_info['jax_version']} | backend={jax_info['backend']} | x64={jax_info['x64_enabled']}")

    out_dir = Path("results/phase2")
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    dt_train, dt_val, truth_dict, truth_curves = load_digital_twin_blind()
    twin_results = _run_suite_on_dataset(
        "digital_twin",
        dt_train,
        dt_val,
        sigma_loc_A=float(truth_dict["params"]["sigma_loc_A"]),
        truth_dict=truth_dict,
        truth_curves=truth_curves,
    )

    stem_train, stem_val, _ = load_stem_split()
    stem_results = _run_suite_on_dataset(
        "real_stem",
        stem_train,
        stem_val,
        sigma_loc_A=0.038,
    )

    all_results = twin_results + stem_results
    summaries = [r.to_summary_dict() for r in all_results]
    with open(out_dir / "scoreboard.json", "w") as f:
        json.dump(summaries, f, indent=2)

    rows = []
    for r in all_results:
        rows.append(
            {
                "dataset": r.dataset,
                "track": r.track_id,
                "name": r.name,
                "3d": r.is_3d_deprojected,
                "t_free": r.temperature_free,
                "r0_sic_A": round(r.r0_sic_A, 4),
                "k_sic_eV_A2": round(r.k_sic_eV_A2, 2),
                "de_sic_eV": round(r.de_sic_eV, 3),
                "fmax_sic_eV_A": round(r.fmax_sic_eV_A, 3),
                "r0_cc_A": round(r.r0_cc_A, 4),
                "kbt_eff_eV": round(r.kbt_eff_eV, 4) if r.kbt_eff_eV is not None else None,
                "buckling_z_A": round(r.buckling_z_A, 3) if r.buckling_z_A is not None else None,
                "heldout_w1_sic_A": round(r.heldout_w1_sic_A, 4) if r.heldout_w1_sic_A is not None else None,
                "twin_r0_err_A": round(r.twin_r0_err_A, 4) if r.twin_r0_err_A is not None else None,
                "twin_k_rel_err": round(r.twin_k_rel_err, 3) if r.twin_k_rel_err is not None else None,
                "twin_f_rmse": round(r.twin_force_rmse_eV_A, 3) if r.twin_force_rmse_eV_A is not None else None,
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "scoreboard.csv", index=False)

    curves_payload: dict[str, np.ndarray] = {}
    for r in all_results:
        curves_payload.update(r.to_curve_dict())
    np.savez_compressed(out_dir / "track_curves.npz", **curves_payload)

    print("\n=== PHASE 2 BREADTH-FIRST SCOREBOARD ===")
    print(df.to_string(index=False))

    print("\nGenerating Phase 2 comparative figures...")
    plot_digital_twin_blind_recovery(twin_results, truth_dict, truth_curves, fig_dir / "01_digital_twin_blind_recovery.png")
    plot_real_stem_all_tracks_comparison(stem_results, fig_dir / "02_real_stem_all_tracks_comparison.png")
    plot_left_field_mechanics_deepdive(stem_results[2], stem_results[3], fig_dir / "03_left_field_mechanics_deepdive.png")
    plot_dynamics_and_latent3d_summary(stem_results[5], stem_results[6], fig_dir / "04_dynamics_and_latent3d_summary.png")
    print("Done.")


if __name__ == "__main__":
    main()
