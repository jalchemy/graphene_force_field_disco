"""Phase 1 end-to-end data audit, raw-STEM refinement, motif/trajectory extraction, and Digital Twin."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from gffd.compute import init_jax
from gffd.digital_twin import generate_digital_twin_benchmark
from gffd.io import load_raw_stem_dataset, save_refined_dataset
from gffd.motifs import summarize_motif_statistics
from gffd.plotting import (
    plot_calibration_and_unwarping,
    plot_digital_twin_validation,
    plot_drift_and_trajectories,
    plot_partial_rdfs_and_motifs,
    plot_stem_motif_overlay,
)
from gffd.preprocessing import preprocess_all_frames
from gffd.trajectories import track_si_trajectories


def main() -> None:
    jax_info = init_jax()
    print(f"JAX initialized: v{jax_info['jax_version']} | backend={jax_info['backend']} | x64={jax_info['x64_enabled']}")

    results_dir = Path("results/phase1")
    fig_dir = results_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    print("1. Loading raw STEM stack and coordinates...")
    stem_stack, coords_by_frame = load_raw_stem_dataset("project_info/data")

    print("2. Running drift registration, JAX 2D Gaussian refinement, HAADF audit, and unwarping...")
    frame_records, prep_summary = preprocess_all_frames(stem_stack, coords_by_frame)

    print("3. Classifying C/Si motifs and computing hole-corrected partial RDFs...")
    motif_ids_by_frame, motif_summary = summarize_motif_statistics(frame_records)
    for fidx, mids in motif_ids_by_frame.items():
        frame_records[fidx]["motif_id"] = mids

    print("4. Tracking Si trajectories and transitions across 50 frames...")
    traj_summary = track_si_trajectories(frame_records, motif_ids_by_frame)

    print("5. Generating JAX 3D Digital Twin STEM benchmark...")
    twin_out = generate_digital_twin_benchmark()

    # Save refined dataset (.npz)
    save_refined_dataset(
        results_dir / "refined_dataset.npz",
        frame_records,
        metadata={
            "A_per_px": prep_summary["calibration_dcnn"]["A_per_px"],
            "unwarp_matrix_A_per_px": prep_summary["calibration_dcnn"]["unwarp_matrix_A_per_px"],
            "train_frames": list(range(35)),
            "val_frames": list(range(35, 50)),
        },
    )

    # Save Digital Twin benchmark (.npz) and truth (.json)
    twin_payload = {
        "pos_relaxed_3d": twin_out["pos_relaxed_3d"],
        "species": twin_out["species"],
        "is_pinned": twin_out["is_pinned"],
        "frames_3d": twin_out["frames_3d"],
        "r_grid_A": twin_out["r_grid_A"],
        "u_sic_true_eV": twin_out["u_sic_true_eV"],
        "f_sic_true_eV_A": twin_out["f_sic_true_eV_A"],
        "u_cc_true_eV": twin_out["u_cc_true_eV"],
        "f_cc_true_eV_A": twin_out["f_cc_true_eV_A"],
    }
    for t, arr in twin_out["frames_obs_2d"].items():
        twin_payload[f"obs2d_f{t:03d}"] = arr
    for t, arr in twin_out["frames_clean_2d"].items():
        twin_payload[f"clean2d_f{t:03d}"] = arr
    np.savez_compressed(results_dir / "digital_twin_benchmark.npz", **twin_payload)

    with open(results_dir / "digital_twin_truth.json", "w") as f:
        json.dump(twin_out["truth"], f, indent=2)

    audit_summary = {
        "jax": jax_info,
        "preprocessing": prep_summary,
        "motifs": motif_summary,
        "trajectories": traj_summary,
        "digital_twin_truth": twin_out["truth"],
    }
    with open(results_dir / "audit_summary.json", "w") as f:
        json.dump(audit_summary, f, indent=2)

    print("6. Generating 5 diagnostic figures...")
    plot_calibration_and_unwarping(prep_summary, frame_records, fig_dir / "01_calibration_and_unwarping.png")
    plot_partial_rdfs_and_motifs(motif_summary, fig_dir / "02_partial_rdfs_and_motifs.png")
    plot_stem_motif_overlay(stem_stack[0], frame_records[0], motif_ids_by_frame[0], fig_dir / "03_stem_motif_overlay_f0.png", frame_idx=0)
    plot_drift_and_trajectories(prep_summary, traj_summary, fig_dir / "04_drift_and_trajectories.png")
    plot_digital_twin_validation(twin_out, fig_dir / "05_digital_twin_validation.png")

    cal_d = prep_summary["calibration_dcnn"]
    nz = prep_summary["localization_noise"]
    ha = prep_summary["haadf_and_gaussian_audit"]
    print("\n=== PHASE 1 SUMMARY ===")
    print(f"Pixel scale (calibrated): {cal_d['A_per_px']:.5f} A/px (FOV = {cal_d['fov_nm']:.3f} nm vs nominal 16.0 nm)")
    print(f"Scan anisotropy (metric-tensor unwarp): {100*cal_d['anisotropy_before']:.3f}% -> {100*cal_d['anisotropy_after']:.4f}%")
    print(f"C-C 1st NN std: DCNN={nz['cc_bond_std_dcnn_A']:.4f} A vs single-patch Gauss={nz['cc_bond_std_gauss_A']:.4f} A (primary={nz['primary_pos_source']})")
    print(f"HAADF Z-contrast (100% coverage): Si/C={ha['si_to_c_haadf_ratio']:.2f}x, high-Z Si={100*ha['si_high_z_fraction']:.1f}%, halo-masked C candidates={ha['undercoord_si_with_halo_c_candidate']}/{ha['undercoord_si_checked_for_halo_c']}")
    print(f"CRLB median: C={nz['crlb_c_median_A']:.4f} A, Si={nz['crlb_si_median_A']:.4f} A | temporal upper sigma={nz['temporal_jitter_upper_sigma_A']:.4f} A")
    print(f"Motif counts (50 frames): {motif_summary['motif_counts']}")
    for m in ["Si_C3_interior", "Si_C4_interior", "Si_C2_edge", "Si_C1_edge"]:
        st = motif_summary["sic_bond_stats_A"][m]
        print(f"  {m:15s}: n_bonds={st['count']:4d}, median={st['median']:.4f} A, mean={st['mean']:.4f} A, std={st['std']:.4f} A")
    print(f"Trajectories: {traj_summary['n_tracks_total']} tracks, {traj_summary['n_matched_steps']} steps, step med={traj_summary['step_disp_median_A']:.3f} A, jumps(>={traj_summary['jump_threshold_A']}A)={100*traj_summary['jump_fraction']:.1f}%")
    dt = twin_out["truth"]
    print(f"Digital Twin: {dt['n_atoms']} atoms, Si-C3 buckling <|z|>={dt['si_c3_buckling_z_mean_A']:.3f} A, 3D bond={dt['si_c3_3d_bond_mean_A']:.3f} A, 2D proj={dt['si_c3_2d_proj_bond_mean_A']:.3f} A")


if __name__ == "__main__":
    main()
