"""Publication-quality plotting helpers for Phase 1 STEM audit and validation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _style():
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "font.size": 10,
        }
    )


def plot_calibration_and_unwarping(
    summary: dict[str, Any],
    frame_records: dict[int, dict[str, np.ndarray]],
    out_path: Path,
) -> None:
    """Figure 1: C-C lattice calibration, metric-tensor unwarping, and HAADF Z-contrast audit."""
    _style()
    cal = summary["calibration_dcnn"]
    haadf = summary["haadf_and_gaussian_audit"]
    noise = summary["localization_noise"]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))

    # Panel A: Sector bond lengths before vs after metric-tensor affine unwarping
    ax = axes[0]
    x = np.arange(3)
    w = 0.35
    b_raw = np.array(cal["sector_medians_px_before"]) * cal["A_per_px"]
    b_unw = np.array(cal["sector_medians_A_after"])
    ax.bar(x - w / 2, b_raw, width=w, label="Isotropic scale only", color="#94A3B8")
    ax.bar(x + w / 2, b_unw, width=w, label="Metric-tensor unwarped", color="#2563EB")
    ax.axhline(1.42, color="#DC2626", ls="--", lw=1.2, label="Graphene 1.420 Å")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{a:.0f}°" for a in cal["sector_angles_deg"]])
    ax.set_ylim(1.38, 1.45)
    ax.set_ylabel("Median C–C Bond Length (Å)")
    ax.set_title(
        f"Scan Anisotropy: {100*cal['anisotropy_before']:.2f}% → {100*cal['anisotropy_after']:.3f}%"
    )
    ax.legend(fontsize=8, loc="lower right")

    # Panel B: C-C 1st-NN bond histogram (unwarped DCNN vs single-patch Gaussian)
    ax = axes[1]
    from scipy.spatial import cKDTree

    d_dcnn, d_gauss = [], []
    for fidx in range(0, 50, 2):
        rec = frame_records[fidx]
        for arr_key, bucket in [("pos_A", d_dcnn), ("gauss_A", d_gauss)]:
            c_pos = rec[arr_key][rec["species"] == 0]
            pairs = cKDTree(c_pos).query_pairs(r=1.72, output_type="ndarray")
            if len(pairs):
                dd = np.linalg.norm(c_pos[pairs[:, 1]] - c_pos[pairs[:, 0]], axis=1)
                bucket.append(dd[dd > 1.12])
    bins = np.linspace(1.15, 1.70, 56)
    ax.hist(np.concatenate(d_gauss), bins=bins, density=True, alpha=0.45, color="#94A3B8", label=f"Single-patch Gauss (σ={noise['cc_bond_std_gauss_A']:.3f} Å)")
    ax.hist(np.concatenate(d_dcnn), bins=bins, density=True, alpha=0.60, color="#2563EB", label=f"Unwarped DCNN (σ={noise['cc_bond_std_dcnn_A']:.3f} Å)")
    ax.axvline(1.42, color="#DC2626", ls="--", lw=1.2)
    ax.set_xlabel("C–C 1st-NN Distance (Å)")
    ax.set_ylabel("Probability Density")
    ax.set_title("Contextual DCNN vs Single-Patch Gaussian")
    ax.legend(fontsize=8)

    # Panel C: Unbiased 100%-coverage smoothed HAADF Z-contrast intensities
    ax = axes[2]
    ints_c = np.concatenate([frame_records[f]["haadf_int"][frame_records[f]["species"] == 0] for f in frame_records])
    ints_si = np.concatenate([frame_records[f]["haadf_int"][frame_records[f]["species"] == 1] for f in frame_records])
    abins = np.linspace(0, max(np.quantile(ints_si, 0.99), 0.55), 45)
    ax.hist(ints_c, bins=abins, density=True, alpha=0.6, color="#3B82C4", label=f"C (med={haadf['c_haadf_int_median']:.3f})")
    ax.hist(ints_si, bins=abins, density=True, alpha=0.6, color="#EA580C", label=f"Si (med={haadf['si_haadf_int_median']:.3f})")
    ax.axvline(haadf["si_int_floor"], color="#7F1D1D", ls=":", lw=1.5, label=f"Si Z-floor ({100*haadf['si_high_z_fraction']:.1f}% pass)")
    ax.set_xlabel("Smoothed HAADF Intensity (σ=1.2 px)")
    ax.set_ylabel("Density")
    ax.set_title(f"HAADF Z-Contrast Ratio Si/C = {haadf['si_to_c_haadf_ratio']:.2f}×")
    ax.legend(fontsize=8)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_partial_rdfs_and_motifs(motif_summary: dict[str, Any], out_path: Path) -> None:
    """Figure 2: Hole-corrected partial RDFs (train vs held-out) and Si motif stratification."""
    _style()
    rdf_tr = motif_summary["rdf_train"]
    rdf_va = motif_summary["rdf_val"]
    r = np.array(rdf_tr["r_A"])

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))

    ax = axes[0]
    ax.plot(r, rdf_tr["g_cc"], color="#1D4ED8", lw=1.6, label="C–C Train (0–34)")
    ax.plot(r, rdf_va["g_cc"], color="#60A5FA", lw=1.3, ls="--", label="C–C Val (35–49)")
    for mult, lbl in [(1.0, "r1"), (np.sqrt(3), "√3 r1"), (2.0, "2 r1")]:
        ax.axvline(1.42 * mult, color="#DC2626", ls=":", alpha=0.6, lw=1.0)
    ax.axhline(1.0, color="gray", ls="-", alpha=0.4, lw=0.8)
    ax.set_xlim(0.8, 7.5)
    ax.set_xlabel("r (Å)")
    ax.set_ylabel("g_CC(r)")
    ax.set_title("Partial RDF: C–C (Train vs Held-Out)")
    ax.legend(fontsize=8)

    ax = axes[1]
    ax.plot(r, rdf_tr["g_sic"], color="#C2410C", lw=1.6, label="Si–C Train (0–34)")
    ax.plot(r, rdf_va["g_sic"], color="#FB923C", lw=1.3, ls="--", label="Si–C Val (35–49)")
    ax.axhline(1.0, color="gray", ls="-", alpha=0.4, lw=0.8)
    ax.axvspan(1.61, 1.78, color="#FED7AA", alpha=0.35, label="DFT 2D/3D Si–C range")
    ax.set_xlim(0.8, 7.5)
    ax.set_xlabel("r (Å)")
    ax.set_ylabel("g_SiC(r)")
    ax.set_title("Partial RDF: Si–C (Train vs Held-Out)")
    ax.legend(fontsize=8)

    ax = axes[2]
    motifs = ["Si_C3_interior", "Si_C4_interior", "Si_C2_edge", "Si_C1_edge"]
    labels = ["Si-C3\n(buckled)", "Si-C4\n(planar)", "Si-C2\n(edge)", "Si-C1\n(edge)"]
    meds = [motif_summary["sic_bond_stats_A"][m]["median"] for m in motifs]
    q25 = [motif_summary["sic_bond_stats_A"][m].get("q25", np.nan) for m in motifs]
    q75 = [motif_summary["sic_bond_stats_A"][m].get("q75", np.nan) for m in motifs]
    cnts = [motif_summary["sic_bond_stats_A"][m]["count"] for m in motifs]
    yerr = np.array([[m - l for m, l in zip(meds, q25)], [u - m for m, u in zip(meds, q75)]])
    xp = np.arange(len(motifs))
    ax.bar(xp, meds, yerr=np.nan_to_num(yerr), capsize=5, color=["#EA580C", "#0D9488", "#6366F1", "#8B5CF6"], alpha=0.85)
    ax.axhspan(1.62, 1.69, color="#FDBA74", alpha=0.25, label="2D-proj Si-C3 (DFT)")
    ax.axhspan(1.73, 1.80, color="#99F6E4", alpha=0.25, label="3D Si-C3 / Si-C4 (DFT)")
    for xi, med, n in zip(xp, meds, cnts):
        if np.isfinite(med):
            ax.text(xi, med + 0.02, f"n={n}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(xp)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(1.3, 2.05)
    ax.set_ylabel("Si–C 1st-NN Bond Length (Å)")
    ax.set_title("Si–C Bond Length by Motif (Median ± IQR)")
    ax.legend(fontsize=7.5, loc="lower right")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_stem_motif_overlay(
    stem_img: np.ndarray,
    rec: dict[str, np.ndarray],
    motif_ids: np.ndarray,
    out_path: Path,
    frame_idx: int = 0,
) -> None:
    """Figure 3: Raw STEM frame overlaid with refined C/Si atoms colored by local motif."""
    _style()
    fig, ax = plt.subplots(figsize=(7.5, 7.5))
    ax.imshow(stem_img, cmap="gray")
    px = rec["refined_px"]
    sp = rec["species"]

    c_bulk = (sp == 0) & (motif_ids == 0)
    c_def = (sp == 0) & (motif_ids != 0)
    ax.scatter(px[c_bulk, 1], px[c_bulk, 0], s=8, c="#60A5FA", alpha=0.55, label=f"C bulk ({c_bulk.sum()})")
    ax.scatter(px[c_def, 1], px[c_def, 0], s=14, c="#FACC15", alpha=0.85, label=f"C defect/near-Si ({c_def.sum()})")

    si_specs = [
        (10, "#EF4444", "*", 130, "Si-C3 interior"),
        (11, "#10B981", "D", 65, "Si-C4 interior"),
        (12, "#F97316", "^", 75, "Si-C2 edge"),
        (14, "#EC4899", "s", 60, "Si dimer/cluster"),
        (15, "#A855F7", "x", 60, "Si noisy/low-Z"),
    ]
    for mid, col, mk, sz, lbl in si_specs:
        m = motif_ids == mid
        if np.any(m):
            ax.scatter(px[m, 1], px[m, 0], s=sz, c=col, marker=mk, edgecolors="white" if mk != "x" else None, linewidths=0.6, label=f"{lbl} ({m.sum()})")

    ax.set_title(f"Frame {frame_idx + 1}: Refined Atom Positions & Defect Motifs")
    ax.set_xlabel("pixel column")
    ax.set_ylabel("pixel row")
    ax.legend(loc="upper right", fontsize=8, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_drift_and_trajectories(
    summary: dict[str, Any],
    traj_summary: dict[str, Any],
    out_path: Path,
) -> None:
    """Figure 4: Stage drift trajectory, Si step displacement regime, and motif transition matrix."""
    _style()
    drift = np.array(summary["drift"]["cumulative_shifts_px"])
    steps = np.array(traj_summary["step_displacements_A"])
    tmat = np.array(traj_summary["transition_counts"], dtype=np.float64)
    labels = [m.replace("Si_", "").replace("_interior", "").replace("_or_noisy", "") for m in traj_summary["transition_motifs"]]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))

    ax = axes[0]
    ax.plot(drift[:, 1], drift[:, 0], "-o", ms=3.5, lw=1.2, color="#2563EB")
    ax.scatter(drift[0, 1], drift[0, 0], c="#16A34A", s=60, zorder=5, label="Frame 1")
    ax.scatter(drift[-1, 1], drift[-1, 0], c="#DC2626", s=60, zorder=5, label="Frame 50")
    ax.set_xlabel("Cumulative Column Drift (px)")
    ax.set_ylabel("Cumulative Row Drift (px)")
    ax.set_title("FFT Stage Drift Registration")
    ax.legend(fontsize=8)

    ax = axes[1]
    bins = np.linspace(0, 2.5, 40)
    ax.hist(steps, bins=bins, color="#EA580C", alpha=0.8)
    ax.axvline(traj_summary["jump_threshold_A"], color="#1E293B", ls="--", lw=1.3, label=f"Jump cutoff ({traj_summary['jump_threshold_A']} Å)")
    ax.set_xlabel("Matched Si Step Displacement |Δr| (Å)")
    ax.set_ylabel("Count")
    ax.set_title(f"Si Dynamics: {100*(1-traj_summary['jump_fraction']):.1f}% Jitter / {100*traj_summary['jump_fraction']:.1f}% Hops")
    ax.legend(fontsize=8)

    ax = axes[2]
    row_sums = np.maximum(tmat.sum(axis=1, keepdims=True), 1.0)
    probs = tmat / row_sums
    im = ax.imshow(probs, cmap="YlOrRd", vmin=0.0, vmax=1.0)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    for i in range(len(labels)):
        for j in range(len(labels)):
            if tmat[i, j] > 0:
                ax.text(j, i, f"{int(tmat[i, j])}", ha="center", va="center", fontsize=7.5, color="white" if probs[i, j] > 0.55 else "black")
    ax.set_xlabel("Motif at Frame t+1")
    ax.set_ylabel("Motif at Frame t")
    ax.set_title("Si Motif Transition Counts")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_digital_twin_validation(twin_out: dict[str, Any], out_path: Path) -> None:
    """Figure 5: JAX 3D Digital Twin relaxed geometry, buckling cross-section, and true U(r)/F(r)."""
    _style()
    pos3 = twin_out["pos_relaxed_3d"]
    sp = twin_out["species"]
    r = twin_out["r_grid_A"]
    truth = twin_out["truth"]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))

    ax = axes[0]
    sc = ax.scatter(pos3[sp == 0, 0], pos3[sp == 0, 1], c=pos3[sp == 0, 2], cmap="coolwarm", vmin=-0.7, vmax=0.7, s=24, edgecolors="k", linewidths=0.2, label="C (color=z Å)")
    ax.scatter(pos3[sp == 1, 0], pos3[sp == 1, 1], c=pos3[sp == 1, 2], cmap="coolwarm", vmin=-0.7, vmax=0.7, s=130, marker="*", edgecolors="k", linewidths=0.6, label="Si")
    fig.colorbar(sc, ax=ax, label="Out-of-plane z (Å)", fraction=0.046, pad=0.04)
    ax.set_aspect("equal")
    ax.set_xlabel("x (Å)")
    ax.set_ylabel("y (Å)")
    ax.set_title(f"3D Relaxed Patch (Si-C3 ⟨|z|⟩={truth['si_c3_buckling_z_mean_A']:.2f} Å)")
    ax.legend(fontsize=8, loc="upper right")

    ax = axes[1]
    ax.plot(r, twin_out["u_sic_true_eV"], color="#EA580C", lw=2.0, label="Ground-truth Si–C U(r)")
    ax.plot(r, twin_out["u_cc_true_eV"], color="#2563EB", lw=2.0, label="Ground-truth C–C U(r)")
    ax.axhline(0.0, color="gray", lw=0.8)
    ax.set_ylim(-5.5, 4.0)
    ax.set_xlim(1.0, 3.2)
    ax.set_xlabel("Distance r (Å)")
    ax.set_ylabel("Energy U(r) (eV)")
    ax.set_title("Digital Twin Ground-Truth Potentials")
    ax.legend(fontsize=8)

    ax = axes[2]
    ax.plot(r, twin_out["f_sic_true_eV_A"], color="#EA580C", lw=2.0, label="Ground-truth Si–C F(r)")
    ax.plot(r, twin_out["f_cc_true_eV_A"], color="#2563EB", lw=2.0, label="Ground-truth C–C F(r)")
    ax.axhline(0.0, color="gray", lw=0.8)
    ax.set_ylim(-6.0, 12.0)
    ax.set_xlim(1.0, 3.2)
    ax.set_xlabel("Distance r (Å)")
    ax.set_ylabel("Force F(r) = −dU/dr (eV/Å)")
    ax.set_title("Digital Twin Ground-Truth Forces")
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
