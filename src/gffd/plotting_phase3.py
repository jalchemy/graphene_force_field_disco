"""Static publication-quality Phase 3 figures comparing v1 baselines, v2 refinements, and 3D consensus."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from gffd.methods.base import TrackResult

TRACK_COLORS = {
    "track_A": "#2563EB",
    "track_B": "#0D9488",
    "track_C": "#EA580C",
    "track_D": "#D97706",
    "track_E": "#7C3AED",
    "track_F": "#64748B",
    "track_G": "#DC2626",
    "consensus_3d": "#111827",
}


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "font.size": 9.5,
        }
    )


def _short_label(track_id: str) -> str:
    return track_id.replace("track_", "").replace("consensus_3d", "Cons-3D")


def plot_v1_vs_v2_improvements(
    twin_v1: list[TrackResult],
    twin_v2: list[TrackResult],
    stem_v1: list[TrackResult],
    stem_v2: list[TrackResult],
    out_path: Path,
) -> None:
    """Figure 1: Paired v1 -> v2 improvement across Twin recovery and held-out distributions."""
    _style()
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0))

    order = ["track_A", "track_B", "track_C", "track_D", "track_E", "track_F", "track_G"]
    labels = [_short_label(t) for t in order]
    x = np.arange(len(order))
    w = 0.36

    tv1 = {r.track_id: r for r in twin_v1}
    tv2 = {r.track_id: r for r in twin_v2}
    sv1 = {r.track_id: r for r in stem_v1}
    sv2 = {r.track_id: r for r in stem_v2}

    # Panel A: Twin r0 error
    ax = axes[0, 0]
    y1 = [abs(tv1[t].twin_r0_err_A or 0.0) for t in order]
    y2 = [abs(tv2[t].twin_r0_err_A or 0.0) for t in order]
    ax.bar(x - w / 2, y1, w, color="#94A3B8", label="v1 baseline")
    ax.bar(x + w / 2, y2, w, color="#2563EB", label="v2 refined")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("|r0 error| (A)")
    ax.set_title("A. Digital Twin Equilibrium Bond Length Error")
    ax.legend(frameon=False)

    # Panel B: Twin stiffness relative error (%)
    ax = axes[0, 1]
    y1 = [100.0 * abs(tv1[t].twin_k_rel_err or 0.0) for t in order]
    y2 = [100.0 * abs(tv2[t].twin_k_rel_err or 0.0) for t in order]
    ax.bar(x - w / 2, y1, w, color="#94A3B8", label="v1 baseline")
    ax.bar(x + w / 2, y2, w, color="#0D9488", label="v2 refined")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("|k relative error| (%)")
    ax.set_title("B. Digital Twin Harmonic Stiffness Error")
    ax.legend(frameon=False)

    # Panel C: Held-out W1 on Real STEM (with 3D->2D projection)
    ax = axes[1, 0]
    y1 = [sv1[t].heldout_w1_sic_A or 0.0 for t in order]
    y2 = [sv2[t].heldout_w1_sic_A or 0.0 for t in order]
    ax.bar(x - w / 2, y1, w, color="#94A3B8", label="v1 baseline")
    ax.bar(x + w / 2, y2, w, color="#EA580C", label="v2 refined")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Held-out Si-C W1 distance (A)")
    ax.set_title("C. Real STEM Held-Out Pair Distance W1 (Projected 2D Eval)")
    ax.legend(frameon=False)

    # Panel D: Held-out KS statistic on Real STEM
    ax = axes[1, 1]
    y1 = [float(sv1[t].extras.get("heldout_ks_sic", 0.0)) for t in order]
    y2 = [float(sv2[t].extras.get("heldout_ks_sic", 0.0)) for t in order]
    ax.bar(x - w / 2, y1, w, color="#94A3B8", label="v1 baseline")
    ax.bar(x + w / 2, y2, w, color="#7C3AED", label="v2 refined")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Held-out KS statistic")
    ax.set_title("D. Real STEM Held-Out KS Statistic")
    ax.legend(frameon=False)

    fig.suptitle("Phase 3: Baseline (v1) vs Refined (v2) Across All Discovery Tracks A-G", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_consensus_3d_potential_and_forces(
    twin_v2: list[TrackResult],
    twin_cons: TrackResult,
    stem_v2: list[TrackResult],
    stem_cons: TrackResult,
    truth_dict: dict[str, Any],
    truth_curves: dict[str, np.ndarray],
    out_path: Path,
) -> None:
    """Figure 2: Joint 3D consensus potential & forces with +-1 sigma epistemic envelopes."""
    _style()
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.2))

    # Top row: Digital Twin blind validation
    r_t = truth_curves["r_grid_A"]
    u_t = truth_curves["u_sic_true_eV"]
    f_t = truth_curves["f_sic_true_eV_A"]
    r_c = twin_cons.r_grid_A
    u_p16 = np.asarray(twin_cons.extras["u_sic_p16_eV"])
    u_p84 = np.asarray(twin_cons.extras["u_sic_p84_eV"])
    f_p16 = np.asarray(twin_cons.extras["f_sic_p16_eV_A"])
    f_p84 = np.asarray(twin_cons.extras["f_sic_p84_eV_A"])

    ax = axes[0, 0]
    ax.fill_between(r_c, u_p16, u_p84, color="#93C5FD", alpha=0.45, label="Consensus +-1s band")
    for r in twin_v2:
        if r.is_3d_deprojected:
            ax.plot(r.r_grid_A, r.u_sic_eV, lw=1.2, alpha=0.8, color=TRACK_COLORS[r.track_id], label=_short_label(r.track_id))
    ax.plot(r_c, twin_cons.u_sic_eV, "k-", lw=2.3, label="Consensus 3D")
    ax.plot(r_t, u_t, "k--", lw=2.0, label="Digital Twin Truth")
    ax.set_xlim(1.3, 2.8)
    ax.set_ylim(-6.5, 4.0)
    ax.set_xlabel("r_3D (A)")
    ax.set_ylabel("U_SiC (eV)")
    ax.set_title("A. Digital Twin 3D Potential U(r)")
    ax.legend(frameon=False, ncol=2, fontsize=8)

    ax = axes[0, 1]
    ax.fill_between(r_c, f_p16, f_p84, color="#93C5FD", alpha=0.45, label="Consensus +-1s band")
    for r in twin_v2:
        if r.is_3d_deprojected:
            ax.plot(r.r_grid_A, r.f_sic_eV_A, lw=1.2, alpha=0.8, color=TRACK_COLORS[r.track_id], label=_short_label(r.track_id))
    ax.plot(r_c, twin_cons.f_sic_eV_A, "k-", lw=2.3, label="Consensus 3D")
    ax.plot(r_t, f_t, "k--", lw=2.0, label="Twin Truth")
    ax.axhline(0.0, color="#64748B", lw=0.8)
    ax.set_xlim(1.3, 2.8)
    ax.set_ylim(-10.0, 12.0)
    ax.set_xlabel("r_3D (A)")
    ax.set_ylabel("F_SiC = -dU/dr (eV/A)")
    ax.set_title("B. Digital Twin 3D Force Curve F(r)")

    # Bottom row: Real STEM 3D Consensus vs 2D-projected tracks
    r_sc = stem_cons.r_grid_A
    su_p16 = np.asarray(stem_cons.extras["u_sic_p16_eV"])
    su_p84 = np.asarray(stem_cons.extras["u_sic_p84_eV"])
    sf_p16 = np.asarray(stem_cons.extras["f_sic_p16_eV_A"])
    sf_p84 = np.asarray(stem_cons.extras["f_sic_p84_eV_A"])

    ax = axes[1, 0]
    ax.axvspan(1.72, 1.80, color="#10B981", alpha=0.12, label="DFT Si-C3 3D r0 (1.72-1.80 A)")
    ax.fill_between(r_sc, su_p16, su_p84, color="#CBD5E1", alpha=0.6, label="Consensus 3D +-1s")
    for r in stem_v2:
        ls = "-" if r.is_3d_deprojected else ":"
        tag = "3D" if r.is_3d_deprojected else "2D"
        ax.plot(
            r.r_grid_A,
            r.u_sic_eV,
            ls=ls,
            lw=1.35,
            color=TRACK_COLORS[r.track_id],
            label=f"{_short_label(r.track_id)} ({tag})",
        )
    ax.plot(r_sc, stem_cons.u_sic_eV, "k-", lw=2.4, label=f"Cons-3D (r0={stem_cons.r0_sic_A:.3f} A)")
    ax.set_xlim(1.3, 2.8)
    ax.set_ylim(-6.5, 4.0)
    ax.set_xlabel("r (A)")
    ax.set_ylabel("U_SiC (eV)")
    ax.set_title("C. Real STEM: 3D-Deprojected Consensus vs 2D-Projected Curves")
    ax.legend(frameon=False, ncol=2, fontsize=7.5)

    ax = axes[1, 1]
    ax.fill_between(r_sc, sf_p16, sf_p84, color="#CBD5E1", alpha=0.6, label="Consensus 3D +-1s")
    for r in stem_v2:
        ls = "-" if r.is_3d_deprojected else ":"
        ax.plot(r.r_grid_A, r.f_sic_eV_A, ls=ls, lw=1.35, color=TRACK_COLORS[r.track_id])
    ax.plot(r_sc, stem_cons.f_sic_eV_A, "k-", lw=2.4, label=f"Cons-3D (k={stem_cons.k_sic_eV_A2:.1f} eV/A2)")
    ax.axhline(0.0, color="#64748B", lw=0.8)
    ax.set_xlim(1.3, 2.8)
    ax.set_ylim(-10.0, 12.0)
    ax.set_xlabel("r (A)")
    ax.set_ylabel("F_SiC = -dU/dr (eV/A)")
    ax.set_title("D. Real STEM Force Curve & Epistemic Spread")
    ax.legend(frameon=False, fontsize=8.5)

    fig.suptitle("Phase 3: Joint 3D-Deprojected Consensus Force Field (Solid = 3D, Dotted = 2D Projected)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_accuracy_vs_compute_pareto(
    twin_v1: list[TrackResult],
    twin_v2: list[TrackResult],
    twin_cons: TrackResult,
    stem_v1: list[TrackResult],
    stem_v2: list[TrackResult],
    stem_cons: TrackResult,
    out_path: Path,
) -> None:
    """Figure 3: Accuracy vs wall-clock runtime_s Pareto trajectories (v1 -> v2 -> Consensus)."""
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))

    # Left: Digital Twin (twin_force_rmse vs runtime_s)
    ax = axes[0]
    tv1 = {r.track_id: r for r in twin_v1}
    tv2 = {r.track_id: r for r in twin_v2}
    for tid in ["track_A", "track_B", "track_C", "track_D", "track_E", "track_F", "track_G"]:
        r1, r2 = tv1[tid], tv2[tid]
        x1, y1 = max(r1.runtime_s, 1e-3), float(r1.twin_force_rmse_eV_A or 0.0)
        x2, y2 = max(r2.runtime_s, 1e-3), float(r2.twin_force_rmse_eV_A or 0.0)
        c = TRACK_COLORS[tid]
        ax.scatter([x1], [y1], marker="o", s=55, facecolors="none", edgecolors=c, lw=1.6)
        ax.scatter([x2], [y2], marker="^", s=70, color=c, label=_short_label(tid))
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops={"arrowstyle": "->", "color": c, "alpha": 0.65, "lw": 1.2})
    ax.scatter([max(twin_cons.runtime_s, 1e-3)], [float(twin_cons.twin_force_rmse_eV_A or 0.0)], marker="*", s=160, color="#111827", label="Cons-3D")
    ax.set_xscale("log")
    ax.set_xlabel("Runtime (s, log scale)")
    ax.set_ylabel("Digital Twin Force RMSE (eV/A)")
    ax.set_title("A. Digital Twin Force Accuracy vs Compute Cost (o=v1, ^=v2)")
    ax.legend(frameon=False, ncol=2, fontsize=8)

    # Right: Real STEM (heldout_w1_sic_A vs runtime_s)
    ax = axes[1]
    sv1 = {r.track_id: r for r in stem_v1}
    sv2 = {r.track_id: r for r in stem_v2}
    for tid in ["track_A", "track_B", "track_C", "track_D", "track_E", "track_F", "track_G"]:
        r1, r2 = sv1[tid], sv2[tid]
        x1, y1 = max(r1.runtime_s, 1e-3), float(r1.heldout_w1_sic_A or 0.0)
        x2, y2 = max(r2.runtime_s, 1e-3), float(r2.heldout_w1_sic_A or 0.0)
        c = TRACK_COLORS[tid]
        ax.scatter([x1], [y1], marker="o", s=55, facecolors="none", edgecolors=c, lw=1.6)
        ax.scatter([x2], [y2], marker="^", s=70, color=c, label=_short_label(tid))
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops={"arrowstyle": "->", "color": c, "alpha": 0.65, "lw": 1.2})
    ax.scatter([max(stem_cons.runtime_s, 1e-3)], [float(stem_cons.heldout_w1_sic_A or 0.0)], marker="*", s=160, color="#111827", label="Cons-3D")
    ax.set_xscale("log")
    ax.set_xlabel("Runtime (s, log scale)")
    ax.set_ylabel("Real STEM Held-Out W1 (A)")
    ax.set_title("B. Real STEM Held-Out W1 vs Compute Cost (o=v1, ^=v2)")
    ax.legend(frameon=False, ncol=2, fontsize=8)

    fig.suptitle("Phase 3: Accuracy vs Wall-Clock Compute Cost Pareto Comparison", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
