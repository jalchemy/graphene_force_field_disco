"""Publication-quality Phase 2 figures comparing Tracks A-G on Digital Twin and Real STEM."""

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
}


def _style():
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


def plot_digital_twin_blind_recovery(
    twin_results: list[TrackResult],
    truth_dict: dict[str, Any],
    truth_curves: dict[str, np.ndarray],
    out_path: Path,
) -> None:
    """Figure 1: Blind Digital Twin U(r)/F(r) recovery across Tracks A-G."""
    _style()
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5))

    r_t = truth_curves["r_grid_A"]
    u_t = truth_curves["u_sic_true_eV"]
    f_t = truth_curves["f_sic_true_eV_A"]
    r0_3d = float(truth_dict["params"]["sic_r0"])
    r0_2d = float(truth_dict["si_c3_2d_proj_bond_mean_A"])

    ax = axes[0]
    ax.plot(r_t, u_t, "k-", lw=2.5, label="True 3D U_SiC(r)", zorder=10)
    for res in twin_results:
        ls = "-" if res.is_3d_deprojected else "--"
        ax.plot(res.r_grid_A, res.u_sic_eV, ls=ls, lw=1.5, color=TRACK_COLORS[res.track_id], label=res.track_id.replace("_", " "))
    ax.axvline(r0_3d, color="k", ls=":", lw=1.0, alpha=0.6)
    ax.axvline(r0_2d, color="gray", ls=":", lw=1.0, alpha=0.6)
    ax.set_xlim(1.25, 2.55)
    ax.set_ylim(-4.8, 3.5)
    ax.set_xlabel("r (Å)")
    ax.set_ylabel("Potential Energy U(r) (eV)")
    ax.set_title("Digital Twin Blind Recovery: U_SiC(r)")
    ax.legend(fontsize=7.5, ncol=2, loc="upper right")

    ax = axes[1]
    ax.plot(r_t, f_t, "k-", lw=2.5, label="True 3D F_SiC(r)", zorder=10)
    for res in twin_results:
        ls = "-" if res.is_3d_deprojected else "--"
        ax.plot(res.r_grid_A, res.f_sic_eV_A, ls=ls, lw=1.5, color=TRACK_COLORS[res.track_id], label=res.track_id.replace("_", " "))
    ax.axhline(0.0, color="gray", lw=0.8)
    ax.set_xlim(1.25, 2.55)
    ax.set_ylim(-5.0, 10.0)
    ax.set_xlabel("r (Å)")
    ax.set_ylabel("Force F(r) = −dU/dr (eV/Å)")
    ax.set_title("Digital Twin Blind Recovery: F_SiC(r)")

    ax = axes[2]
    ids = [r.track_id.replace("track_", "") for r in twin_results]
    r0_errs = [r.twin_r0_err_A or 0.0 for r in twin_results]
    k_errs = [100.0 * (r.twin_k_rel_err or 0.0) for r in twin_results]
    xp = np.arange(len(ids))
    ax2 = ax.twinx()
    ax.bar(xp - 0.18, r0_errs, width=0.35, color="#2563EB", alpha=0.85, label="|Δr0| (Å)")
    ax2.bar(xp + 0.18, k_errs, width=0.35, color="#EA580C", alpha=0.80, label="|Δk|/k (%)")
    ax.set_xticks(xp)
    ax.set_xticklabels(ids)
    ax.set_ylabel("|Δr0| (Å)", color="#2563EB")
    ax2.set_ylabel("|Δk|/k (%)", color="#EA580C")
    ax.set_title("Digital Twin Quantitative Errors")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_real_stem_all_tracks_comparison(
    stem_results: list[TrackResult],
    out_path: Path,
) -> None:
    """Figure 2: Real STEM Si-C U(r)/F(r) curves and cross-paradigm (r0, k) triangulation."""
    _style()
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5))

    ax = axes[0]
    for res in stem_results:
        ls = "-" if res.is_3d_deprojected else "--"
        tag = f"{res.track_id.replace('track_', '')} ({'3D' if res.is_3d_deprojected else '2D'})"
        ax.plot(res.r_grid_A, res.u_sic_eV, ls=ls, lw=1.7, color=TRACK_COLORS[res.track_id], label=tag)
    ax.axvspan(1.73, 1.80, color="#99F6E4", alpha=0.3, label="DFT 3D r0")
    ax.axvspan(1.61, 1.69, color="#FED7AA", alpha=0.3, label="DFT 2D-proj r0")
    ax.axhline(0.0, color="gray", lw=0.8)
    ax.set_xlim(1.25, 2.55)
    ax.set_ylim(-5.0, 4.0)
    ax.set_xlabel("Distance r (Å)")
    ax.set_ylabel("Energy U_SiC(r) (eV)")
    ax.set_title("Real STEM: Inferred Si–C Potentials")
    ax.legend(fontsize=7.5, ncol=2, loc="upper right")

    ax = axes[1]
    for res in stem_results:
        ls = "-" if res.is_3d_deprojected else "--"
        ax.plot(res.r_grid_A, res.f_sic_eV_A, ls=ls, lw=1.7, color=TRACK_COLORS[res.track_id], label=res.track_id.replace("track_", ""))
    ax.axhline(0.0, color="gray", lw=0.8)
    ax.set_xlim(1.25, 2.55)
    ax.set_ylim(-5.0, 10.0)
    ax.set_xlabel("Distance r (Å)")
    ax.set_ylabel("Force F_SiC(r) (eV/Å)")
    ax.set_title("Real STEM: Inferred Si–C Force Curves")

    ax = axes[2]
    ax.axvspan(1.73, 1.80, color="#99F6E4", alpha=0.35, label="DFT 3D Si–C3")
    ax.axvspan(1.61, 1.69, color="#FED7AA", alpha=0.35, label="DFT 2D-proj")
    ax.axhspan(10.0, 18.0, color="#E0E7FF", alpha=0.4, label="DFT/TEA k_SiC")
    for res in stem_results:
        mk = "D" if res.is_3d_deprojected else ("^" if res.temperature_free else "o")
        ax.scatter(res.r0_sic_A, res.k_sic_eV_A2, s=85, color=TRACK_COLORS[res.track_id], marker=mk, edgecolors="k", linewidths=0.7, zorder=6)
        ax.annotate(res.track_id.replace("track_", ""), (res.r0_sic_A, res.k_sic_eV_A2), xytext=(5, 4), textcoords="offset points", fontsize=8.5, fontweight="bold")
    ax.set_xlim(1.45, 1.92)
    ax.set_ylim(2.0, 24.0)
    ax.set_xlabel("Equilibrium r0_SiC (Å)")
    ax.set_ylabel("Spring Constant k_SiC (eV/Å²)")
    ax.set_title("Cross-Paradigm Triangulation (♦ 3D, ▲ T-free, ● 2D)")
    ax.legend(fontsize=7.5, loc="upper left")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_left_field_mechanics_deepdive(
    res_c: TrackResult,
    res_d: TrackResult,
    out_path: Path,
) -> None:
    """Figure 3: Temperature-free Tracks C (Dynamometer) and D (Eshelby Dipole) diagnostics."""
    _style()
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4))

    ax = axes[0]
    br = np.array(res_c.extras.get("binned_r_A", []))
    bf = np.array(res_c.extras.get("binned_f_eV_A", []))
    be = np.array(res_c.extras.get("binned_f_sem_eV_A", []))
    if len(br):
        ax.errorbar(br, bf, yerr=be, fmt="o", color="#EA580C", capsize=3, label="Dynamometer binned median ± SEM")
    ax.plot(res_c.r_grid_A, res_c.f_sic_eV_A, "-", lw=2.0, color="#9A3412", label=f"2D Morse fit (r0={res_c.r0_sic_A:.2f} Å)")
    ybg = res_c.extras.get("ybg_f_sic_eV_A", [])
    if len(ybg) == len(res_c.r_grid_A):
        ax.plot(res_c.r_grid_A, ybg, "--", lw=1.4, color="#2563EB", label="YBG triplet-corrected")
    ax.axhline(0.0, color="gray", lw=0.8)
    ax.set_xlim(1.25, 2.20)
    ax.set_ylim(-6.0, 14.0)
    ax.set_xlabel("2D Si–C Distance r (Å)")
    ax.set_ylabel("Force F_SiC(r) (eV/Å)")
    ax.set_title("Track C: Graphene-as-Dynamometer (T-Free)")
    ax.legend(fontsize=8)

    ax = axes[1]
    sc = np.array(res_d.extras.get("shell_centers_A", []))
    su = np.array(res_d.extras.get("shell_u_rad_A", []))
    c_esh = float(res_d.extras.get("c_eshelby_A2", 0.0))
    r_line = np.linspace(1.3, 5.5, 100)
    valid = np.isfinite(su)
    if np.any(valid):
        ax.plot(sc[valid], su[valid], "s", ms=7, color="#D97706", label="Observed shell median u_r(r)")
    ax.plot(r_line, c_esh / r_line, "-", lw=2.0, color="#92400E", label=f"Eshelby C/r (C={c_esh:.3f} Å², P={res_d.extras.get('p_iso_eV', 0):.2f} eV)")
    ax.axhline(0.0, color="gray", lw=0.8)
    ax.set_xlabel("Distance from Si-C3 Center r (Å)")
    ax.set_ylabel("Radial Lattice Displacement u_r (Å)")
    ax.set_title("Track D: Far-Field Eshelby Strain Decay")
    ax.legend(fontsize=8)

    ax = axes[2]
    labels = ["Track C\n(2D Dyn.)", "Track C\n(3D Deproj.)", "Track D\n(Kanzaki)"]
    d3 = res_c.extras.get("deprojected_3d_estimate", {})
    vals_r0 = [res_c.r0_sic_A, d3.get("r0_3d_A", np.nan), res_d.r0_sic_A]
    vals_k = [res_c.k_sic_eV_A2, d3.get("k_3d_eV_A2", np.nan), res_d.k_sic_eV_A2]
    xp = np.arange(3)
    ax2 = ax.twinx()
    ax.bar(xp - 0.18, vals_r0, width=0.35, color="#EA580C", alpha=0.85)
    ax2.bar(xp + 0.18, vals_k, width=0.35, color="#0D9488", alpha=0.80)
    ax.set_xticks(xp)
    ax.set_xticklabels(labels)
    ax.set_ylim(1.2, 2.0)
    ax.set_ylabel("r0_SiC (Å)", color="#EA580C")
    ax2.set_ylabel("k_SiC (eV/Å²)", color="#0D9488")
    ax.set_title("Temperature-Free Estimates Summary")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_dynamics_and_latent3d_summary(
    res_f: TrackResult,
    res_g: TrackResult,
    out_path: Path,
) -> None:
    """Figure 4: Track F reversible MSM free energies & Track G Latent-3D + Symbolic BIC."""
    _style()
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4))

    msm = res_f.extras.get("msm", {})
    motifs = [m.replace("Si_", "").replace("_interior", "").replace("_or_noisy", "") for m in msm.get("motifs", [])]
    fe = msm.get("relative_free_energy_eV", [])
    pi = msm.get("stationary_pi", [])

    ax = axes[0]
    if motifs:
        xp = np.arange(len(motifs))
        ax.bar(xp, fe, color="#64748B", alpha=0.85)
        for xi, val, p in zip(xp, fe, pi):
            ax.text(xi, max(val, 0) + 0.02, f"π={100*p:.1f}%", ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(xp)
        ax.set_xticklabels(motifs, rotation=25, ha="right")
    ax.set_ylabel("Relative Free Energy ΔF (eV)")
    ax.set_title(f"Track F: MSM Motif Free Energies (R²_drift={res_f.extras.get('heldout_drift_r2', 0):.2f})")

    ax = axes[1]
    z0 = res_g.buckling_z_A or 0.55
    sz = res_g.extras.get("buckling_sigma_z_A", 0.14)
    zg = np.linspace(0.0, 1.0, 120)
    pz = np.exp(-0.5 * ((zg - z0) / sz) ** 2)
    pz /= np.trapezoid(pz, zg)
    ax.plot(zg, pz, lw=2.0, color="#DC2626", label=f"MAP z = {z0:.3f} ± {sz:.3f} Å")
    ax.fill_between(zg, 0, pz, color="#FCA5A5", alpha=0.4)
    ax.axvspan(0.50, 0.65, color="#99F6E4", alpha=0.45, label="DFT Si-C3 buckling (0.50–0.65 Å)")
    ax.set_xlabel("Out-of-Plane Buckling Height z_Si (Å)")
    ax.set_ylabel("Posterior Density p(z)")
    ax.set_title("Track G: Latent-3D Si–C3 Buckling")
    ax.legend(fontsize=8)

    ax = axes[2]
    sym = res_g.extras.get("symbolic_discovery", {})
    bic_tbl = sym.get("bic_table", {})
    if bic_tbl:
        names = list(bic_tbl.keys())
        vals = [bic_tbl[k] for k in names]
        vals_rel = np.array(vals) - min(vals)
        yp = np.arange(len(names))
        ax.barh(yp, vals_rel, color="#DC2626", alpha=0.8)
        ax.set_yticks(yp)
        ax.set_yticklabels(names)
        ax.set_xlabel("ΔBIC vs Best Model (Lower = Better)")
        ax.set_title("Track G: Symbolic Potential Selection")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
