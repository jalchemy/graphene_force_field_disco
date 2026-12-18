"""Publication-quality Phase 4 validation and OOD generalization figures."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from gffd.digital_twin import DigitalTwinParams
from gffd.methods.base import morse_f, morse_u

MODEL_COLORS = {
    "erhart_albe": "#111827",
    "track_D_v4": "#DC2626",
    "track_D_v4_tfree": "#D97706",
    "consensus_v3": "#2563EB",
    "consensus_v2": "#60A5FA",
    "track_B_v2": "#0D9488",
    "track_D_v3": "#94A3B8",
    "track_G_v3": "#7C3AED",
    "track_A_v3_2d": "#475569",
}

MODEL_LABELS = {
    "erhart_albe": "Erhart-Albe Tersoff",
    "track_D_v4": "EBD (Track D v4)",
    "track_D_v4_tfree": "EBD-TFree (Track D v4)",
    "consensus_v3": "Consensus v3 (3D)",
    "consensus_v2": "Consensus v2 (3D)",
    "track_B_v2": "Track B v2 (3D IBI)",
    "track_D_v3": "Track D v3 (Pair Dipole)",
    "track_G_v3": "Track G v3 (Latent3D)",
    "track_A_v3_2d": "Track A v3 (2D Contrast)",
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


def plot_methods_architecture_and_triangulation(
    stem_records: list[dict[str, Any]],
    ea_ref: dict[str, Any],
    dft_refs: dict[str, Any],
    out_path: Path,
    v4_records: list[dict[str, Any]] | None = None,
) -> None:
    """Figure 1: Cross-paradigm triangulation, 3D vs 2D buckling projection, and Pareto frontier."""
    _style()
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.1))

    # Panel A: 3D deprojected vs 2D projected equilibrium bond lengths across v3 + Consensus + EBD
    ax = axes[0]
    latest = [
        r
        for r in stem_records
        if r["variant"] in ("v3", "consensus", "consensus_v3")
    ] + (v4_records or [])
    order_keys = [
        ("track_A", "v3"),
        ("track_E", "v3"),
        ("track_F", "v3"),
        ("track_C", "v3"),
        ("track_G", "v3"),
        ("track_D", "v3"),
        ("track_B", "v3"),
        ("consensus_3d", "consensus"),
        ("consensus_3d", "consensus_v3"),
        ("track_D", "v4"),
        ("track_D", "v4_tfree"),
    ]
    rec_map = {(r["track_id"], r["variant"]): r for r in latest}
    y_pos, vals, errs, colors, lbls, used_keys = [], [], [], [], [], []
    for tid, var in order_keys:
        if (tid, var) not in rec_map:
            continue
        r = rec_map[(tid, var)]
        used_keys.append((tid, var))
        y_pos.append(len(y_pos))
        vals.append(float(r["r0_sic_A"]))
        errs.append(float(r.get("r0_sic_err_A") or 0.0))
        if tid == "track_D" and var == "v4":
            colors.append("#DC2626")
            lbls.append("EBD (v4, 3D)")
        elif tid == "track_D" and var == "v4_tfree":
            colors.append("#D97706")
            lbls.append("EBD-TFree (v4, 3D)")
        else:
            colors.append("#64748B" if not r["is_3d_deprojected"] else "#2563EB")
            name_tag = f"{tid.replace('track_', '').replace('consensus_3d', 'Cons')} ({var.replace('consensus_v3', 'v3').replace('consensus', 'v2')}, {'3D' if r['is_3d_deprojected'] else '2D'})"
            lbls.append(name_tag)

    ax.axvspan(dft_refs["sic3_r0_2d_proj_range_A"][0], dft_refs["sic3_r0_2d_proj_range_A"][1], color="#94A3B8", alpha=0.16, label="2D Proj STEM Band")
    ax.axvspan(dft_refs["sic3_r0_3d_range_A"][0], dft_refs["sic3_r0_3d_range_A"][1], color="#10B981", alpha=0.15, label="DFT 3D r0 (1.72-1.80 A)")
    ax.axvline(ea_ref["r0_sic3_3d_A"], color="#111827", ls="--", lw=1.4, label=f"EA Tersoff ({ea_ref['r0_sic3_3d_A']:.3f} A)")
    ax.errorbar(vals, y_pos, xerr=errs, fmt="o", color="#0F172A", ecolor="#475569", capsize=3, ms=6)
    for yp, xv, c in zip(y_pos, vals, colors, strict=True):
        ax.plot([xv], [yp], "o", color=c, ms=7.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(lbls, fontsize=8.3)
    ax.set_xlim(1.48, 1.88)
    ax.set_ylim(-0.6, len(y_pos) + 1.8)
    ax.set_xlabel("Equilibrium Si-C Bond Length r0 (A)")
    ax.set_title("A. 2D Foreshortening vs 3D Triangulation")
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")

    # Panel B: Temperature-free vs thermal stiffness triangulation (eV/A^2)
    ax = axes[1]
    k_vals = [float(rec_map[k]["k_sic_eV_A2"]) for k in used_keys]
    k_errs = [float(rec_map[k].get("k_sic_err_eV_A2") or 0.0) for k in used_keys]
    ax.axvspan(dft_refs["sic3_k_range_eV_A2"][0], dft_refs["sic3_k_range_eV_A2"][1], color="#10B981", alpha=0.15, label="DFT Stiffness Range")
    ax.axvline(ea_ref["k_sic3_effective_eV_A2"], color="#111827", ls="--", lw=1.4, label=f"EA Z=3 ({ea_ref['k_sic3_effective_eV_A2']:.1f})")
    ax.errorbar(k_vals, y_pos, xerr=k_errs, fmt="s", color="#0F172A", ecolor="#475569", capsize=3, ms=5.5)
    for yp, kv, (tid, var) in zip(y_pos, k_vals, used_keys, strict=True):
        tfree = rec_map[(tid, var)]["temperature_free"]
        c_pt = "#D97706" if tfree else ("#DC2626" if tid == "track_D" and var == "v4" else "#2563EB")
        ax.plot([kv], [yp], "s", color=c_pt, ms=7)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([""] * len(y_pos))
    ax.set_xlabel("Bond Stiffness k_SiC (eV/A^2) [Orange=Temp-Free]")
    ax.set_title("B. Thermal vs Temperature-Free Stiffness")
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")

    # Panel C: Accuracy vs True Cumulative Pipeline Time (Real STEM)
    ax = axes[2]
    all_plot = [r for r in stem_records if r["variant"] in ("v1", "v3", "consensus_v3", "consensus")] + (v4_records or [])
    for r in all_plot:
        xt = max(float(r["runtime_s"]), 0.1)
        yw = float(r.get("heldout_w1_sic_A") or 0.0)
        var = r["variant"]
        is_c = "consensus" in var
        is_ebd = r["track_id"] == "track_D" and var in ("v4", "v4_tfree")
        if var == "v4":
            c_dot, m, sz = "#DC2626", "D", 110
        elif var == "v4_tfree":
            c_dot, m, sz = "#D97706", "D", 110
        elif var == "consensus_v3":
            c_dot, m, sz = "#2563EB", "*", 170
        elif var == "consensus":
            c_dot, m, sz = "#60A5FA", "*", 150
        elif var == "v1":
            c_dot, m, sz = "#94A3B8", "o", 55
        else:
            c_dot, m, sz = "#0D9488", "^", 65
        ax.scatter([xt], [yw], marker=m, s=sz, color=c_dot, edgecolors="#111827" if is_ebd else "none", lw=0.8, alpha=0.92, zorder=5 if is_ebd else 3)
        if var in ("v3", "consensus_v3", "consensus", "v4", "v4_tfree"):
            if var == "v4":
                ax.annotate("EBD (v4)", (xt * 1.12, yw + 0.008), fontsize=8.0, fontweight="bold", color="#B91C1C")
            elif var == "v4_tfree":
                ax.annotate("EBD-TFree", (xt * 0.88, yw + 0.012), ha="right", fontsize=8.0, fontweight="bold", color="#B45309")
            elif is_c:
                short = f"Cons({var.replace('consensus_', '').replace('consensus', 'v2')})"
                ax.annotate(short, (xt * 0.88, yw + (0.004 if var == "consensus" else -0.009)), ha="right", fontsize=7.8, fontweight="bold")
            else:
                short = r["track_id"].replace("track_", "")
                ax.annotate(short, (xt * 1.07, yw), fontsize=7.8, fontweight="bold")
    ax.set_xscale("log")
    ax.set_xlabel("Cumulative Pipeline Runtime (s, log scale)")
    ax.set_ylabel("Held-Out STEM W1 Distance (A)")
    ax.set_title("C. End-to-End Pareto Frontier (Real STEM)")

    fig.suptitle("Cross-Paradigm Triangulation & Pareto Architecture (EBD Final Solution)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_pillar2_forward_md_vs_heldout(
    pillar2_out: dict[str, Any],
    out_path: Path,
) -> None:
    """Figure 2: Forward 3D Langevin MD predictions vs Held-Out STEM (frames 35..49)."""
    _style()
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0))
    stem = pillar2_out["stem_heldout"]
    dists = pillar2_out["md_distributions"]
    rows = pillar2_out["rows"]

    show_keys = list(dists.keys())

    # A: Si-C3 2D Projected Bond Histogram
    ax = axes[0, 0]
    bins_b = np.linspace(1.30, 1.95, 34)
    ax.hist(stem["c3_bonds_2d_A"], bins=bins_b, density=True, color="#CBD5E1", alpha=0.65, edgecolor="#475569", label=f"Held-out STEM (med={stem['c3_2d_med_A']:.3f} A)")
    for k in show_keys:
        if k in dists:
            ls = ":" if "2d" in k else "-"
            h, edges = np.histogram(dists[k]["c3_bonds_2d_A"], bins=bins_b, density=True)
            cent = 0.5 * (edges[:-1] + edges[1:])
            ax.plot(cent, h, ls=ls, lw=1.8, color=MODEL_COLORS.get(k, "#000"), label=MODEL_LABELS.get(k, k))
    ax.set_xlabel("2D Projected Si-C3 Bond Length (A)")
    ax.set_ylabel("Density")
    ax.set_title("A. Forward MD vs Held-Out STEM: Si-C3 (Buckled 2D Proj.)")
    ax.legend(frameon=False, fontsize=7.5)

    # B: Si-C4 2D Bond Histogram
    ax = axes[0, 1]
    bins_4 = np.linspace(1.35, 2.10, 32)
    ax.hist(stem["c4_bonds_2d_A"], bins=bins_4, density=True, color="#CBD5E1", alpha=0.65, edgecolor="#475569", label=f"Held-out STEM (med={stem['c4_2d_med_A']:.3f} A)")
    for k in show_keys:
        if k in dists and len(dists[k]["c4_bonds_2d_A"]):
            ls = ":" if "2d" in k else "-"
            h, edges = np.histogram(dists[k]["c4_bonds_2d_A"], bins=bins_4, density=True)
            cent = 0.5 * (edges[:-1] + edges[1:])
            ax.plot(cent, h, ls=ls, lw=1.8, color=MODEL_COLORS.get(k, "#000"), label=MODEL_LABELS.get(k, k))
    ax.set_xlabel("2D Projected Si-C4 Bond Length (A)")
    ax.set_ylabel("Density")
    ax.set_title("B. Forward MD vs Held-Out STEM: Si-C4 (Planar Divacancy)")

    # C: 2D Projected C-Si-C Bond Angle Distribution
    ax = axes[1, 0]
    bins_a = np.linspace(95.0, 138.0, 32)
    ax.hist(stem["ang_c3_2d_deg"], bins=bins_a, density=True, color="#CBD5E1", alpha=0.65, edgecolor="#475569", label=f"Held-out STEM (med={stem['ang_c3_med_deg']:.1f} deg)")
    for k in show_keys:
        if k in dists and len(dists[k]["ang_c3_2d_deg"]):
            ls = ":" if "2d" in k else "-"
            h, edges = np.histogram(dists[k]["ang_c3_2d_deg"], bins=bins_a, density=True)
            cent = 0.5 * (edges[:-1] + edges[1:])
            ax.plot(cent, h, ls=ls, lw=1.8, color=MODEL_COLORS.get(k, "#000"), label=MODEL_LABELS.get(k, k))
    ax.set_xlabel("2D Projected C-Si-C Angle (deg)")
    ax.set_ylabel("Density")
    ax.set_title("C. Forward MD vs Held-Out STEM: C-Si-C Bond Angles")

    # D: Summary W1 error bar comparison across motifs
    ax = axes[1, 1]
    lbls = [MODEL_LABELS.get(r["model"], r["model"]) for r in rows]
    x = np.arange(len(rows))
    w = 0.36
    ax.bar(x - w / 2, [r["w1_c3_2d_A"] for r in rows], w, color="#2563EB", label="Si-C3 W1 (A)")
    ax.bar(x + w / 2, [r["w1_c4_2d_A"] for r in rows], w, color="#EA580C", label="Si-C4 W1 (A)")
    ax.set_xticks(x)
    ax.set_xticklabels(lbls, rotation=22, ha="right", fontsize=8)
    ax.set_ylabel("Wasserstein-1 Distance vs Held-Out STEM (A)")
    ax.set_title("D. Forward 3D MD Distributional Generalization Error")
    ax.legend(frameon=False)

    fig.suptitle("Pillar 2: Forward 3D JAX Langevin MD vs Held-Out STEM Frames 35..49", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_pillar3_tersoff_and_dft(
    candidates: list[dict[str, Any]],
    pillar3_out: dict[str, Any],
    out_path: Path,
) -> None:
    """Figure 3: Discovered U(r)/F(r) vs Erhart-Albe Tersoff & DFT + Track F MSM vs DFT."""
    _style()
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.8))
    ea = pillar3_out["erhart_albe_ref"]
    dft = pillar3_out["dft_refs"]
    r = np.asarray(ea["r_grid_A"], dtype=np.float64)
    u_ea = np.asarray(ea["u_sic_eV"], dtype=np.float64)
    f_ea = np.asarray(ea["f_sic_eV_A"], dtype=np.float64)

    # A: U_SiC(r)
    ax = axes[0, 0]
    ax.axvspan(dft["sic3_r0_3d_range_A"][0], dft["sic3_r0_3d_range_A"][1], color="#10B981", alpha=0.14, label="DFT r0_3D (1.72-1.80 A)")
    ax.plot(r, u_ea, "k--", lw=2.2, label="Erhart-Albe SiC-II (Z=3)")
    for cand in candidates:
        p: DigitalTwinParams = cand["params"]
        ls = ":" if not cand["is_3d"] else "-"
        lw = 2.4 if cand["label"] in ("track_D_v4", "track_D_v4_tfree") else 1.5
        ax.plot(r, morse_u(r, p.sic_r0, p.sic_de, p.sic_alpha), ls=ls, lw=lw, color=MODEL_COLORS.get(cand["label"], "#333"), label=MODEL_LABELS.get(cand["label"], cand["label"]))
    ax.set_xlim(1.3, 2.7)
    ax.set_ylim(-5.0, 3.0)
    ax.set_xlabel("r_3D (A)")
    ax.set_ylabel("U_SiC(r) (eV)")
    ax.set_title("A. Potential Well vs Erhart-Albe Tersoff & DFT")
    ax.legend(frameon=False, fontsize=7.5, ncol=2)

    # B: F_SiC(r)
    ax = axes[0, 1]
    ax.plot(r, f_ea, "k--", lw=2.2, label="Erhart-Albe SiC-II (Z=3)")
    for cand in candidates:
        p = cand["params"]
        ls = ":" if not cand["is_3d"] else "-"
        lw = 2.4 if cand["label"] in ("track_D_v4", "track_D_v4_tfree") else 1.5
        ax.plot(r, morse_f(r, p.sic_r0, p.sic_de, p.sic_alpha), ls=ls, lw=lw, color=MODEL_COLORS.get(cand["label"], "#333"))
    ax.axhline(0.0, color="#64748B", lw=0.8)
    ax.set_xlim(1.3, 2.6)
    ax.set_ylim(-10.0, 12.0)
    ax.set_xlabel("r_3D (A)")
    ax.set_ylabel("F_SiC(r) = -dU/dr (eV/A)")
    ax.set_title("B. Restoring Force Law vs Erhart-Albe Tersoff")

    # C: RMSE vs Erhart-Albe & Structural Agreement
    ax = axes[1, 0]
    p3_rows = pillar3_out["rows"]
    x = np.arange(len(p3_rows))
    ax.bar(x, [row["f_rmse_vs_ea_eV_A"] for row in p3_rows], color=[MODEL_COLORS.get(row["model"], "#2563EB") for row in p3_rows])
    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_LABELS.get(row["model"], row["model"]) for row in p3_rows], rotation=22, ha="right", fontsize=8)
    ax.set_ylabel("Force RMSE vs Erhart-Albe (eV/A)")
    ax.set_title("C. Quantitative Deviation from Analytical Tersoff")

    # D: Track F v3 MSM Relative Defect Free Energies vs Bootstrapped Uncertainty
    ax = axes[1, 1]
    msm = pillar3_out.get("track_f_v3_msm", {})
    motifs = msm.get("motifs", [])
    rel_fe = msm.get("relative_free_energy_eV", [])
    rel_err = msm.get("relative_free_energy_err_eV", [])
    if motifs and rel_fe:
        xm = np.arange(len(motifs))
        ax.bar(xm, rel_fe, yerr=rel_err if len(rel_err) == len(rel_fe) else None, capsize=4, color="#2563EB", alpha=0.85)
        ax.set_xticks(xm)
        ax.set_xticklabels([m.replace("_interior", "").replace("_cluster", "") for m in motifs], rotation=20, ha="right", fontsize=8.5)
        ax.set_ylabel("Relative Free Energy dF (eV)")
        ax.set_title("D. Track F v3 Bootstrapped MSM Motif Stability (kBT=0.105 eV)")
    else:
        ax.text(0.5, 0.5, "MSM summary unavailable", ha="center", va="center")

    fig.suptitle("Pillar 3: Analytical Tersoff (Erhart-Albe 2005) & Quantum DFT Benchmark", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_pillar4_ood_generalization(ood_out: dict[str, Any], out_path: Path) -> None:
    """Figure 4: 4-Panel Out-of-Domain (OOD) Generalization Stress Tests."""
    _style()
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.2))

    # A: OOD 1 Uniaxial Tensile Fracture
    ax = axes[0, 0]
    for model, cdict in ood_out["ood1_tensile"]["curves"].items():
        ls = "--" if model == "erhart_albe" else (":" if "2d" in model else "-")
        lw = 2.4 if model in ("erhart_albe", "track_D_v4", "track_D_v4_tfree") else 1.5
        ax.plot(
            100.0 * np.asarray(cdict["strain"]),
            cdict["force_eV_A"],
            ls=ls,
            lw=lw,
            color=MODEL_COLORS.get(model, "#333"),
            label=MODEL_LABELS.get(model, model),
        )
    ax.set_xlabel("Applied Uniaxial Tensile Strain (%)")
    ax.set_ylabel("Sheet Restoring Stress Force / Chain (eV/A)")
    ax.set_title("A. OOD 1: Uniaxial Tensile Stretching & Fracture (0% -> 24%)")
    ax.legend(frameon=False, fontsize=7.5, ncol=2)

    # B: OOD 2 High-Temperature Beam-Shock Stability (Lindemann Ratio)
    ax = axes[0, 1]
    for row in ood_out["ood2_high_temp"]["rows"]:
        ls = ":" if "2d" in row["model"] else "-"
        lw = 2.4 if "track_D_v4" in row["model"] else 1.6
        ax.plot(
            row["temps_K"],
            row["lindemann_ratio"],
            "o" + ls,
            lw=lw,
            color=MODEL_COLORS.get(row["model"], "#333"),
            label=MODEL_LABELS.get(row["model"], row["model"]),
        )
    ax.axhline(0.15, color="#94A3B8", ls="--", lw=1.0, label="Lindemann Melting Threshold (~0.15)")
    ax.set_xlabel("Temperature (K)")
    ax.set_ylabel("Bond-Length Fluctuation sigma(r)/r0")
    ax.set_title("B. OOD 2: High-Temperature Thermal Shock (300 - 3500 K)")
    ax.legend(frameon=False, fontsize=7.5)

    # C: OOD 3 Unseen Defect Topologies (Si-C4, Si-C2 Edge, Si-Si Dimer)
    ax = axes[1, 0]
    drows = ood_out["ood3_defects"]["rows"]
    x = np.arange(len(drows))
    w = 0.25
    ax.bar(x - w, [r["sic4_r_A"] for r in drows], w, color="#2563EB", label="Si-C4 Divacancy r (A)")
    ax.bar(x, [r["sic2_r_A"] for r in drows], w, color="#0D9488", label="Si-C2 Edge r (A)")
    ax.bar(x + w, [r["sisi_dimer_r_A"] for r in drows], w, color="#EA580C", label="Si-Si Dimer r (A)")
    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_LABELS.get(r["model"], r["model"]) for r in drows], rotation=22, ha="right", fontsize=8)
    ax.set_ylabel("Relaxed 3D Equilibrium Bond Length (A)")
    ax.set_title("C. OOD 3: Unseen Defect Topology Generalization")
    ax.set_ylim(0.0, 2.75)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper right")

    # D: OOD 4 Si-C3 Umbrella Inversion Barrier Double-Well
    ax = axes[1, 1]
    zg = np.asarray(ood_out["ood4_umbrella"]["z_grid_A"], dtype=np.float64)
    for model, prof in ood_out["ood4_umbrella"]["profiles"].items():
        ls = "--" if model == "erhart_albe" else (":" if "2d" in model else "-")
        lw = 2.4 if model in ("erhart_albe", "track_D_v4", "track_D_v4_tfree") else 1.5
        ax.plot(zg, prof, ls=ls, lw=lw, color=MODEL_COLORS.get(model, "#333"), label=MODEL_LABELS.get(model, model))
    ax.axvline(0.0, color="#64748B", lw=0.8)
    ax.set_xlabel("Relative Pyramidal Height z_Si - z_C (A)")
    ax.set_ylabel("Relative Inversion Energy E(z) - E_min (eV)")
    ax.set_title("D. OOD 4: Si-C3 Pyramidal Umbrella Inversion Double-Well")
    ax.set_ylim(-0.05, 2.35)
    ax.legend(frameon=False, fontsize=7.3, ncol=2, loc="upper center")

    fig.suptitle("Pillar 4: Out-of-Domain (OOD) Generalization Stress Tests", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
