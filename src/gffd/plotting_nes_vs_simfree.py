"""Publication figures for Phase 9: NES-DiffTRe vs. SimFree-Eq Comparative Benchmark."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_COLORS = {
    "erhart_albe": "#64748b",
    "EA_zero": "#64748b",
    "simfree_eq": "#0f766e",
    "simfree_eq_tfree": "#14b8a6",
    "nes_difftre": "#d97706",
    "nes_k1": "#f59e0b",
    "nes_k3": "#ea580c",
    "nes_k10": "#b45309",
    "girsanov_kstep": "#7c3aed",
    "track_D_v4_phase4": "#2563eb",
    "consensus_v3_phase5": "#4f46e5",
}


def _style_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, alpha=0.25, linestyle="--", linewidth=0.7)


def generate_phase9_figures(
    twin_summary_path: Path | str = "results/phase6_compare/twin_ablations_summary.json",
    twin_hist_path: Path | str = "results/phase6_compare/twin_training_histories.json",
    real_bench_path: Path | str = "results/phase6_compare/real_stem_benchmark.json",
    real_hist_path: Path | str = "results/phase6_compare/training_histories.json",
    out_dir: Path | str = "results/phase6_compare/figures",
) -> list[Path]:
    """Render the 3 publication-quality Phase 9 figures and return their paths."""
    twin_sum = json.loads(Path(twin_summary_path).read_text(encoding="utf-8"))
    twin_hist = json.loads(Path(twin_hist_path).read_text(encoding="utf-8"))
    real_bench = json.loads(Path(real_bench_path).read_text(encoding="utf-8"))
    real_hist = json.loads(Path(real_hist_path).read_text(encoding="utf-8"))

    fig_dir = Path(out_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10.5, "axes.titleweight": "bold"})

    paths: list[Path] = []

    # ------------------------------------------------------------------
    # Figure 1: Optimization Dynamics & Compute Efficiency
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=200)

    # Panel A: Twin optimization vs step / sim steps
    ax = axes[0]
    for key, label, ls in [
        ("simfree_eq", "SimFree-Eq (0 sim steps)", "-"),
        ("nes_difftre", "NES-DiffTRe (K=5 BPTT)", "-"),
        ("nes_k10", "NES-DiffTRe (K=10 BPTT)", "--"),
        ("girsanov_kstep", "Girsanov Reweight", ":"),
    ]:
        h = twin_hist.get(key, [])
        if not h:
            continue
        steps = [r["step"] for r in h]
        vals = [r.get("eval_force_rmse", r.get("loss", np.nan)) for r in h]
        ax.plot(steps, vals, label=label, color=_COLORS.get(key, "#334155"), linestyle=ls, lw=2.0)
    oracle = twin_sum.get("c1_oracle_floors", {}).get("full_30", 0.1207)
    ea_f = twin_sum.get("ea_zero", {}).get("force_rmse_all_eV_A", 0.5494)
    ax.axhline(ea_f, color="#64748b", ls="--", lw=1.2, label=f"EA frozen ({ea_f:.3f})")
    ax.axhline(oracle, color="#16a34a", ls="-.", lw=1.3, label=f"C1 Oracle floor ({oracle:.3f})")
    ax.set_title("A. Many-Body Twin Convergence")
    ax.set_xlabel("Optimization Step")
    ax.set_ylabel("Force RMSE (eV/Å)")
    ax.legend(fontsize=7.5, frameon=False, loc="upper right")
    _style_ax(ax)

    # Panel B: Real STEM optimization loss & C2 drift
    ax = axes[1]
    for key, label in [
        ("simfree_eq", "SimFree-Eq"),
        ("simfree_eq_tfree", "SimFree-Eq (T-free)"),
        ("nes_difftre", "NES-DiffTRe (K=5)"),
    ]:
        h = real_hist.get(key, [])
        if not h:
            continue
        steps = [r["step"] for r in h]
        losses = [r.get("loss", np.nan) for r in h]
        ax.plot(steps, losses, label=label, color=_COLORS.get(key, "#334155"), lw=2.0)
    ax.set_title("B. Real HAADF-STEM Training Loss")
    ax.set_xlabel("Optimization Step")
    ax.set_ylabel("Composite Objective Loss")
    ax.legend(fontsize=8.0, frameon=False)
    _style_ax(ax)

    # Panel C: Pareto Frontier (Twin Force RMSE vs Wall Time)
    ax = axes[2]
    pareto_pts: list[tuple[str, float, float, int]] = []
    for group in ("study_7a_showdown", "study_7b_nes", "study_7c_simfree"):
        for k, row in twin_sum.get(group, {}).items():
            if k in {"simfree_eq", "simfree_eq_tfree", "nes_difftre", "nes_k1", "nes_k3", "nes_k10", "girsanov_kstep", "no_eshelby", "no_c8"}:
                pareto_pts.append((k, float(row["wall_time_s"]), float(row["force_rmse_all_eV_A"]), int(row.get("sim_steps_cum", 0))))
    for k, wt, fr, sim in pareto_pts:
        c = _COLORS.get(k, "#475569")
        marker = "o" if sim == 0 else "D"
        ax.scatter(wt, fr, color=c, marker=marker, s=68, edgecolor="white", linewidth=0.8, zorder=4)
        ax.annotate(k, (wt, fr), textcoords="offset points", xytext=(5, 4), fontsize=7.5)
    ax.axhline(oracle, color="#16a34a", ls="-.", lw=1.1, label="C1 Oracle")
    ax.set_title("C. Pareto Frontier (Accuracy vs. Time)")
    ax.set_xlabel("Training Wall Time (s)")
    ax.set_ylabel("Twin Force RMSE (eV/Å)")
    _style_ax(ax)

    fig.tight_layout()
    p1 = fig_dir / "01_optimization_dynamics_and_compute.png"
    fig.savefig(p1, dpi=200)
    plt.close(fig)
    paths.append(p1)

    # ------------------------------------------------------------------
    # Figure 2: Twin Ablations, Real STEM Accuracy & Effective Potentials
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7), dpi=200)

    # Panel A: Twin ablation bars
    ax = axes[0]
    ab_items: list[tuple[str, float, float]] = [
        ("EA_zero", twin_sum["ea_zero"]["force_rmse_all_eV_A"], twin_sum["ea_zero"]["force_rmse_sic4_eV_A"]),
        ("simfree_eq", twin_sum["study_7a_showdown"]["simfree_eq"]["force_rmse_all_eV_A"], twin_sum["study_7a_showdown"]["simfree_eq"]["force_rmse_sic4_eV_A"]),
        ("nes_difftre", twin_sum["study_7a_showdown"]["nes_difftre"]["force_rmse_all_eV_A"], twin_sum["study_7a_showdown"]["nes_difftre"]["force_rmse_sic4_eV_A"]),
        ("nes_k10", twin_sum["study_7b_nes"]["nes_k10"]["force_rmse_all_eV_A"], twin_sum["study_7b_nes"]["nes_k10"]["force_rmse_sic4_eV_A"]),
        ("no_c3 (NES)", twin_sum["study_7b_nes"]["no_c3"]["force_rmse_all_eV_A"], twin_sum["study_7b_nes"]["no_c3"]["force_rmse_sic4_eV_A"]),
        ("no_ybg (SF)", twin_sum["study_7c_simfree"]["no_ybg"]["force_rmse_all_eV_A"], twin_sum["study_7c_simfree"]["no_ybg"]["force_rmse_sic4_eV_A"]),
        ("no_eshelby", twin_sum["study_7c_simfree"]["no_eshelby"]["force_rmse_all_eV_A"], twin_sum["study_7c_simfree"]["no_eshelby"]["force_rmse_sic4_eV_A"]),
    ]
    x = np.arange(len(ab_items))
    w = 0.36
    ax.bar(x - w / 2, [it[1] for it in ab_items], width=w, color="#0f766e", label="All Atoms RMSE")
    ax.bar(x + w / 2, [it[2] for it in ab_items], width=w, color="#d97706", label="Si-C4 RMSE")
    ax.axhline(oracle, color="#16a34a", ls="-.", lw=1.2, label="C1 Oracle")
    ax.set_xticks(x)
    ax.set_xticklabels([it[0] for it in ab_items], rotation=32, ha="right", fontsize=8)
    ax.set_ylabel("Force RMSE (eV/Å)")
    ax.set_title("A. Twin & Ablation Force Accuracy")
    ax.legend(fontsize=7.5, frameon=False)
    _style_ax(ax)

    # Panel B: Real STEM held-out W1 metrics
    ax = axes[1]
    stem_models = ["erhart_albe", "simfree_eq", "simfree_eq_tfree", "nes_difftre"]
    w1_c3 = [real_bench["heldout_stem"][m]["metrics"]["w1_c3_2d_A"] for m in stem_models]
    w1_c4 = [real_bench["heldout_stem"][m]["metrics"]["w1_c4_2d_A"] for m in stem_models]
    w1_cc = [real_bench["heldout_stem"][m]["metrics"]["w1_cc_near_si_A"] for m in stem_models]
    xm = np.arange(len(stem_models))
    wb = 0.25
    ax.bar(xm - wb, w1_c3, width=wb, color="#0f766e", label="W1 Si-C3 (2D)")
    ax.bar(xm, w1_c4, width=wb, color="#2563eb", label="W1 Si-C4 (2D)")
    ax.bar(xm + wb, w1_cc, width=wb, color="#d97706", label="W1 C-C near Si")
    ax.set_xticks(xm)
    ax.set_xticklabels(stem_models, rotation=20, ha="right", fontsize=8.5)
    ax.set_ylabel("Wasserstein W1 Distance (Å)")
    ax.set_title("B. Held-Out STEM 35..49 Bond Accuracy")
    ax.legend(fontsize=7.5, frameon=False)
    _style_ax(ax)

    # Panel C: Effective U(r) curves for Si-C3 & Si-C4
    ax = axes[2]
    for m, label, ls in [
        ("erhart_albe", "EA frozen (Si-C3)", "--"),
        ("simfree_eq", "SimFree-Eq (Si-C3)", "-"),
        ("nes_difftre", "NES-DiffTRe (Si-C3)", "-."),
    ]:
        ec = real_bench["effective_curves"][m]
        r = np.asarray(ec["r_grid_A"])
        u = np.asarray(ec["u_sic3_eV"])
        mask = (r >= 1.35) & (r <= 2.75)
        ax.plot(r[mask], u[mask], label=label, color=_COLORS[m], linestyle=ls, lw=2.0)
    ec_sf = real_bench["effective_curves"]["simfree_eq"]
    r_sf = np.asarray(ec_sf["r_grid_A"])
    mask_sf = (r_sf >= 1.35) & (r_sf <= 2.75)
    ax.plot(r_sf[mask_sf], np.asarray(ec_sf["u_sic4_eV"])[mask_sf], label="SimFree-Eq (Si-C4)", color="#2563eb", lw=1.8, ls=":")
    ax.axhline(0.0, color="#94a3b8", lw=0.8)
    ax.set_ylim(-5.2, 3.5)
    ax.set_title("C. Effective 3D Bond Potentials U(r)")
    ax.set_xlabel("3D Bond Distance r (Å)")
    ax.set_ylabel("Effective Energy U(r) (eV)")
    ax.legend(fontsize=7.5, frameon=False)
    _style_ax(ax)

    fig.tight_layout()
    p2 = fig_dir / "02_twin_and_real_stem_accuracy.png"
    fig.savefig(p2, dpi=200)
    plt.close(fig)
    paths.append(p2)

    # ------------------------------------------------------------------
    # Figure 3: OOD Transferability & System-Size Scaling
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=200)
    ood = real_bench["ood_suite"]

    # Panel A: OOD 1 Uniaxial Tensile Fracture
    ax = axes[0]
    strains = np.asarray(ood["ood1_tensile"]["curves"]["uniaxial"]["strains"]) * 100.0
    for m, label in [("erhart_albe", "EA frozen"), ("simfree_eq", "SimFree-Eq"), ("nes_difftre", "NES-DiffTRe")]:
        fc = ood["ood1_tensile"]["curves"]["uniaxial"]["models"].get(m, [])
        if fc:
            ax.plot(strains, fc, label=label, color=_COLORS[m], lw=2.0)
    ax.set_title("A. OOD 1: Uniaxial Strain-to-Fracture")
    ax.set_xlabel("Applied Uniaxial Strain (%)")
    ax.set_ylabel("Tensile Force per Edge Atom (eV/Å)")
    ax.legend(fontsize=8.0, frameon=False)
    _style_ax(ax)

    # Panel B: OOD 4 Umbrella Inversion Barrier
    ax = axes[1]
    z_grid = np.asarray(ood["ood4_umbrella"]["z_grid_A"])
    for m, label in [("erhart_albe", "EA frozen"), ("simfree_eq", "SimFree-Eq"), ("nes_difftre", "NES-DiffTRe")]:
        prof = ood["ood4_umbrella"]["profiles"].get(m, [])
        if prof:
            ax.plot(z_grid, prof, label=label, color=_COLORS[m], lw=2.0)
    ax.set_title("B. OOD 4: Si-C3 Umbrella Double-Well")
    ax.set_xlabel("Out-of-Plane Height z (Å)")
    ax.set_ylabel("Relative Energy (eV)")
    ax.legend(fontsize=8.0, frameon=False)
    _style_ax(ax)

    # Panel C: System-Size Scaling
    ax = axes[2]
    sc_rows = real_bench.get("scaling", [])
    if sc_rows:
        natoms = [r["n_atoms"] for r in sc_rows]
        t_step = [r["step_time_ms"] for r in sc_rows]
        ax.plot(natoms, t_step, marker="o", color="#0f766e", lw=2.2, label="JIT Step Time (ms)")
        ax.set_xscale("log")
        ax.set_yscale("log")
    ax.set_title("C. Neighbor-List Force Scaling")
    ax.set_xlabel("System Size N (atoms)")
    ax.set_ylabel("Step Time (ms)")
    ax.legend(fontsize=8.0, frameon=False)
    _style_ax(ax)

    fig.tight_layout()
    p3 = fig_dir / "03_ood_transferability_and_scaling.png"
    fig.savefig(p3, dpi=200)
    plt.close(fig)
    paths.append(p3)

    return paths
