"""Phase 4 orchestrator: 4-pillar validation, Erhart-Albe Tersoff benchmark & OOD generalization."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from gffd.compute import init_jax
from gffd.dashboard import build_interactive_dashboard
from gffd.methods.base import (
    load_digital_twin_blind,
    load_stem_split,
)
from gffd.plotting_phase4 import (
    plot_methods_architecture_and_triangulation,
    plot_pillar2_forward_md_vs_heldout,
    plot_pillar3_tersoff_and_dft,
    plot_pillar4_ood_generalization,
)
from gffd.tersoff_ea import compute_erhart_albe_sic_curves
from gffd.validation import (
    make_candidate_params,
    run_pillar1_twin_ablation,
    run_pillar2_forward_md_heldout,
    run_pillar3_quantum_and_tersoff_benchmark,
    run_pillar4_ood_generalization,
)


def _select_validation_candidates(stem_records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Select top 3D consensus/track models plus a 2D-only contrast model from Real STEM."""
    lookup = {(r["track_id"], r["variant"]): r for r in stem_records}
    specs = [
        ("consensus_3d", "consensus_v3", "consensus_v3"),
        ("consensus_3d", "consensus", "consensus_v2"),
        ("track_B", "v2", "track_B_v2"),
        ("track_D", "v3", "track_D_v3"),
        ("track_G", "v3", "track_G_v3"),
        ("track_A", "v3", "track_A_v3_2d"),
    ]
    cands = []
    for tid, var, lbl in specs:
        if (tid, var) in lookup:
            cands.append(make_candidate_params(lookup[(tid, var)], label=lbl))
    return cands


def main() -> None:
    jax_info = init_jax()
    print(f"JAX initialized: v{jax_info['jax_version']} | backend={jax_info['backend']} | x64={jax_info['x64_enabled']}")

    p3_dir = Path("results/phase3")
    records = json.loads((p3_dir / "comparison_v1_v2.json").read_text(encoding="utf-8"))
    consensus_all = json.loads((p3_dir / "consensus_summary.json").read_text(encoding="utf-8"))
    curves_npz = np.load(p3_dir / "curves_v1_v2.npz")
    curves_dict = {k: curves_npz[k] for k in curves_npz.files}

    twin_records = [r for r in records if r["dataset"] == "digital_twin"]
    stem_records = [r for r in records if r["dataset"] == "real_stem"]

    candidates = _select_validation_candidates(stem_records)
    print(f"Selected {len(candidates)} Real-STEM validation candidates: {[c['label'] for c in candidates]}")

    out_dir = Path("results/phase4")
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Pillar 1: Digital Twin sub-motif & projection ablation
    print("\n--- Pillar 1: Digital Twin Sub-Motif & Projection Ablation ---")
    _, dt_val, truth_dict, truth_curves = load_digital_twin_blind()
    pillar1 = run_pillar1_twin_ablation(twin_records, dt_val, truth_dict, truth_curves)
    print(
        f"  Twin Val medians: Si-C3={pillar1['val_c3_2d_median_A']:.3f} A, "
        f"Si-C4={pillar1['val_c4_2d_median_A']:.3f} A (Truth r0_3D={pillar1['truth_r0_3d_A']:.3f} A)"
    )

    # Pillar 2: Forward 3D Langevin MD vs Held-Out STEM frames 35..49
    print("\n--- Pillar 2: Forward 3D Langevin MD vs Held-Out STEM Frames 35..49 ---")
    _, stem_val, _ = load_stem_split()
    pillar2 = run_pillar2_forward_md_heldout(candidates, stem_val, kbt_eff_eV=0.1052, sigma_loc_A=0.038)
    for row in pillar2["rows"]:
        print(
            f"  [Pillar 2] {row['model']:16s}: Si-C3 med={row['md_c3_2d_med_A']:.3f} A (W1={row['w1_c3_2d_A']:.4f}) | "
            f"Si-C4 med={row['md_c4_2d_med_A']:.3f} A (W1={row['w1_c4_2d_A']:.4f}) | "
            f"ang={row['md_ang_c3_med_deg']:.1f} deg | z={row['md_z_sic3_A']:.3f} A"
        )
    pd.DataFrame(pillar2["rows"]).to_csv(out_dir / "pillar2_forward_md.csv", index=False)

    # Pillar 3: Erhart-Albe (2005) SiC-II Tersoff & Quantum DFT Reference Benchmark
    print("\n--- Pillar 3: Erhart-Albe (2005) Tersoff & Quantum DFT Benchmark ---")
    ea_ref = compute_erhart_albe_sic_curves()
    print(
        f"  Erhart-Albe Z=3 Ref: r0_sic3={ea_ref['r0_sic3_3d_A']:.3f} A, z={ea_ref['z_sic3_A']:.3f} A, "
        f"k_eff={ea_ref['k_sic3_effective_eV_A2']:.2f} eV/A^2, De={ea_ref['de_effective_eV']:.2f} eV"
    )
    pillar3 = run_pillar3_quantum_and_tersoff_benchmark(candidates, stem_records, ea_ref=ea_ref)
    for row in pillar3["rows"]:
        print(
            f"  [Pillar 3] {row['model']:16s}: F_RMSE_EA={row['f_rmse_vs_ea_eV_A']:.3f} eV/A | "
            f"DFT r0={row['within_dft_r0']}, k={row['within_dft_k']}, De={row['within_dft_de']}"
        )

    # Pillar 4: Out-of-Domain (OOD) Generalization Stress Tests
    print("\n--- Pillar 4: Out-of-Domain (OOD) Generalization Suite ---")
    pillar4 = run_pillar4_ood_generalization(candidates)
    print("  [OOD 1 Tensile Fracture Peak Force]:")
    for row in pillar4["ood1_tensile"]["summary"]:
        print(
            f"    {row['model']:16s}: F_peak={row['peak_tensile_force_eV_A']:.2f} eV/A | "
            f"eps_c={100.0*row['critical_strain']:.0f}% | max_r={row['max_bond_len_A']:.3f} A"
        )
    print("  [OOD 2 High-T 300-3500 K Stability]:")
    for row in pillar4["ood2_high_temp"]["rows"]:
        print(
            f"    {row['model']:16s}: all_intact={row['all_intact']} | "
            f"Lindemann(300K,3500K)=({row['lindemann_ratio'][0]:.3f}, {row['lindemann_ratio'][-1]:.3f})"
        )
    print("  [OOD 3 Unseen Defects (Si-C4 / Si-C2 / Si-Si)]:")
    for row in pillar4["ood3_defects"]["rows"]:
        print(
            f"    {row['model']:16s}: SiC4={row['sic4_r_A']:.3f} A (z={row['sic4_z_A']:.3f}) | "
            f"SiC2={row['sic2_r_A']:.3f} A | SiSi={row['sisi_dimer_r_A']:.3f} A"
        )
    print("  [OOD 4 Umbrella Inversion Barrier]:")
    for row in pillar4["ood4_umbrella"]["summary"]:
        print(
            f"    {row['model']:16s}: barrier={row['barrier_eV']:.3f} eV | z_eq={row['z_min_A']:.2f} A | "
            f"sym_diff={row['symmetry_max_diff_eV']:.2e} eV"
        )

    # Save compact OOD CSV table combining summaries
    ood_rows = []
    t1_map = {r["model"]: r for r in pillar4["ood1_tensile"]["summary"]}
    t2_map = {r["model"]: r for r in pillar4["ood2_high_temp"]["rows"]}
    t3_map = {r["model"]: r for r in pillar4["ood3_defects"]["rows"]}
    t4_map = {r["model"]: r for r in pillar4["ood4_umbrella"]["summary"]}
    for m in [r["model"] for r in pillar4["ood1_tensile"]["summary"]]:
        r1, r2, r3, r4 = t1_map.get(m, {}), t2_map.get(m, {}), t3_map.get(m, {}), t4_map.get(m, {})
        ood_rows.append(
            {
                "model": m,
                "ood1_peak_force_eV_A": round(float(r1.get("peak_tensile_force_eV_A", np.nan)), 3),
                "ood1_crit_strain": round(float(r1.get("critical_strain", np.nan)), 3),
                "ood2_all_intact_3500K": r2.get("all_intact"),
                "ood2_lindemann_3500K": round(float(r2["lindemann_ratio"][-1]), 4) if r2.get("lindemann_ratio") else None,
                "ood3_sic4_r_A": round(float(r3.get("sic4_r_A", np.nan)), 4),
                "ood3_sic4_z_A": round(float(r3.get("sic4_z_A", np.nan)), 4),
                "ood3_sic2_r_A": round(float(r3.get("sic2_r_A", np.nan)), 4),
                "ood3_sisi_dimer_r_A": round(float(r3.get("sisi_dimer_r_A", np.nan)), 4),
                "ood4_umbrella_barrier_eV": round(float(r4.get("barrier_eV", np.nan)), 4),
                "ood4_z_eq_A": round(float(r4.get("z_min_A", np.nan)), 3),
            }
        )
    pd.DataFrame(ood_rows).to_csv(out_dir / "ood_generalization.csv", index=False)

    # Save full validation JSON (strip large MD sample arrays for compact JSON)
    p2_clean = {k: v for k, v in pillar2.items() if k not in ("md_distributions",)}
    p2_clean["stem_heldout"] = {
        k: v for k, v in pillar2["stem_heldout"].items() if not isinstance(v, np.ndarray)
    }
    phase4_json = {
        "candidates": [
            {k: v for k, v in c.items() if k != "params"}
            for c in candidates
        ],
        "pillar1": pillar1,
        "pillar2": p2_clean,
        "pillar3": pillar3,
        "pillar4": pillar4,
    }
    with open(out_dir / "validation_summary.json", "w") as f:
        json.dump(phase4_json, f, indent=2)

    print("\nGenerating Phase 4 publication figures and integrated interactive dashboard...")
    plot_methods_architecture_and_triangulation(
        stem_records, ea_ref, pillar3["dft_refs"], fig_dir / "01_methods_architecture_and_pareto.png"
    )
    plot_pillar2_forward_md_vs_heldout(pillar2, fig_dir / "02_pillar2_forward_md_vs_heldout.png")
    plot_pillar3_tersoff_and_dft(candidates, pillar3, fig_dir / "03_pillar3_tersoff_and_dft_benchmark.png")
    plot_pillar4_ood_generalization(pillar4, fig_dir / "04_pillar4_ood_generalization.png")

    dash_p4 = build_interactive_dashboard(
        records=records,
        curves_dict=curves_dict,
        consensus_summary=consensus_all,
        truth_dict=truth_dict,
        truth_curves=truth_curves,
        output_html=out_dir / "dashboard.html",
        phase4_summary=phase4_json,
    )
    print(f"Phase 4 complete! Figures in {fig_dir} | Dashboard: {dash_p4}")


if __name__ == "__main__":
    main()
