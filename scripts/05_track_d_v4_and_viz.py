"""Phase 5/Track D v4 orchestrator: benchmark v4 & Temp-Free ablation + real-time STEM visualisations."""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from gffd.compute import EV_PER_A2_TO_NM, EV_PER_A_TO_NN, init_jax
from gffd.io import load_raw_stem_dataset
from gffd.methods.base import (
    load_digital_twin_blind,
    load_stem_split,
    score_against_heldout,
    score_against_twin,
)
from gffd.methods.elastic_dipole import run_track_d_v3
from gffd.methods.eshelby_bondorder import (
    run_track_d_v4,
    run_track_d_v4_streaming,
    run_track_d_v4_tfree,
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
    run_pillar2_forward_md_heldout,
    run_pillar3_quantum_and_tersoff_benchmark,
    run_pillar4_ood_generalization,
)
from gffd.viz_track_d_v4 import (
    build_realtime_learning_html,
    plot_ebd_method_and_pareto,
    plot_ebd_validation_and_ood,
    plot_track_d_v4_manybody_validation,
    plot_track_d_v4_realtime_storyboard,
    render_track_d_v4_learning_gif,
)


def _track_to_record(res: Any, runtime_s: float, w1_sic: float, twin_metrics: tuple[float, float, float] | None) -> dict[str, Any]:
    d = {
        "track_id": res.track_id,
        "variant": res.variant,
        "name": res.name,
        "dataset": res.dataset,
        "is_3d_deprojected": bool(res.is_3d_deprojected),
        "temperature_free": bool(res.temperature_free),
        "r0_sic_A": float(res.r0_sic_A),
        "r0_sic_err_A": float(res.r0_sic_err_A or 0.0),
        "k_sic_eV_A2": float(res.k_sic_eV_A2),
        "k_sic_N_m": float(res.k_sic_eV_A2 * EV_PER_A2_TO_NM),
        "k_sic_err_eV_A2": float(res.k_sic_err_eV_A2 or 0.0),
        "de_sic_eV": float(res.de_sic_eV),
        "de_sic_err_eV": float(res.de_sic_err_eV or 0.0),
        "fmax_sic_eV_A": float(res.fmax_sic_eV_A),
        "fmax_sic_nN": float(res.fmax_sic_eV_A * EV_PER_A_TO_NN),
        "buckling_z_A": float(res.buckling_z_A or 0.0),
        "heldout_w1_sic_A": float(w1_sic),
        "runtime_s": float(runtime_s),
        "self_runtime_s": float(runtime_s),
        "extras": res.extras,
        "u_sic_eV": res.u_sic_eV,
    }
    if twin_metrics is not None:
        d["twin_r0_err_A"] = float(twin_metrics[0])
        d["twin_k_rel_err"] = float(twin_metrics[1])
        d["twin_force_rmse_eV_A"] = float(twin_metrics[2])
    else:
        d["twin_r0_err_A"] = None
        d["twin_k_rel_err"] = None
        d["twin_force_rmse_eV_A"] = None
    return d


def main() -> None:
    jax_info = init_jax()
    print(f"JAX initialized: v{jax_info['jax_version']} | backend={jax_info['backend']} | x64={jax_info['x64_enabled']}")

    dt_train, dt_val, truth_dict, truth_curves = load_digital_twin_blind()
    stem_train, stem_val, _ = load_stem_split()
    stem_stack, _ = load_raw_stem_dataset()

    # Warm up JIT once before timing benchmark
    _ = run_track_d_v4(dt_train, "digital_twin", kbt_eff_eV=0.0819)
    _ = run_track_d_v4_tfree(dt_train, "digital_twin")

    records: list[dict[str, Any]] = []
    rec_objs: dict[tuple[str, str], dict[str, Any]] = {}

    for ds, tr, vl, kbt, is_tw in [
        ("digital_twin", dt_train, dt_val, 0.0819, True),
        ("real_stem", stem_train, stem_val, 0.1052, False),
    ]:
        for var, runner in [
            ("v3", lambda t, d: run_track_d_v3(t, d)),
            ("v4", lambda t, d, k=kbt: run_track_d_v4(t, d, kbt_eff_eV=k)),
            ("v4_tfree", lambda t, d: run_track_d_v4_tfree(t, d)),
        ]:
            t0 = time.perf_counter()
            res = runner(tr, ds)
            dt_s = time.perf_counter() - t0
            w1_sic, _ = score_against_heldout(res, vl, kbt_eval_eV=kbt)
            tw_m = score_against_twin(res, truth_dict, truth_curves) if is_tw else None
            rec = _track_to_record(res, dt_s, w1_sic, tw_m)
            records.append(rec)
            rec_objs[(ds, var)] = rec

            mb = res.extras.get("manybody_params", {})
            print(
                f"[{ds:12s} | {var:8s}] t={dt_s:.3f}s | r0={res.r0_sic_A:.4f}+/-{rec['r0_sic_err_A']:.4f} A | "
                f"k={res.k_sic_eV_A2:.2f}+/-{rec['k_sic_err_eV_A2']:.2f} | De={res.de_sic_eV:.3f} eV | "
                f"z={rec['buckling_z_A']:.3f} A | g_bo={mb.get('sic_gamma_bo', 0.0):.4f} "
                f"(r4={mb.get('r0_sic4_A', res.r0_sic_A):.3f}) | W1={w1_sic:.4f}"
                + (f" | tw_F_RMSE={tw_m[2]:.3f}" if tw_m else "")
            )

    # Save tidy comparison CSV
    csv_cols = [
        "dataset",
        "track_id",
        "variant",
        "temperature_free",
        "r0_sic_A",
        "r0_sic_err_A",
        "k_sic_eV_A2",
        "k_sic_N_m",
        "k_sic_err_eV_A2",
        "de_sic_eV",
        "fmax_sic_eV_A",
        "fmax_sic_nN",
        "buckling_z_A",
        "heldout_w1_sic_A",
        "twin_r0_err_A",
        "twin_k_rel_err",
        "twin_force_rmse_eV_A",
        "runtime_s",
    ]
    out_dir = Path("results/phase4")
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{k: r[k] for k in csv_cols} for r in records]).to_csv(
        out_dir / "track_d_v4_comparison.csv", index=False
    )

    # Load Consensus v3 & Track A v3 (2D contrast) from Phase 3 for unified benchmark comparison
    p3_records = json.loads(Path("results/phase3/comparison_v1_v2.json").read_text(encoding="utf-8"))
    stem_p3 = [r for r in p3_records if r["dataset"] == "real_stem"]
    twin_p3 = [r for r in p3_records if r["dataset"] == "digital_twin"]
    cons_v3_rec = next(r for r in stem_p3 if r["track_id"] == "consensus_3d" and r["variant"] == "consensus_v3")
    track_a_rec = next(r for r in stem_p3 if r["track_id"] == "track_A" and r["variant"] == "v3")

    # Focused Phase 4/5 validation: EBD (Track D v4), EBD-TFree, Track D v3, Consensus v3 & 2D Contrast
    cands = [
        make_candidate_params(rec_objs[("real_stem", "v4")], label="track_D_v4"),
        make_candidate_params(rec_objs[("real_stem", "v4_tfree")], label="track_D_v4_tfree"),
        make_candidate_params(rec_objs[("real_stem", "v3")], label="track_D_v3"),
        make_candidate_params(cons_v3_rec, label="consensus_v3"),
        make_candidate_params(track_a_rec, label="track_A_v3_2d"),
    ]

    print("\n--- Track D v4 Validation: Pillar 2 Forward MD vs Held-Out STEM (35..49) ---")
    pillar2 = run_pillar2_forward_md_heldout(cands, stem_val, kbt_eff_eV=0.1052, sigma_loc_A=0.038)
    for rw in pillar2["rows"]:
        print(
            f"  {rw['model']:17s}: Si-C3={rw['md_c3_2d_med_A']:.3f} A (W1={rw['w1_c3_2d_A']:.4f}) | "
            f"Si-C4={rw['md_c4_2d_med_A']:.3f} A (W1={rw['w1_c4_2d_A']:.4f}) | z={rw['md_z_sic3_A']:.3f} A"
        )

    print("\n--- Track D v4 Validation: Pillar 3 Analytical Erhart-Albe & DFT Brackets ---")
    ea_ref = compute_erhart_albe_sic_curves()
    pillar3 = run_pillar3_quantum_and_tersoff_benchmark(cands, stem_p3, ea_ref=ea_ref)
    for rw in pillar3["rows"]:
        print(
            f"  {rw['model']:17s}: F_RMSE_EA={rw['f_rmse_vs_ea_eV_A']:.3f} eV/A | "
            f"DFT r0={rw['within_dft_r0']}, k={rw['within_dft_k']}, De={rw['within_dft_de']}"
        )

    print("\n--- Track D v4 Validation: Pillar 4 OOD Generalization Stress Tests ---")
    pillar4 = run_pillar4_ood_generalization(cands)
    for rw in pillar4["ood3_defects"]["rows"]:
        print(
            f"  [OOD3] {rw['model']:16s}: SiC4={rw['sic4_r_A']:.3f} (z={rw['sic4_z_A']:.3f}) | "
            f"SiC2={rw['sic2_r_A']:.3f} | SiSi={rw['sisi_dimer_r_A']:.3f}"
        )
    for rw in pillar4["ood4_umbrella"]["summary"]:
        print(
            f"  [OOD4] {rw['model']:16s}: barrier={rw['barrier_eV']:.3f} eV | "
            f"z_eq={rw['z_min_A']:.3f} A | sym={rw['symmetry_max_diff_eV']:.2e} eV"
        )

    # Real-time streaming discovery across frames 0..34 on Real STEM
    print("\n--- Running Real-Time Streaming Discovery (Frames 1..35) ---")
    streaming_out = run_track_d_v4_streaming(stem_train, "real_stem", kbt_eff_eV=0.1052, sigma_loc_A=0.038)
    upd_ms = [s["update_ms"] for s in streaming_out["history_v4"]]
    print(f"  Streaming warm per-frame JAX solve: mean={np.mean(upd_ms):.1f} ms, median={np.median(upd_ms):.1f} ms")

    # Render interactive HTML + storyboard PNG + animated GIF + many-body validation PNG
    build_realtime_learning_html(
        streaming_out,
        stem_train,
        ea_ref=ea_ref,
        out_path=out_dir / "track_d_v4_learning_viz.html",
        haadf_stack=stem_stack,
    )
    plot_track_d_v4_realtime_storyboard(
        streaming_out,
        stem_train,
        ea_ref=ea_ref,
        out_path=fig_dir / "05_track_d_v4_realtime_learning.png",
    )
    render_track_d_v4_learning_gif(
        streaming_out,
        stem_train,
        ea_ref=ea_ref,
        out_path=fig_dir / "05_track_d_v4_realtime_learning.gif",
    )
    plot_track_d_v4_manybody_validation(
        rec_objs[("real_stem", "v3")],
        rec_objs[("real_stem", "v4")],
        rec_objs[("real_stem", "v4_tfree")],
        cons_v3_rec,
        pillar2,
        pillar3,
        pillar4,
        out_path=fig_dir / "06_track_d_v4_manybody_validation.png",
    )
    plot_methods_architecture_and_triangulation(
        stem_p3,
        ea_ref,
        pillar3["dft_refs"],
        fig_dir / "01_methods_architecture_and_pareto.png",
        v4_records=[rec_objs[("real_stem", "v4")], rec_objs[("real_stem", "v4_tfree")]],
    )
    plot_pillar2_forward_md_vs_heldout(pillar2, fig_dir / "02_pillar2_forward_md_vs_heldout.png")
    plot_pillar3_tersoff_and_dft(cands, pillar3, fig_dir / "03_pillar3_tersoff_and_dft_benchmark.png")
    plot_pillar4_ood_generalization(pillar4, fig_dir / "04_pillar4_ood_generalization.png")
    plot_ebd_method_and_pareto(
        streaming_out,
        stem_train,
        rec_objs[("real_stem", "v4")],
        rec_objs[("real_stem", "v4_tfree")],
        track_a_rec,
        ea_ref,
        twin_p3,
        [rec_objs[("digital_twin", "v4")], rec_objs[("digital_twin", "v4_tfree")]],
        out_path=fig_dir / "07_ebd_method_and_pareto.png",
    )
    plot_ebd_validation_and_ood(
        pillar2,
        pillar3,
        pillar4,
        out_path=fig_dir / "08_ebd_validation_and_ood.png",
    )

    summary_payload = {
        "records": [
            {k: v for k, v in r.items() if k != "u_sic_eV"}
            for r in records
        ],
        "pillar2_rows": pillar2["rows"],
        "pillar3_rows": pillar3["rows"],
        "pillar4_ood1_summary": pillar4["ood1_tensile"]["summary"],
        "pillar4_ood2_rows": pillar4["ood2_high_temp"]["rows"],
        "pillar4_ood3_rows": pillar4["ood3_defects"]["rows"],
        "pillar4_ood4_summary": pillar4["ood4_umbrella"]["summary"],
        "streaming_summary": {
            "n_frames": len(streaming_out["history_v4"]),
            "mean_update_ms": float(np.mean(upd_ms)),
            "median_update_ms": float(np.median(upd_ms)),
            "frame1_v4": {
                k: streaming_out["history_v4"][0][k]
                for k in ("r0_sic_A", "r0_sic4_A", "k_sic_eV_A2", "de_sic_eV", "buckling_z_A", "gamma_bo")
            },
            "frame35_v4": {
                k: streaming_out["history_v4"][-1][k]
                for k in ("r0_sic_A", "r0_sic4_A", "k_sic_eV_A2", "de_sic_eV", "buckling_z_A", "gamma_bo")
            },
        },
        "candidate_params": [
            {k: (asdict(v) if k == "params" else v) for k, v in c.items()}
            for c in cands
        ],
    }
    (out_dir / "track_d_v4_summary.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    print("\nTrack D v4 suite & real-time STEM learning visualisations complete!")


if __name__ == "__main__":
    main()
