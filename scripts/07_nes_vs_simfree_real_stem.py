"""Phase 8 Real HAADF-STEM Benchmark: NES-DiffTRe vs. SimFree-Eq vs. Phase 4/5 Baselines.

Uses Option A lattice-frame calibration: Real STEM training frames (0..34) are
isotropically mapped to U_EA's equilibrium graphene frame (s_lat = 1.4752 / 1.420)
so bulk graphene remains stress-free under mode='ea_native' (C2 <= 2% drift).
All physical distances from forward MD and OOD suites are mapped back to physical
Angstrom via output_length_scale = 1.420 / 1.4752.
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from gffd.compute import EV_PER_A2_TO_NM, GRAPHENE_CC_A, init_jax
from gffd.methods.base import load_stem_split
from gffd.nes_difftre.benchmarks import (
    evaluate_on_real_stem_heldout,
    run_comprehensive_ood_suite,
    run_halo_c_sensitivity_audit,
    run_scaling_benchmark,
)
from gffd.nes_difftre.prior_replay import (
    EA_GRAPHENE_CC_A,
    build_prior_replay_dataset,
    compute_property_retention_report,
)
from gffd.nes_difftre.residual_potential import ErhartAlbeResidualParams, extract_effective_curves
from gffd.nes_difftre.subvolumes import build_stem_subvolume_bank
from gffd.nes_difftre.trainer_nes import NESConfig, train_nes_difftre
from gffd.nes_difftre.trainer_simfree import SimFreeConfig, train_simfree_eq


def _scale_frames(frames: dict[int, dict[str, Any]], scale: float) -> dict[int, dict[str, Any]]:
    """Isotropically rescale frame coordinates (and lattice if present) by ``scale``."""
    out: dict[int, dict[str, Any]] = {}
    for fid, fr in frames.items():
        fr_new = dict(fr)
        if "pos" in fr_new:
            fr_new["pos"] = np.asarray(fr_new["pos"], dtype=np.float64) * float(scale)
        elif "coords_A" in fr_new:
            fr_new["coords_A"] = np.asarray(fr_new["coords_A"], dtype=np.float64) * float(scale)
        out[fid] = fr_new
    return out


def _load_json_if_exists(path: Path) -> dict[str, Any]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def main() -> None:
    init_jax()
    t0_total = time.perf_counter()

    out_dir = Path("results/phase6_compare")
    out_dir.mkdir(parents=True, exist_ok=True)

    s_lat = float(EA_GRAPHENE_CC_A / GRAPHENE_CC_A)
    inv_s_lat = float(GRAPHENE_CC_A / EA_GRAPHENE_CC_A)
    sigma_loc_scaled = 0.038 * s_lat

    stem_tr, stem_val, _meta = load_stem_split()
    stem_tr_scaled = _scale_frames(stem_tr, s_lat)

    subvols = build_stem_subvolume_bank(
        stem_tr_scaled,
        scale_to_ea_lattice=False,
        include_c_bulk=18,
        seed=42,
    )
    prior_ds = build_prior_replay_dataset(mode="ea_native")
    ea_zero = ErhartAlbeResidualParams.zero()
    ref_ret = compute_property_retention_report(ea_zero, include_ood1=True)

    print(
        f"[Phase 8] Loaded STEM split: train={len(stem_tr)} val={len(stem_val)}, "
        f"subvols={len(subvols)}, s_lat={s_lat:.6f}, inv_s_lat={inv_s_lat:.6f}"
    )

    # Train Pareto-best Method B (SimFree-Eq), T_eff-free SimFree-Eq, and Method A (NES-DiffTRe)
    print("[Phase 8] Training simfree_eq ...")
    res_sf = train_simfree_eq(
        subvols,
        prior_ds,
        config=SimFreeConfig(
            n_steps=40,
            lr=0.025,
            kbt_eV=0.1052,
            sigma_loc_A=sigma_loc_scaled,
            include_c8_prior=True,
            eval_c2_every=10,
            seed=42,
        ),
        train_frames=stem_tr_scaled,
        ref_retention=ref_ret,
    )

    print("[Phase 8] Training simfree_eq_tfree ...")
    res_sf_tfree = train_simfree_eq(
        subvols,
        prior_ds,
        config=SimFreeConfig(
            n_steps=40,
            lr=0.025,
            kbt_eV=0.1052,
            sigma_loc_A=sigma_loc_scaled,
            include_c8_prior=False,
            eval_c2_every=10,
            seed=43,
        ),
        train_frames=stem_tr_scaled,
        ref_retention=ref_ret,
    )

    print("[Phase 8] Training nes_difftre (K=5 BPTT) ...")
    res_nes = train_nes_difftre(
        subvols,
        prior_ds,
        config=NESConfig(
            n_steps=30,
            k_bptt=5,
            m_ensemble=6,
            lr=0.025,
            kbt_eV=0.1052,
            sigma_loc_A=sigma_loc_scaled,
            include_c8_prior=True,
            eval_c2_every=10,
            seed=42,
        ),
        train_frames=stem_tr_scaled,
        ref_retention=ref_ret,
    )

    models: dict[str, ErhartAlbeResidualParams] = {
        "erhart_albe": ea_zero,
        "simfree_eq": res_sf["params"],
        "simfree_eq_tfree": res_sf_tfree["params"],
        "nes_difftre": res_nes["params"],
    }
    train_meta: dict[str, dict[str, Any]] = {
        "erhart_albe": {"wall_time_s": 0.0, "sim_steps_cum": 0, "theta": ea_zero.theta.tolist()},
        "simfree_eq": {
            "wall_time_s": float(res_sf["wall_time_s"]),
            "sim_steps_cum": int(res_sf["sim_steps_cum"]),
            "theta": res_sf["params"].theta.tolist(),
        },
        "simfree_eq_tfree": {
            "wall_time_s": float(res_sf_tfree["wall_time_s"]),
            "sim_steps_cum": int(res_sf_tfree["sim_steps_cum"]),
            "theta": res_sf_tfree["params"].theta.tolist(),
        },
        "nes_difftre": {
            "wall_time_s": float(res_nes["wall_time_s"]),
            "sim_steps_cum": int(res_nes["sim_steps_cum"]),
            "theta": res_nes["params"].theta.tolist(),
        },
    }

    a_lat_map = {k: EA_GRAPHENE_CC_A for k in models}
    ls_map = {k: inv_s_lat for k in models}

    print("[Phase 8] Evaluating on held-out STEM frames 35..49 & C2 retention ...")
    heldout_results: dict[str, Any] = {}
    c2_reports: dict[str, Any] = {}
    eff_curves: dict[str, Any] = {}
    for lbl, par in models.items():
        ret = compute_property_retention_report(par, ref_report=ref_ret, include_ood1=True)
        c2_reports[lbl] = ret
        res_val = evaluate_on_real_stem_heldout(
            par,
            stem_val,
            a_lat=EA_GRAPHENE_CC_A,
            kbt_eff_eV=0.1052,
            sigma_loc_A=0.038,
            seed=42,
            output_length_scale=inv_s_lat,
        )
        # Convert array fields to plain lists for JSON serialization
        heldout_results[lbl] = {
            "metrics": res_val["metrics"],
            "distributions": {k: np.asarray(v).tolist() for k, v in res_val["distributions"].items()},
            "stem_heldout": {
                k: (np.asarray(v).tolist() if isinstance(v, np.ndarray) else v)
                for k, v in res_val["stem_heldout"].items()
            },
        }
        eff = extract_effective_curves(par)
        eff_curves[lbl] = {
            "scalars": {
                "sic3": {
                    "r0_A": float(eff["scalars"]["sic3"]["r0_A"]) * inv_s_lat,
                    "k_eV_A2": float(eff["scalars"]["sic3"]["k_eV_A2"]) / (inv_s_lat**2),
                    "k_N_m": (float(eff["scalars"]["sic3"]["k_eV_A2"]) / (inv_s_lat**2)) * EV_PER_A2_TO_NM,
                    "de_eV": float(eff["scalars"]["sic3"]["de_eV"]),
                },
                "sic4": {
                    "r0_A": float(eff["scalars"]["sic4"]["r0_A"]) * inv_s_lat,
                    "k_eV_A2": float(eff["scalars"]["sic4"]["k_eV_A2"]) / (inv_s_lat**2),
                    "de_eV": float(eff["scalars"]["sic4"]["de_eV"]),
                },
            },
            "r_grid_A": (np.asarray(eff["r_grid_A"]) * inv_s_lat).tolist(),
            "u_sic3_eV": np.asarray(eff["u_sic3_eV"]).tolist(),
            "f_sic3_eV_A": (np.asarray(eff["f_sic3_eV_A"]) / inv_s_lat).tolist(),
            "u_sic4_eV": np.asarray(eff["u_sic4_eV"]).tolist(),
            "f_sic4_eV_A": (np.asarray(eff["f_sic4_eV_A"]) / inv_s_lat).tolist(),
        }

    print("[Phase 8] Running comprehensive OOD 1..6 suite ...")
    ood_suite = run_comprehensive_ood_suite(
        models,
        stem_val=stem_val,
        a_lat_map=a_lat_map,
        output_length_scale_map=ls_map,
    )

    print("[Phase 8] Running Halo-C sensitivity audit & scaling benchmark ...")
    halo_audit = run_halo_c_sensitivity_audit(models["simfree_eq"], subvols)
    scaling = run_scaling_benchmark(sizes=(48, 128, 300, 720, 1700))

    # Load Phase 4 & Phase 5 baselines for unified comparison table
    p4_v4 = _load_json_if_exists(Path("results/phase4/track_d_v4_summary.json"))
    p4_val = _load_json_if_exists(Path("results/phase4/validation_summary.json"))

    comparison_rows: list[dict[str, Any]] = []
    for lbl in ["erhart_albe", "simfree_eq", "simfree_eq_tfree", "nes_difftre"]:
        m = heldout_results[lbl]["metrics"]
        sc = eff_curves[lbl]["scalars"]["sic3"]
        c2 = c2_reports[lbl]
        comparison_rows.append(
            {
                "method": lbl,
                "family": "EA_frozen" if lbl == "erhart_albe" else ("SimFree-Eq" if "simfree" in lbl else "NES-DiffTRe"),
                "wall_time_s": train_meta[lbl]["wall_time_s"],
                "sim_steps_cum": train_meta[lbl]["sim_steps_cum"],
                "w1_c3_2d_A": m["w1_c3_2d_A"],
                "ks_c3_2d": m["ks_c3_2d"],
                "w1_c4_2d_A": m["w1_c4_2d_A"],
                "w1_cc_near_si_A": m["w1_cc_near_si_A"],
                "w1_ang_deg": m["w1_ang_deg"],
                "md_c3_2d_med_A": m["md_c3_2d_med_A"],
                "md_c4_2d_med_A": m["md_c4_2d_med_A"],
                "md_z_sic3_A": m["md_z_sic3_A"],
                "md_z_sic4_A": m["md_z_sic4_A"],
                "eff_sic3_r0_A": sc["r0_A"],
                "eff_sic3_k_eV_A2": sc["k_eV_A2"],
                "eff_sic3_de_eV": sc["de_eV"],
                "c2_max_drift_pct": float(c2["max_drift_pct"]),
                "c2_passes_5pct": bool(c2["passes_5pct_gate"]),
            }
        )

    # Append Track D v4 and Consensus v3 reference rows from Phase 4/5 artifacts if present
    if "metrics" in p4_v4:
        vm = p4_v4["metrics"]
        comparison_rows.append(
            {
                "method": "track_D_v4_phase4",
                "family": "2D-Analytical",
                "wall_time_s": float(p4_v4.get("runtime_s", 0.6)),
                "sim_steps_cum": 0,
                "w1_c3_2d_A": float(vm.get("w1_c3_2d_A", float("nan"))),
                "ks_c3_2d": float("nan"),
                "w1_c4_2d_A": float("nan"),
                "w1_cc_near_si_A": float("nan"),
                "w1_ang_deg": float("nan"),
                "md_c3_2d_med_A": float(vm.get("r_c3_2d_A", float("nan"))),
                "md_c4_2d_med_A": float("nan"),
                "md_z_sic3_A": float(vm.get("z_sic3_A", float("nan"))),
                "md_z_sic4_A": float("nan"),
                "eff_sic3_r0_A": float(vm.get("r0_3d_A", float("nan"))),
                "eff_sic3_k_eV_A2": float(vm.get("k_3d_eV_A2", float("nan"))),
                "eff_sic3_de_eV": float("nan"),
                "c2_max_drift_pct": float("nan"),
                "c2_passes_5pct": True,
            }
        )
    if "methods" in p4_val and "consensus_v3" in p4_val["methods"]:
        cv3 = p4_val["methods"]["consensus_v3"]
        comparison_rows.append(
            {
                "method": "consensus_v3_phase5",
                "family": "Pairwise-1D",
                "wall_time_s": float(cv3.get("wall_time_s", 38.62)),
                "sim_steps_cum": 0,
                "w1_c3_2d_A": float(cv3.get("w1_c3_A", float("nan"))),
                "ks_c3_2d": float("nan"),
                "w1_c4_2d_A": float("nan"),
                "w1_cc_near_si_A": float("nan"),
                "w1_ang_deg": float("nan"),
                "md_c3_2d_med_A": float("nan"),
                "md_c4_2d_med_A": float("nan"),
                "md_z_sic3_A": float("nan"),
                "md_z_sic4_A": float("nan"),
                "eff_sic3_r0_A": float(cv3.get("r0_A", float("nan"))),
                "eff_sic3_k_eV_A2": float(cv3.get("k_eV_A2", float("nan"))),
                "eff_sic3_de_eV": float(cv3.get("de_eV", float("nan"))),
                "c2_max_drift_pct": float("nan"),
                "c2_passes_5pct": True,
            }
        )

    # Save CSVs
    if comparison_rows:
        with (out_dir / "comparison_table.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(comparison_rows[0].keys()))
            writer.writeheader()
            writer.writerows(comparison_rows)

    ood_csv_rows = []
    for row in ood_suite["ood1_tensile"]["rows"]:
        ood_csv_rows.append({"dimension": f"OOD1_{row['mode']}", "model": row["model"], **row})
    for row in ood_suite["ood4_umbrella"]["rows"]:
        ood_csv_rows.append({"dimension": "OOD4_umbrella", **row})
    if ood_csv_rows:
        all_keys: list[str] = []
        for r in ood_csv_rows:
            for k in r:
                if k not in all_keys:
                    all_keys.append(k)
        with (out_dir / "ood_summary.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=all_keys)
            writer.writeheader()
            writer.writerows(ood_csv_rows)

    payload = {
        "calibration": {"mode": "ea_native", "s_lat": s_lat, "inv_s_lat": inv_s_lat, "ea_cc_A": EA_GRAPHENE_CC_A, "phys_cc_A": GRAPHENE_CC_A},
        "train_meta": train_meta,
        "heldout_stem": heldout_results,
        "c2_retention": c2_reports,
        "effective_curves": eff_curves,
        "ood_suite": ood_suite,
        "halo_c_audit": halo_audit,
        "scaling": scaling,
        "comparison_table": comparison_rows,
        "total_wall_time_s": float(time.perf_counter() - t0_total),
    }
    (out_dir / "real_stem_benchmark.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    histories = {
        "simfree_eq": res_sf["history"],
        "simfree_eq_tfree": res_sf_tfree["history"],
        "nes_difftre": res_nes["history"],
    }
    (out_dir / "training_histories.json").write_text(json.dumps(histories, indent=2), encoding="utf-8")

    print(f"[Phase 8] Complete in {payload['total_wall_time_s']:.1f}s -> {out_dir}")
    for r in comparison_rows[:4]:
        print(
            f"  {r['method']:18s} t={r['wall_time_s']:5.1f}s sim={r['sim_steps_cum']:5d} "
            f"W1_c3={r['w1_c3_2d_A']:.4f} W1_c4={r['w1_c4_2d_A']:.4f} "
            f"z_c3={r['md_z_sic3_A']:.3f} C2={r['c2_max_drift_pct']:.2f}% ({r['c2_passes_5pct']})"
        )


if __name__ == "__main__":
    main()
