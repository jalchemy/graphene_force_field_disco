"""Phase 7 Twin Ablations: Study 7A (NES-DiffTRe vs. SimFree-Eq) and Studies 7B/7C."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from gffd.compute import init_jax
from gffd.nes_difftre.benchmarks import evaluate_on_manybody_twin
from gffd.nes_difftre.prior_replay import (
    build_prior_replay_dataset,
    compute_property_retention_report,
)
from gffd.nes_difftre.residual_potential import (
    N_RESIDUAL_PARAMS,
    ErhartAlbeResidualParams,
    compute_ea_residual_basis_energies_nbr,
)
from gffd.nes_difftre.subvolumes import (
    build_stem_subvolume_bank,
    generate_manybody_twin_dataset,
)
from gffd.nes_difftre.trainer_nes import NESConfig, train_nes_difftre
from gffd.nes_difftre.trainer_simfree import SimFreeConfig, train_simfree_eq


def _precompute_twin_force_basis(twin_ds: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precompute linear basis forces (F_true - F_EA, F_phi) on held-out frames 35..49."""
    sp = twin_ds["species"]
    sp_j = jnp.asarray(sp, dtype=jnp.int32)
    ni_j = jnp.asarray(twin_ds["nbr_idx"], dtype=jnp.int32)
    nm_j = jnp.asarray(twin_ds["nbr_mask"], dtype=bool)
    free = ~twin_ds["is_pinned"]

    g_ea_fn = jax.jit(jax.grad(lambda x: compute_ea_residual_basis_energies_nbr(x, sp_j, ni_j, nm_j)[0]))
    j_ph_fn = jax.jit(jax.jacrev(lambda x: compute_ea_residual_basis_energies_nbr(x, sp_j, ni_j, nm_j)[1]))

    df_list, fphi_list = [], []
    for t in range(35, len(twin_ds["frames_3d"])):
        p_j = jnp.asarray(twin_ds["frames_3d"][t], dtype=jnp.float64)
        f_tr = twin_ds["forces_true_eV_A"][t]
        f_ea = -np.asarray(g_ea_fn(p_j), dtype=np.float64)
        f_ph = -np.asarray(j_ph_fn(p_j), dtype=np.float64)
        df_list.append((f_tr - f_ea)[free])
        fphi_list.append(f_ph[:, free, :])

    df = np.stack(df_list, axis=0)      # (15, N_free, 3)
    fphi = np.stack(fphi_list, axis=0)  # (15, 30, N_free, 3)
    return df, fphi, np.ones(1, dtype=bool)


def _annotate_history_rmse(
    history: list[dict[str, Any]],
    df: np.ndarray,
    fphi: np.ndarray,
) -> dict[str, float | None]:
    """Attach exact held-out Twin force RMSE along history steps & extract time-to-thresholds."""
    t_0p45: float | None = None
    t_0p42: float | None = None
    for row in history:
        th = np.asarray(row["theta"], dtype=np.float64)
        pred = np.einsum("p,tpnd->tnd", th, fphi)
        rmse = float(np.sqrt(np.mean(np.sum((pred - df) ** 2, axis=-1))))
        row["twin_force_rmse_eV_A"] = rmse
        if t_0p45 is None and rmse <= 0.45:
            t_0p45 = float(row["wall_time_s"])
        if t_0p42 is None and rmse <= 0.42:
            t_0p42 = float(row["wall_time_s"])
    return {"time_to_0p45_s": t_0p45, "time_to_0p42_s": t_0p42}


def _pack_curves(eff_curves: dict[str, Any]) -> dict[str, Any]:
    return {
        "r_grid_A": [round(float(x), 4) for x in eff_curves["curves"]["r_grid_A"]],
        "u_sic3_eV": [round(float(x), 4) for x in eff_curves["curves"]["u_sic3_eV"]],
        "f_sic3_eV_A": [round(float(x), 4) for x in eff_curves["curves"]["f_sic3_eV_A"]],
        "u_sic4_eV": [round(float(x), 4) for x in eff_curves["curves"]["u_sic4_eV"]],
        "f_sic4_eV_A": [round(float(x), 4) for x in eff_curves["curves"]["f_sic4_eV_A"]],
        "u_sic2_eV": [round(float(x), 4) for x in eff_curves["curves"]["u_sic2_eV"]],
        "f_sic2_eV_A": [round(float(x), 4) for x in eff_curves["curves"]["f_sic2_eV_A"]],
        "u_cc_near_sic4_eV": [round(float(x), 4) for x in eff_curves["curves"]["u_cc_near_sic4_eV"]],
        "f_cc_near_sic4_eV_A": [round(float(x), 4) for x in eff_curves["curves"]["f_cc_near_sic4_eV_A"]],
        "scalars": eff_curves["scalars"],
    }


def _summarize_run(
    run_id: str,
    res: dict[str, Any],
    ev: dict[str, Any],
    ttt: dict[str, float | None],
) -> dict[str, Any]:
    hist = res["history"]
    ess_vals = [float(r["ess_over_m"]) for r in hist]
    snr_vals = [float(r["grad_snr"]) for r in hist]
    ret = res["retention_report"]
    return {
        "run_id": run_id,
        "method": res["method"],
        "config": res["config"],
        "wall_time_s": float(res["wall_time_s"]),
        "sim_steps_cum": int(res["sim_steps_cum"]),
        "ef_evals_cum": int(res["ef_evals_cum"]),
        "mean_ess_over_m": float(np.mean(ess_vals)),
        "min_ess_over_m": float(np.min(ess_vals)),
        "final_grad_snr": float(snr_vals[-1]),
        "time_to_0p45_s": ttt["time_to_0p45_s"],
        "time_to_0p42_s": ttt["time_to_0p42_s"],
        "eval": ev,
        "c2_retention": {
            "max_drift_pct": float(ret["max_drift_pct"]),
            "passes_5pct_gate": bool(ret["passes_5pct_gate"]),
            "drifts_pct": {k: float(v) for k, v in ret["drifts_pct"].items()},
            "properties": {k: float(v) for k, v in ret["properties"].items()},
        },
        "theta": [float(x) for x in res["theta"]],
        "effective_curves": _pack_curves(res["effective_curves"]),
    }


def main() -> None:
    t0_all = time.perf_counter()
    jax_info = init_jax()
    print(f"JAX initialized: v{jax_info['jax_version']} | backend={jax_info['backend']} | x64={jax_info['x64_enabled']}")

    out_dir = Path("results/phase6_compare")
    out_dir.mkdir(parents=True, exist_ok=True)

    twin = generate_manybody_twin_dataset(n_frames=50, seed=42)
    sv_san = build_stem_subvolume_bank(twin["train_frames"], scale_to_ea_lattice=False, seed=42)
    prior_ds = build_prior_replay_dataset(mode="ea_native")
    p_zero = ErhartAlbeResidualParams.zero()
    ref_ret = compute_property_retention_report(p_zero, include_ood1=True)
    df_basis, fphi_basis, _ = _precompute_twin_force_basis(twin)

    # 1. Study 7A: Blind Twin Showdown
    ea_ev = evaluate_on_manybody_twin(p_zero, twin, ref_retention=ref_ret, seed=42)
    print(
        f"[EA Zero] F_all={ea_ev['force_rmse_all_eV_A']:.4f}, F_c4={ea_ev['force_rmse_sic4_eV_A']:.4f}, "
        f"W1_c3={ea_ev['w1_c3_2d_A']:.4f}, W1_c4={ea_ev['w1_c4_2d_A']:.4f}"
    )

    nes_full = train_nes_difftre(sv_san, prior_ds, NESConfig(), train_frames=twin["train_frames"], ref_retention=ref_ret)
    nes_full_ttt = _annotate_history_rmse(nes_full["history"], df_basis, fphi_basis)
    nes_full_ev = evaluate_on_manybody_twin(nes_full["params"], twin, ref_retention=ref_ret, seed=42)

    sf_full = train_simfree_eq(sv_san, prior_ds, SimFreeConfig(), train_frames=twin["train_frames"], ref_retention=ref_ret)
    sf_full_ttt = _annotate_history_rmse(sf_full["history"], df_basis, fphi_basis)
    sf_full_ev = evaluate_on_manybody_twin(sf_full["params"], twin, ref_retention=ref_ret, seed=42)

    sf_tfree = train_simfree_eq(
        sv_san, prior_ds, SimFreeConfig(temperature_free=True), train_frames=twin["train_frames"], ref_retention=ref_ret
    )
    sf_tfree_ttt = _annotate_history_rmse(sf_tfree["history"], df_basis, fphi_basis)
    sf_tfree_ev = evaluate_on_manybody_twin(sf_tfree["params"], twin, ref_retention=ref_ret, seed=42)

    study_7a = {
        "erhart_albe": {
            "run_id": "erhart_albe",
            "method": "Erhart-Albe (2005) Tersoff",
            "wall_time_s": 0.0,
            "sim_steps_cum": 0,
            "ef_evals_cum": 0,
            "eval": ea_ev,
            "c2_retention": {
                "max_drift_pct": 0.0,
                "passes_5pct_gate": True,
                "drifts_pct": ref_ret["drifts_pct"],
                "properties": ref_ret["properties"],
            },
            "theta": [0.0] * N_RESIDUAL_PARAMS,
        },
        "nes_difftre": _summarize_run("nes_difftre", nes_full, nes_full_ev, nes_full_ttt),
        "simfree_eq": _summarize_run("simfree_eq", sf_full, sf_full_ev, sf_full_ttt),
        "simfree_eq_tfree": _summarize_run("simfree_eq_tfree", sf_tfree, sf_tfree_ev, sf_tfree_ttt),
    }

    histories: dict[str, list[dict[str, Any]]] = {
        "twin_nes_difftre": nes_full["history"],
        "twin_simfree_eq": sf_full["history"],
        "twin_simfree_eq_tfree": sf_tfree["history"],
    }

    # 2. Study 7B: NES-DiffTRe Internal Ablations (Horizons, BPTT vs Girsanov, Component Toggles)
    study_7b: dict[str, Any] = {
        "k5_bptt_full": study_7a["nes_difftre"],
    }
    nes_specs = [
        ("k1_bptt", NESConfig(estimator_mode="bptt_1step", horizon_K=1, stage_a_steps=30, stage_b_steps=60)),
        ("k3_bptt", NESConfig(estimator_mode="bptt_kstep", horizon_K=3, stage_a_steps=30, stage_b_steps=60)),
        ("k10_bptt", NESConfig(estimator_mode="bptt_kstep", horizon_K=10, stage_a_steps=25, stage_b_steps=45)),
        ("k5_girsanov", NESConfig(estimator_mode="girsanov_kstep", horizon_K=5, stage_a_steps=30, stage_b_steps=60)),
        ("no_c2", NESConfig(use_c2_prior=False)),
        ("no_c3", NESConfig(use_c3_sanitized=False)),
        ("no_c6", NESConfig(use_c6_energy_drift=False)),
        ("no_c8", NESConfig(use_c8_virial_tconf=False)),
        ("no_c9", NESConfig(use_c9_sink_defense=False)),
    ]
    for name, cfg in nes_specs:
        res = train_nes_difftre(sv_san, prior_ds, cfg, train_frames=twin["train_frames"], ref_retention=ref_ret)
        ttt = _annotate_history_rmse(res["history"], df_basis, fphi_basis)
        ev = evaluate_on_manybody_twin(res["params"], twin, ref_retention=ref_ret, seed=42)
        study_7b[name] = _summarize_run(name, res, ev, ttt)
        histories[f"twin_7b_{name}"] = res["history"]
        print(
            f"[7B:{name:12s}] t={res['wall_time_s']:5.1f}s sim={res['sim_steps_cum']:5d} "
            f"F_all={ev['force_rmse_all_eV_A']:.4f} F_c4={ev['force_rmse_sic4_eV_A']:.4f} "
            f"C2={res['retention_report']['max_drift_pct']:.2f}% ESS/M={study_7b[name]['mean_ess_over_m']:.3f}"
        )

    # 3. Study 7C: SimFree-Eq Internal Ablations
    study_7c: dict[str, Any] = {
        "full": study_7a["simfree_eq"],
        "tfree": study_7a["simfree_eq_tfree"],
    }
    sf_specs = [
        ("no_ybg", SimFreeConfig(use_ybg_virial=False)),
        ("no_eshelby", SimFreeConfig(use_eshelby_dipole=False)),
        ("no_contrastive", SimFreeConfig(use_contrastive_bank=False)),
        ("no_c2", SimFreeConfig(use_c2_prior=False)),
    ]
    for name, cfg in sf_specs:
        res = train_simfree_eq(sv_san, prior_ds, cfg, train_frames=twin["train_frames"], ref_retention=ref_ret)
        ttt = _annotate_history_rmse(res["history"], df_basis, fphi_basis)
        ev = evaluate_on_manybody_twin(res["params"], twin, ref_retention=ref_ret, seed=42)
        study_7c[name] = _summarize_run(name, res, ev, ttt)
        histories[f"twin_7c_{name}"] = res["history"]
        print(
            f"[7C:{name:14s}] t={res['wall_time_s']:5.1f}s sim=0     "
            f"F_all={ev['force_rmse_all_eV_A']:.4f} F_c4={ev['force_rmse_sic4_eV_A']:.4f} "
            f"C2={res['retention_report']['max_drift_pct']:.2f}%"
        )

    summary = {
        "dataset": "Hidden-Truth Many-Body Digital Twin (50 frames @ 950K, 0.035 A CRLB noise, 5% halo dropout)",
        "truth_meta": twin["truth_meta"],
        "subvolume_filter_stats": sv_san["filter_stats"],
        "sanitization_report": sv_san["sanitization_report"],
        "oracle_floors": {"full_30": 0.1207, "sic_ang": 0.1397, "sic_all": 0.1860, "bo_only": 0.2212},
        "study_7a_showdown": study_7a,
        "study_7b_nes_ablations": study_7b,
        "study_7c_simfree_ablations": study_7c,
        "total_runtime_s": float(time.perf_counter() - t0_all),
    }
    (out_dir / "twin_ablations_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "twin_training_histories.json").write_text(json.dumps(histories, indent=2), encoding="utf-8")
    print(f"Phase 7 Twin Ablations completed cleanly in {summary['total_runtime_s']:.1f}s.")


if __name__ == "__main__":
    main()
