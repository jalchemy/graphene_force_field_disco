"""Joint 3D-2D consensus force field and epistemic uncertainty quantification."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from gffd.compute import EV_PER_A2_TO_NM, EV_PER_A_TO_NN
from gffd.methods.base import (
    DEFAULT_R_GRID,
    TrackResult,
    fit_morse_to_u,
)

# Default physically grounded prior weights if twin calibration is omitted:
# Track B (3D IBI) and Track G (Latent-3D Bayesian) resolve both r0, k, De, z directly;
# Track D (Elastic Dipole) anchors r0 and k without temperature;
# Track C (3D Dynamometer) independently anchors F(r) and k.
DEFAULT_3D_WEIGHTS: dict[str, float] = {
    "track_B": 0.35,
    "track_G": 0.35,
    "track_D": 0.15,
    "track_C": 0.15,
}


def compute_twin_calibrated_weights(
    twin_v2_results: list[TrackResult],
    track_ids: tuple[str, ...] = ("track_B", "track_C", "track_D", "track_G"),
) -> dict[str, float]:
    """Compute normalized inverse-error weights from blind Digital Twin v2 performance."""
    by_id = {r.track_id: r for r in twin_v2_results if r.track_id in track_ids}
    if not by_id:
        return dict(DEFAULT_3D_WEIGHTS)

    raw_scores: dict[str, float] = {}
    for tid, res in by_id.items():
        r0_err = abs(float(res.twin_r0_err_A)) if res.twin_r0_err_A is not None else 0.05
        k_rel = abs(float(res.twin_k_rel_err)) if res.twin_k_rel_err is not None else 0.40
        f_rmse = float(res.twin_force_rmse_eV_A) if res.twin_force_rmse_eV_A is not None else 0.50
        w1 = float(res.heldout_w1_sic_A) if res.heldout_w1_sic_A is not None else 0.04
        # Combined dimensionless composite loss across bond length, stiffness, force curve, and held-out W1
        loss = (r0_err / 0.02) ** 2 + (k_rel / 0.15) ** 2 + (f_rmse / 0.25) ** 2 + (w1 / 0.03) ** 2
        raw_scores[tid] = 1.0 / (0.15 + loss)

    total = sum(raw_scores.values())
    if total <= 0.0 or not np.isfinite(total):
        n = len(by_id)
        return {tid: 1.0 / n for tid in by_id}
    return {tid: float(val / total) for tid, val in raw_scores.items()}


def compute_parameter_specific_twin_weights(
    twin_results: list[TrackResult],
    track_ids: tuple[str, ...] = ("track_B", "track_C", "track_D", "track_G"),
) -> dict[str, dict[str, float]]:
    """Compute separate Twin-calibrated inverse-error weights for r0, k, De, z, and F(r).

    Fixes v2's single-scalar-weight flaw where Track D (no independent De model)
    received top global weight across parameters.
    """
    by_id = {r.track_id: r for r in twin_results if r.track_id in track_ids}
    if not by_id:
        base = dict(DEFAULT_3D_WEIGHTS)
        no_d = {k: v for k, v in base.items() if k != "track_D"}
        s_nd = sum(no_d.values()) or 1.0
        no_d = {k: v / s_nd for k, v in no_d.items()}
        return {"r0": base, "k": base, "de": no_d, "z": base, "curve": base}

    def _norm(raw: dict[str, float]) -> dict[str, float]:
        tot = sum(raw.values())
        if tot <= 0.0 or not np.isfinite(tot):
            return {k: 1.0 / len(raw) for k in raw}
        return {k: float(v / tot) for k, v in raw.items()}

    w_r0: dict[str, float] = {}
    w_k: dict[str, float] = {}
    w_de: dict[str, float] = {}
    w_z: dict[str, float] = {}
    w_curve: dict[str, float] = {}

    for tid, res in by_id.items():
        r0_err = abs(float(res.twin_r0_err_A)) if res.twin_r0_err_A is not None else 0.05
        k_rel = abs(float(res.twin_k_rel_err)) if res.twin_k_rel_err is not None else 0.40
        f_rmse = float(res.twin_force_rmse_eV_A) if res.twin_force_rmse_eV_A is not None else 1.50
        w1 = float(res.heldout_w1_sic_A) if res.heldout_w1_sic_A is not None else 0.04
        de_err = abs(float(res.de_sic_eV) - 3.20)
        z_err = abs(float(res.buckling_z_A) - 0.662) if res.buckling_z_A is not None else 0.20

        w_r0[tid] = 1.0 / (0.04 + (r0_err / 0.025) ** 2 + 0.25 * (w1 / 0.04) ** 2)
        w_k[tid] = 1.0 / (0.06 + (k_rel / 0.20) ** 2)
        if tid != "track_D":
            w_de[tid] = 1.0 / (0.08 + (de_err / 0.35) ** 2 + 0.25 * (f_rmse / 0.80) ** 2)
        w_z[tid] = 1.0 / (0.05 + (z_err / 0.12) ** 2)
        w_curve[tid] = 1.0 / (0.10 + (f_rmse / 0.80) ** 2 + 0.4 * (r0_err / 0.03) ** 2 + 0.4 * (k_rel / 0.25) ** 2)

    if not w_de:
        w_de = {tid: 1.0 for tid in by_id}
    return {
        "r0": _norm(w_r0),
        "k": _norm(w_k),
        "de": _norm(w_de),
        "z": _norm(w_z),
        "curve": _norm(w_curve),
    }


def _weighted_quantile_and_moments(
    values: np.ndarray,
    weights: np.ndarray,
    uncertainties: np.ndarray | None = None,
    shared_corr: float = 0.0,
) -> dict[str, float]:
    """Compute weighted mean, epistemic std, combined std, median, and 16th-84th percentiles."""
    w = np.asarray(weights, dtype=np.float64)
    w = w / np.sum(w)
    v = np.asarray(values, dtype=np.float64)

    w_mean = float(np.sum(w * v))
    epistemic_var = float(np.sum(w * (v - w_mean) ** 2))
    epistemic_std = float(np.sqrt(max(epistemic_var, 0.0)))

    # Equal-weight unweighted mean for sensitivity audit
    eq_mean = float(np.mean(v))

    # Weighted quantiles (p16, p50, p84)
    order = np.argsort(v)
    v_s = v[order]
    w_s = w[order]
    cdf = np.cumsum(w_s) - 0.5 * w_s
    p16 = float(np.interp(0.16, cdf, v_s))
    p50 = float(np.interp(0.50, cdf, v_s))
    p84 = float(np.interp(0.84, cdf, v_s))

    if uncertainties is not None:
        u = np.asarray(uncertainties, dtype=np.float64)
        valid_u = np.where(np.isfinite(u) & (u > 0.0), u, epistemic_std)
        # Account for positive cross-track correlation when sharing the same finite STEM frames
        uncorr_var = float(np.sum((w ** 2) * (valid_u ** 2)))
        corr_var = float(shared_corr * ((np.sum(w * valid_u)) ** 2 - np.sum((w ** 2) * (valid_u ** 2))))
        aleatoric_var = max(uncorr_var + corr_var, 0.0)
        total_std = float(np.sqrt(epistemic_var + aleatoric_var))
    else:
        total_std = epistemic_std

    return {
        "mean": w_mean,
        "equal_weight_mean": eq_mean,
        "median": p50,
        "epistemic_std": epistemic_std,
        "total_std": total_std,
        "p16": p16,
        "p84": p84,
    }


def _weighted_curve_band(
    curves: np.ndarray,
    weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pointwise weighted mean, weighted median, p16, p84 across shape (M, G)."""
    w = np.asarray(weights, dtype=np.float64)
    w = w / np.sum(w)
    w_mean = np.sum(w[:, None] * curves, axis=0)

    n_grid = curves.shape[1]
    p16 = np.empty(n_grid, dtype=np.float64)
    p50 = np.empty(n_grid, dtype=np.float64)
    p84 = np.empty(n_grid, dtype=np.float64)
    for j in range(n_grid):
        col = curves[:, j]
        order = np.argsort(col)
        c_s = col[order]
        w_s = w[order]
        cdf = np.cumsum(w_s) - 0.5 * w_s
        p16[j] = np.interp(0.16, cdf, c_s)
        p50[j] = np.interp(0.50, cdf, c_s)
        p84[j] = np.interp(0.84, cdf, c_s)
    return w_mean, p50, p16, p84


def _compute_cumulative_pipeline_time(
    candidates_3d: list[TrackResult],
    all_results: list[TrackResult],
    prerequisite_results: list[TrackResult] | None,
) -> tuple[float, dict[str, float]]:
    """Sum unique constituent track self-runtimes (preventing false 0.01 s consensus timings)."""
    if prerequisite_results is not None:
        deps = prerequisite_results
    else:
        by_id = {r.track_id: r for r in all_results}
        seen_ids: list[str] = []
        deps = []
        # Any kBT-dependent 3D track implicitly depends on Track A if present
        needs_a = any(not r.temperature_free for r in candidates_3d)
        if needs_a and "track_A" in by_id:
            deps.append(by_id["track_A"])
            seen_ids.append("track_A")
        for r in candidates_3d:
            if r.track_id not in seen_ids:
                deps.append(r)
                seen_ids.append(r.track_id)

    breakdown: dict[str, float] = {}
    total = 0.0
    for r in deps:
        t_self = float(r.self_runtime_s if r.self_runtime_s is not None else r.runtime_s)
        breakdown[f"{r.track_id}_{r.variant}"] = t_self
        total += t_self
    return total, breakdown


def build_consensus_force_field(
    v2_results: list[TrackResult],
    dataset_name: str,
    twin_weights: dict[str, float] | None = None,
    prerequisite_results: list[TrackResult] | None = None,
) -> tuple[TrackResult, dict[str, Any]]:
    """Combine 3D-deprojected v2 tracks into a consensus TrackResult with 1-sigma bands.

    Reports true cumulative pipeline runtime_s (prerequisite tracks + aggregation) as well
    as marginal agg_runtime_s in extras/self_runtime_s.
    """
    t0 = time.perf_counter()
    by_id = {r.track_id: r for r in v2_results}

    # Select 3D-deprojected candidates
    candidates_3d = [
        by_id[tid]
        for tid in ("track_B", "track_C", "track_D", "track_G")
        if tid in by_id and by_id[tid].is_3d_deprojected
    ]
    if not candidates_3d:
        candidates_3d = [r for r in v2_results if r.is_3d_deprojected]
    if not candidates_3d:
        raise ValueError("No 3D-deprojected v2 tracks found to build consensus force field.")

    weights_map = twin_weights if twin_weights is not None else DEFAULT_3D_WEIGHTS
    raw_w = np.array([float(weights_map.get(r.track_id, 1.0)) for r in candidates_3d], dtype=np.float64)
    if np.sum(raw_w) <= 0.0:
        raw_w = np.ones(len(candidates_3d), dtype=np.float64)
    w_norm = raw_w / np.sum(raw_w)
    norm_weights_dict = {r.track_id: float(w) for r, w in zip(candidates_3d, w_norm, strict=True)}

    r_grid = candidates_3d[0].r_grid_A.copy() if len(candidates_3d[0].r_grid_A) else DEFAULT_R_GRID.copy()

    # Align energies so minimum is -De (or 0 at dissociation) before averaging
    u_sic_mat = np.array([np.interp(r_grid, r.r_grid_A, r.u_sic_eV) for r in candidates_3d], dtype=np.float64)
    f_sic_mat = np.array([np.interp(r_grid, r.r_grid_A, r.f_sic_eV_A) for r in candidates_3d], dtype=np.float64)
    u_cc_mat = np.array([np.interp(r_grid, r.r_grid_A, r.u_cc_eV) for r in candidates_3d], dtype=np.float64)
    f_cc_mat = np.array([np.interp(r_grid, r.r_grid_A, r.f_cc_eV_A) for r in candidates_3d], dtype=np.float64)

    u_sic_mean, u_sic_med, u_sic_p16, u_sic_p84 = _weighted_curve_band(u_sic_mat, w_norm)
    f_sic_mean, f_sic_med, f_sic_p16, f_sic_p84 = _weighted_curve_band(f_sic_mat, w_norm)
    u_cc_mean, _, _, _ = _weighted_curve_band(u_cc_mat, w_norm)
    f_cc_mean, _, _, _ = _weighted_curve_band(f_cc_mat, w_norm)

    # Scalar consensus moments
    r0_stats = _weighted_quantile_and_moments(
        np.array([r.r0_sic_A for r in candidates_3d]),
        w_norm,
        np.array([r.r0_sic_err_A if r.r0_sic_err_A is not None else np.nan for r in candidates_3d]),
    )
    k_stats = _weighted_quantile_and_moments(
        np.array([r.k_sic_eV_A2 for r in candidates_3d]),
        w_norm,
        np.array([r.k_sic_err_eV_A2 if r.k_sic_err_eV_A2 is not None else np.nan for r in candidates_3d]),
    )

    # Exclude Track D's fixed placeholder De=3.8 for De/Fmax consensus when B/C/G exist
    de_mask = np.array([r.track_id != "track_D" for r in candidates_3d], dtype=bool)
    if not np.any(de_mask):
        de_mask = np.ones(len(candidates_3d), dtype=bool)
    de_w = w_norm[de_mask]
    de_w = de_w / np.sum(de_w)
    de_stats = _weighted_quantile_and_moments(
        np.array([r.de_sic_eV for r, m in zip(candidates_3d, de_mask, strict=True) if m]),
        de_w,
        np.array(
            [
                r.de_sic_err_eV if r.de_sic_err_eV is not None else np.nan
                for r, m in zip(candidates_3d, de_mask, strict=True)
                if m
            ]
        ),
    )
    fmax_stats = _weighted_quantile_and_moments(
        np.array([r.fmax_sic_eV_A for r, m in zip(candidates_3d, de_mask, strict=True) if m]),
        de_w,
    )

    z_vals = [float(r.buckling_z_A) for r in candidates_3d if r.buckling_z_A is not None and r.buckling_z_A > 0.05]
    z_weights = [
        float(w) for r, w in zip(candidates_3d, w_norm, strict=True) if r.buckling_z_A is not None and r.buckling_z_A > 0.05
    ]
    z_stats = (
        _weighted_quantile_and_moments(np.array(z_vals), np.array(z_weights))
        if z_vals
        else {"mean": 0.55, "equal_weight_mean": 0.55, "median": 0.55, "epistemic_std": 0.0, "total_std": 0.0, "p16": 0.55, "p84": 0.55}
    )

    # Fit smooth Morse representation to the consensus curve near equilibrium to cross-check physical consistency
    well_mask = (r_grid >= r0_stats["mean"] - 0.30) & (r_grid <= r0_stats["mean"] + 0.65)
    w_fit = np.where(well_mask, 1.0, 0.15)
    r0_fit, de_fit, alpha_fit, k_fit = fit_morse_to_u(r_grid, u_sic_mean, weights=w_fit)

    # Temperature & CC averages
    kbt_vals = [float(r.kbt_eff_eV) for r in v2_results if r.kbt_eff_eV is not None and np.isfinite(r.kbt_eff_eV)]
    kbt_med = float(np.median(kbt_vals)) if kbt_vals else 0.19
    r0_cc_mean = float(np.sum(w_norm * np.array([r.r0_cc_A for r in candidates_3d])))
    k_cc_mean = float(np.sum(w_norm * np.array([r.k_cc_eV_A2 for r in candidates_3d])))
    de_cc_mean = float(np.sum(w_norm * np.array([r.de_cc_eV for r in candidates_3d])))

    # Separate 2D-projected consensus (Tracks A, E, F) for explicit 2D vs 3D reporting
    candidates_2d = [r for r in v2_results if not r.is_3d_deprojected]
    summary_2d: dict[str, Any] = {}
    if candidates_2d:
        w2d = np.ones(len(candidates_2d), dtype=np.float64) / len(candidates_2d)
        r0_2d = _weighted_quantile_and_moments(np.array([r.r0_sic_A for r in candidates_2d]), w2d)
        k_2d = _weighted_quantile_and_moments(np.array([r.k_sic_eV_A2 for r in candidates_2d]), w2d)
        de_2d = _weighted_quantile_and_moments(np.array([r.de_sic_eV for r in candidates_2d]), w2d)
        summary_2d = {
            "tracks": [r.track_id for r in candidates_2d],
            "r0_sic_2d_A": r0_2d,
            "k_sic_2d_eV_A2": k_2d,
            "de_sic_2d_eV": de_2d,
        }

    agg_runtime_s = float(time.perf_counter() - t0)
    prereq_s, dep_breakdown = _compute_cumulative_pipeline_time(
        candidates_3d, v2_results, prerequisite_results
    )
    runtime_s = float(prereq_s + agg_runtime_s)
    consensus_summary: dict[str, Any] = {
        "dataset": dataset_name,
        "weights_3d": norm_weights_dict,
        "agg_runtime_s": agg_runtime_s,
        "pipeline_runtime_s": runtime_s,
        "dependency_breakdown_s": dep_breakdown,
        "is_3d_deprojected": True,
        "r0_sic_3d_A": r0_stats,
        "k_sic_3d_eV_A2": k_stats,
        "k_sic_3d_N_m": {k: v * EV_PER_A2_TO_NM for k, v in k_stats.items()},
        "de_sic_3d_eV": de_stats,
        "fmax_sic_3d_eV_A": fmax_stats,
        "fmax_sic_3d_nN": {k: v * EV_PER_A_TO_NN for k, v in fmax_stats.items()},
        "buckling_z_A": z_stats,
        "morse_fit_check": {"r0_A": r0_fit, "de_eV": de_fit, "alpha_invA": alpha_fit, "k_eV_A2": k_fit},
        "projected_2d": summary_2d,
    }

    res = TrackResult(
        track_id="consensus_3d",
        name="Weighted 3D Consensus (B+C+D+G)",
        dataset=dataset_name,
        is_3d_deprojected=True,
        temperature_free=False,
        r_grid_A=r_grid,
        u_sic_eV=u_sic_mean,
        f_sic_eV_A=f_sic_mean,
        u_cc_eV=u_cc_mean,
        f_cc_eV_A=f_cc_mean,
        r0_sic_A=r0_stats["mean"],
        k_sic_eV_A2=k_stats["mean"],
        de_sic_eV=de_stats["mean"],
        fmax_sic_eV_A=fmax_stats["mean"],
        r0_cc_A=r0_cc_mean,
        k_cc_eV_A2=k_cc_mean,
        de_cc_eV=de_cc_mean,
        kbt_eff_eV=kbt_med,
        buckling_z_A=z_stats["mean"],
        r0_sic_err_A=r0_stats["total_std"],
        k_sic_err_eV_A2=k_stats["total_std"],
        de_sic_err_eV=de_stats["total_std"],
        runtime_s=runtime_s,
        self_runtime_s=agg_runtime_s,
        variant="consensus",
        extras={
            "agg_runtime_s": agg_runtime_s,
            "pipeline_runtime_s": runtime_s,
            "dependency_breakdown_s": dep_breakdown,
            "weights_3d": norm_weights_dict,
            "u_sic_median_eV": u_sic_med.tolist(),
            "u_sic_p16_eV": u_sic_p16.tolist(),
            "u_sic_p84_eV": u_sic_p84.tolist(),
            "f_sic_median_eV_A": f_sic_med.tolist(),
            "f_sic_p16_eV_A": f_sic_p16.tolist(),
            "f_sic_p84_eV_A": f_sic_p84.tolist(),
            "consensus_summary": consensus_summary,
        },
    )
    return res, consensus_summary


def build_consensus_force_field_v3(
    v3_results: list[TrackResult],
    dataset_name: str,
    twin_param_weights: dict[str, dict[str, float]] | None = None,
    prerequisite_results: list[TrackResult] | None = None,
) -> tuple[TrackResult, dict[str, Any]]:
    """Build v3 3D consensus using parameter-specific Twin weights, correlated UQ, and full pipeline timing."""
    t0 = time.perf_counter()
    by_id = {r.track_id: r for r in v3_results}
    candidates_3d = [
        by_id[tid]
        for tid in ("track_B", "track_C", "track_D", "track_G")
        if tid in by_id and by_id[tid].is_3d_deprojected
    ]
    if not candidates_3d:
        candidates_3d = [r for r in v3_results if r.is_3d_deprojected]
    if not candidates_3d:
        raise ValueError("No 3D-deprojected v3 tracks found.")

    if twin_param_weights is None:
        twin_param_weights = compute_parameter_specific_twin_weights([])

    def _w_vec(param_key: str, subset: list[TrackResult]) -> tuple[np.ndarray, dict[str, float]]:
        wmap = twin_param_weights.get(param_key, DEFAULT_3D_WEIGHTS)
        raw = np.array([float(wmap.get(r.track_id, 1.0)) for r in subset], dtype=np.float64)
        if np.sum(raw) <= 0.0:
            raw = np.ones(len(subset), dtype=np.float64)
        wn = raw / np.sum(raw)
        return wn, {r.track_id: float(w) for r, w in zip(subset, wn, strict=True)}

    w_curve, w_curve_dict = _w_vec("curve", candidates_3d)
    w_r0, w_r0_dict = _w_vec("r0", candidates_3d)
    w_k, w_k_dict = _w_vec("k", candidates_3d)
    _, w_z_dict = _w_vec("z", candidates_3d)

    r_grid = candidates_3d[0].r_grid_A.copy() if len(candidates_3d[0].r_grid_A) else DEFAULT_R_GRID.copy()
    u_sic_mat = np.array([np.interp(r_grid, r.r_grid_A, r.u_sic_eV) for r in candidates_3d], dtype=np.float64)
    f_sic_mat = np.array([np.interp(r_grid, r.r_grid_A, r.f_sic_eV_A) for r in candidates_3d], dtype=np.float64)
    u_cc_mat = np.array([np.interp(r_grid, r.r_grid_A, r.u_cc_eV) for r in candidates_3d], dtype=np.float64)
    f_cc_mat = np.array([np.interp(r_grid, r.r_grid_A, r.f_cc_eV_A) for r in candidates_3d], dtype=np.float64)

    u_sic_mean, u_sic_med, u_sic_p16, u_sic_p84 = _weighted_curve_band(u_sic_mat, w_curve)
    f_sic_mean, f_sic_med, f_sic_p16, f_sic_p84 = _weighted_curve_band(f_sic_mat, w_curve)
    u_cc_mean, _, _, _ = _weighted_curve_band(u_cc_mat, w_curve)
    f_cc_mean, _, _, _ = _weighted_curve_band(f_cc_mat, w_curve)

    # Parameter-specific moments with conservative rho=0.35 shared-dataset error correlation
    r0_stats = _weighted_quantile_and_moments(
        np.array([r.r0_sic_A for r in candidates_3d]),
        w_r0,
        np.array([r.r0_sic_err_A if r.r0_sic_err_A is not None else np.nan for r in candidates_3d]),
        shared_corr=0.35,
    )
    k_stats = _weighted_quantile_and_moments(
        np.array([r.k_sic_eV_A2 for r in candidates_3d]),
        w_k,
        np.array([r.k_sic_err_eV_A2 if r.k_sic_err_eV_A2 is not None else np.nan for r in candidates_3d]),
        shared_corr=0.35,
    )

    de_subs = [r for r in candidates_3d if r.track_id != "track_D"] or candidates_3d
    w_de, w_de_dict = _w_vec("de", de_subs)
    de_stats = _weighted_quantile_and_moments(
        np.array([r.de_sic_eV for r in de_subs]),
        w_de,
        np.array([r.de_sic_err_eV if r.de_sic_err_eV is not None else np.nan for r in de_subs]),
        shared_corr=0.35,
    )
    fmax_stats = _weighted_quantile_and_moments(
        np.array([r.fmax_sic_eV_A for r in de_subs]),
        w_de,
    )

    z_subs = [r for r in candidates_3d if r.buckling_z_A is not None and r.buckling_z_A > 0.05]
    if z_subs:
        wz_vec, w_z_dict = _w_vec("z", z_subs)
        z_stats = _weighted_quantile_and_moments(np.array([float(r.buckling_z_A) for r in z_subs]), wz_vec)
    else:
        z_stats = {"mean": 0.58, "equal_weight_mean": 0.58, "median": 0.58, "epistemic_std": 0.0, "total_std": 0.0, "p16": 0.58, "p84": 0.58}

    well_mask = (r_grid >= r0_stats["mean"] - 0.30) & (r_grid <= r0_stats["mean"] + 0.65)
    r0_fit, de_fit, alpha_fit, k_fit = fit_morse_to_u(
        r_grid, u_sic_mean, weights=np.where(well_mask, 1.0, 0.15)
    )

    kbt_vals = [float(r.kbt_eff_eV) for r in v3_results if r.kbt_eff_eV is not None and np.isfinite(r.kbt_eff_eV)]
    kbt_med = float(np.median(kbt_vals)) if kbt_vals else 0.19
    r0_cc_mean = float(np.sum(w_curve * np.array([r.r0_cc_A for r in candidates_3d])))
    k_cc_mean = float(np.sum(w_curve * np.array([r.k_cc_eV_A2 for r in candidates_3d])))
    de_cc_mean = float(np.sum(w_curve * np.array([r.de_cc_eV for r in candidates_3d])))

    candidates_2d = [r for r in v3_results if not r.is_3d_deprojected]
    summary_2d: dict[str, Any] = {}
    if candidates_2d:
        w2d = np.ones(len(candidates_2d), dtype=np.float64) / len(candidates_2d)
        summary_2d = {
            "tracks": [r.track_id for r in candidates_2d],
            "r0_sic_2d_A": _weighted_quantile_and_moments(np.array([r.r0_sic_A for r in candidates_2d]), w2d),
            "k_sic_2d_eV_A2": _weighted_quantile_and_moments(np.array([r.k_sic_eV_A2 for r in candidates_2d]), w2d),
            "de_sic_2d_eV": _weighted_quantile_and_moments(np.array([r.de_sic_eV for r in candidates_2d]), w2d),
        }

    agg_runtime_s = float(time.perf_counter() - t0)
    prereq_s, dep_breakdown = _compute_cumulative_pipeline_time(
        candidates_3d, v3_results, prerequisite_results
    )
    runtime_s = float(prereq_s + agg_runtime_s)

    weights_by_param = {"curve": w_curve_dict, "r0": w_r0_dict, "k": w_k_dict, "de": w_de_dict, "z": w_z_dict}
    consensus_summary: dict[str, Any] = {
        "dataset": dataset_name,
        "variant": "consensus_v3",
        "weights_by_param": weights_by_param,
        "weights_3d": w_curve_dict,
        "agg_runtime_s": agg_runtime_s,
        "pipeline_runtime_s": runtime_s,
        "dependency_breakdown_s": dep_breakdown,
        "is_3d_deprojected": True,
        "r0_sic_3d_A": r0_stats,
        "k_sic_3d_eV_A2": k_stats,
        "k_sic_3d_N_m": {k: v * EV_PER_A2_TO_NM for k, v in k_stats.items()},
        "de_sic_3d_eV": de_stats,
        "fmax_sic_3d_eV_A": fmax_stats,
        "fmax_sic_3d_nN": {k: v * EV_PER_A_TO_NN for k, v in fmax_stats.items()},
        "buckling_z_A": z_stats,
        "morse_fit_check": {"r0_A": r0_fit, "de_eV": de_fit, "alpha_invA": alpha_fit, "k_eV_A2": k_fit},
        "projected_2d": summary_2d,
    }

    res = TrackResult(
        track_id="consensus_3d",
        name="Param-Weighted 3D Consensus (v3: B+C+D+G)",
        dataset=dataset_name,
        is_3d_deprojected=True,
        temperature_free=False,
        r_grid_A=r_grid,
        u_sic_eV=u_sic_mean,
        f_sic_eV_A=f_sic_mean,
        u_cc_eV=u_cc_mean,
        f_cc_eV_A=f_cc_mean,
        r0_sic_A=r0_stats["mean"],
        k_sic_eV_A2=k_stats["mean"],
        de_sic_eV=de_stats["mean"],
        fmax_sic_eV_A=fmax_stats["mean"],
        r0_cc_A=r0_cc_mean,
        k_cc_eV_A2=k_cc_mean,
        de_cc_eV=de_cc_mean,
        kbt_eff_eV=kbt_med,
        buckling_z_A=z_stats["mean"],
        r0_sic_err_A=r0_stats["total_std"],
        k_sic_err_eV_A2=k_stats["total_std"],
        de_sic_err_eV=de_stats["total_std"],
        runtime_s=runtime_s,
        self_runtime_s=agg_runtime_s,
        variant="consensus_v3",
        extras={
            "agg_runtime_s": agg_runtime_s,
            "pipeline_runtime_s": runtime_s,
            "dependency_breakdown_s": dep_breakdown,
            "weights_by_param": weights_by_param,
            "u_sic_median_eV": u_sic_med.tolist(),
            "u_sic_p16_eV": u_sic_p16.tolist(),
            "u_sic_p84_eV": u_sic_p84.tolist(),
            "f_sic_median_eV_A": f_sic_med.tolist(),
            "f_sic_p16_eV_A": f_sic_p16.tolist(),
            "f_sic_p84_eV_A": f_sic_p84.tolist(),
            "consensus_summary": consensus_summary,
        },
    )
    return res, consensus_summary
