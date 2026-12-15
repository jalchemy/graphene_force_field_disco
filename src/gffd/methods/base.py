"""Shared data structures, potential parameterizations, and Phase 2 validation scorers."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.stats import ks_2samp, wasserstein_distance

from gffd.compute import GRAPHENE_CC_A, init_jax
from gffd.digital_twin import DigitalTwinParams, compute_3d_energy
from gffd.io import load_refined_dataset
from gffd.motifs import classify_frame_motifs
from gffd.preprocessing import estimate_lattice_calibration_and_unwarp

DEFAULT_R_GRID: np.ndarray = np.linspace(1.0, 3.2, 221)


@dataclass
class TrackResult:
    """Standardized output container across all discovery tracks A-G."""

    track_id: str
    name: str
    dataset: str
    is_3d_deprojected: bool
    temperature_free: bool
    r_grid_A: np.ndarray
    u_sic_eV: np.ndarray
    f_sic_eV_A: np.ndarray
    u_cc_eV: np.ndarray
    f_cc_eV_A: np.ndarray
    r0_sic_A: float
    k_sic_eV_A2: float
    de_sic_eV: float
    fmax_sic_eV_A: float
    r0_cc_A: float
    k_cc_eV_A2: float
    de_cc_eV: float
    kbt_eff_eV: float | None = None
    buckling_z_A: float | None = None
    r0_sic_err_A: float | None = None
    k_sic_err_eV_A2: float | None = None
    de_sic_err_eV: float | None = None
    heldout_w1_sic_A: float | None = None
    heldout_w1_cc_A: float | None = None
    twin_r0_err_A: float | None = None
    twin_k_rel_err: float | None = None
    twin_force_rmse_eV_A: float | None = None
    runtime_s: float = 0.0
    self_runtime_s: float | None = None
    variant: str = "v1"
    extras: dict[str, Any] = field(default_factory=dict)

    def to_summary_dict(self) -> dict[str, Any]:
        d = asdict(self)
        for k in ("r_grid_A", "u_sic_eV", "f_sic_eV_A", "u_cc_eV", "f_cc_eV_A"):
            d.pop(k, None)
        return d

    def to_curve_dict(self) -> dict[str, np.ndarray]:
        prefix = f"{self.dataset}_{self.track_id}"
        return {
            f"{prefix}_r": self.r_grid_A,
            f"{prefix}_u_sic": self.u_sic_eV,
            f"{prefix}_f_sic": self.f_sic_eV_A,
            f"{prefix}_u_cc": self.u_cc_eV,
            f"{prefix}_f_cc": self.f_cc_eV_A,
        }


def morse_u(r: np.ndarray, r0: float, de: float, alpha: float) -> np.ndarray:
    """Shifted Morse energy U(r) with U(r0) = -De and U(inf) = 0."""
    e = np.exp(-alpha * (r - r0))
    return de * (1.0 - e) ** 2 - de


def morse_f(r: np.ndarray, r0: float, de: float, alpha: float) -> np.ndarray:
    """Morse force F(r) = -dU/dr (>0 repulsive for r < r0, <0 attractive for r > r0)."""
    e = np.exp(-alpha * (r - r0))
    return -2.0 * de * alpha * (1.0 - e) * e


def mie_u(r: np.ndarray, r0: float, de: float, m: float, n: float) -> np.ndarray:
    """Generalized Mie (m, n) potential with minimum -De at r = r0 (m > n)."""
    m_s = max(float(m), float(n) + 0.5)
    pref = de / (m_s - n)
    return pref * (n * (r0 / r) ** m_s - m_s * (r0 / r) ** n)


def mie_f(r: np.ndarray, r0: float, de: float, m: float, n: float) -> np.ndarray:
    """Force F(r) = -dU/dr for generalized Mie (m, n) potential."""
    m_s = max(float(m), float(n) + 0.5)
    pref = de * m_s * n / (m_s - n)
    return pref * ((r0 / r) ** m_s - (r0 / r) ** n) / r


def buckingham_u(r: np.ndarray, a: float, b: float, c: float, offset: float = 0.0) -> np.ndarray:
    """Buckingham exp-6 potential A * exp(-B * r) - C / r^6 + offset."""
    return a * np.exp(-b * r) - c / (r ** 6) + offset


def fit_morse_to_u(
    r: np.ndarray,
    u: np.ndarray,
    weights: np.ndarray | None = None,
    r0_bounds: tuple[float, float] = (1.25, 2.10),
    de_bounds: tuple[float, float] = (0.3, 12.0),
    alpha_bounds: tuple[float, float] = (0.5, 4.5),
) -> tuple[float, float, float, float]:
    """Fit shifted Morse U(r) + constant offset c0 to energy curve; return (r0, de, alpha, k)."""
    w = np.ones_like(r) if weights is None else np.sqrt(np.maximum(weights, 0.0))
    r0_init = float(np.clip(r[np.argmin(u)], r0_bounds[0] + 0.02, r0_bounds[1] - 0.02))
    c0_init = float(np.min(u))

    def res(p):
        r0, de, alpha, c0 = p
        pred = morse_u(r, r0, de, alpha) + c0
        return w * (pred - u)

    out = least_squares(
        res,
        x0=[r0_init, 3.0, 1.5, c0_init + 3.0],
        bounds=(
            [r0_bounds[0], de_bounds[0], alpha_bounds[0], -30.0],
            [r0_bounds[1], de_bounds[1], alpha_bounds[1], 30.0],
        ),
        loss="soft_l1",
        f_scale=0.15,
    )
    r0, de, alpha, _ = [float(v) for v in out.x]
    k = 2.0 * de * (alpha ** 2)
    return r0, de, alpha, k


def fit_morse_to_f(
    r: np.ndarray,
    f: np.ndarray,
    weights: np.ndarray | None = None,
    r0_bounds: tuple[float, float] = (1.25, 2.10),
    de_bounds: tuple[float, float] = (0.4, 12.0),
    alpha_bounds: tuple[float, float] = (0.5, 4.5),
) -> tuple[float, float, float, float]:
    """Fit Morse force curve F(r) = -dU/dr directly; return (r0, de, alpha, k)."""
    w = np.ones_like(r) if weights is None else np.sqrt(np.maximum(weights, 0.0))
    # Initial r0 from zero-crossing or nearest zero
    idx0 = int(np.argmin(np.abs(f)))
    r0_init = float(np.clip(r[idx0], r0_bounds[0] + 0.02, r0_bounds[1] - 0.02))

    def res(p):
        r0, de, alpha = p
        return w * (morse_f(r, r0, de, alpha) - f)

    out = least_squares(
        res,
        x0=[r0_init, 3.2, 1.55],
        bounds=(
            [r0_bounds[0], de_bounds[0], alpha_bounds[0]],
            [r0_bounds[1], de_bounds[1], alpha_bounds[1]],
        ),
        loss="soft_l1",
        f_scale=0.5,
    )
    r0, de, alpha = [float(v) for v in out.x]
    k = 2.0 * de * (alpha ** 2)
    return r0, de, alpha, k


def load_stem_split(
    path: Path | str = "results/phase1/refined_dataset.npz",
) -> tuple[dict[int, dict[str, np.ndarray]], dict[int, dict[str, np.ndarray]], dict[str, Any]]:
    """Load calibrated Phase 1 real STEM dataset split into train (0..34) and val (35..49)."""
    frames, meta = load_refined_dataset(path)
    train_ids = set(meta.get("train_frames", list(range(35))))
    val_ids = set(meta.get("val_frames", list(range(35, 50))))
    train_frames = {f: frames[f] for f in sorted(frames) if f in train_ids}
    val_frames = {f: frames[f] for f in sorted(frames) if f in val_ids}
    return train_frames, val_frames, meta


def load_digital_twin_blind(
    npz_path: Path | str = "results/phase1/digital_twin_benchmark.npz",
    truth_json_path: Path | str = "results/phase1/digital_twin_truth.json",
) -> tuple[
    dict[int, dict[str, np.ndarray]],
    dict[int, dict[str, np.ndarray]],
    dict[str, Any],
    dict[str, np.ndarray],
]:
    """Load Digital Twin obs2d frames and run blind calibration/unwarping + motif tagging."""
    data = np.load(npz_path, allow_pickle=False)
    with open(truth_json_path) as f:
        truth = json.load(f)

    obs_raw = {}
    for k in data.files:
        if k.startswith("obs2d_f"):
            fidx = int(k.split("_f")[1])
            obs_raw[fidx] = np.asarray(data[k], dtype=np.float64)

    # Blindly calibrate & unwarp synthetic 2D coordinates (already ~Angstrom scale with distortion)
    cal = estimate_lattice_calibration_and_unwarp(obs_raw, d_min_px=1.10, d_max_px=1.75)
    m_unw = np.array(cal["unwarp_matrix_A_per_px"], dtype=np.float64)

    all_frames: dict[int, dict[str, np.ndarray]] = {}
    for fidx, arr in sorted(obs_raw.items()):
        pos_A = arr[:, :2] @ m_unw.T
        sp = arr[:, 2].astype(np.int32)
        si_ok = np.ones(len(sp), dtype=bool)
        mot = classify_frame_motifs(pos_A, sp, si_quality_ok=si_ok)
        all_frames[fidx] = {
            "pos_A": pos_A,
            "species": sp,
            "si_quality_ok": si_ok,
            "motif_id": mot["motif_ids"],
        }

    train_frames = {f: all_frames[f] for f in range(35) if f in all_frames}
    val_frames = {f: all_frames[f] for f in range(35, 50) if f in all_frames}
    truth_curves = {
        "r_grid_A": np.asarray(data["r_grid_A"]),
        "u_sic_true_eV": np.asarray(data["u_sic_true_eV"]),
        "f_sic_true_eV_A": np.asarray(data["f_sic_true_eV_A"]),
        "u_cc_true_eV": np.asarray(data["u_cc_true_eV"]),
        "f_cc_true_eV_A": np.asarray(data["f_cc_true_eV_A"]),
    }
    return train_frames, val_frames, truth, truth_curves


def extract_first_shell_distances(
    frames: dict[int, dict[str, np.ndarray]],
    sic_range: tuple[float, float] = (1.10, 2.15),
    cc_range: tuple[float, float] = (1.10, 1.75),
    si_motifs_filter: tuple[int, ...] | None = None,
) -> dict[str, np.ndarray]:
    """Extract 1st-shell Si-C and bulk C-C distances across a frame dictionary."""
    sic_d: list[np.ndarray] = []
    cc_d: list[np.ndarray] = []

    for fidx in sorted(frames.keys()):
        rec = frames[fidx]
        pos = rec["pos_A"]
        sp = rec["species"]
        mids = rec["motif_id"]
        si_ok = rec["si_quality_ok"]

        c_pos = pos[sp == 0]
        c_bulk_mask = mids == 0
        if np.sum(c_bulk_mask) >= 4:
            cb_pos = pos[c_bulk_mask]
            pairs = cKDTree(cb_pos).query_pairs(r=cc_range[1], output_type="ndarray")
            if len(pairs):
                dd = np.linalg.norm(cb_pos[pairs[:, 1]] - cb_pos[pairs[:, 0]], axis=1)
                dd = dd[dd >= cc_range[0]]
                if len(dd):
                    cc_d.append(dd)

        si_mask = (sp == 1) & si_ok
        if si_motifs_filter is not None:
            si_mask &= np.isin(mids, si_motifs_filter)
        si_pos = pos[si_mask]
        if len(si_pos) and len(c_pos):
            tc = cKDTree(c_pos)
            for s in si_pos:
                nbrs = tc.query_ball_point(s, r=sic_range[1])
                if nbrs:
                    dd = np.linalg.norm(c_pos[nbrs] - s[None, :], axis=1)
                    dd = dd[dd >= sic_range[0]]
                    if len(dd):
                        sic_d.append(dd)

    return {
        "sic": np.concatenate(sic_d) if sic_d else np.empty(0, dtype=np.float64),
        "cc": np.concatenate(cc_d) if cc_d else np.empty(0, dtype=np.float64),
    }


def score_against_heldout(
    result: TrackResult,
    val_frames: dict[int, dict[str, np.ndarray]],
    kbt_eval_eV: float,
    sigma_loc_A: float = 0.038,
) -> tuple[float, float]:
    """Evaluate 1st-shell Wasserstein-1, KS, and NLL between Boltzmann p(r) and held-out data.

    For 3D-deprojected models with buckling height z_Si > 0, projects U_3D(sqrt(r_2D^2 + z^2))
    into the 2D STEM plane so held-out comparisons are apples-to-apples.
    """
    val_d = extract_first_shell_distances(val_frames)
    r = result.r_grid_A
    dr = float(r[1] - r[0])
    sig_bond_px = np.sqrt(2.0) * sigma_loc_A / dr

    def _eval_dist_metrics(u_curve: np.ndarray, obs: np.ndarray, r_lo: float, r_hi: float) -> tuple[float, float, float]:
        if len(obs) == 0:
            return float("nan"), float("nan"), float("nan")
        mask = (r >= r_lo) & (r <= r_hi)
        rm = r[mask]
        um = u_curve[mask] - np.min(u_curve[mask])
        p_phys = rm * np.exp(-np.clip(um / max(kbt_eval_eV, 1e-3), 0.0, 50.0))
        p_obs = gaussian_filter1d(p_phys, sigma=sig_bond_px, mode="constant")
        if np.sum(p_obs) <= 1e-12:
            return float("nan"), float("nan"), float("nan")
        p_obs /= np.sum(p_obs)
        obs_clip = obs[(obs >= r_lo) & (obs <= r_hi)]
        if len(obs_clip) == 0:
            return float("nan"), float("nan"), float("nan")
        cdf = np.cumsum(p_obs)
        u_q = (np.arange(1000) + 0.5) / 1000.0
        model_samples = np.interp(u_q, cdf, rm)
        w1 = float(wasserstein_distance(obs_clip, model_samples))
        ks_stat = float(ks_2samp(obs_clip, model_samples).statistic)
        # Continuous density per Angstrom: p_obs / dr
        pdf_obs = np.maximum(p_obs / dr, 1e-12)
        p_at_samples = np.interp(obs_clip, rm, pdf_obs)
        nll = float(-np.mean(np.log(p_at_samples)))
        return w1, ks_stat, nll

    w1_unproj, ks_unproj, nll_unproj = _eval_dist_metrics(result.u_sic_eV, val_d["sic"], 1.15, 2.10)
    result.extras["heldout_w1_unprojected_A"] = w1_unproj

    if result.is_3d_deprojected and result.buckling_z_A is not None and result.buckling_z_A > 0.05:
        z_b = float(result.buckling_z_A)
        u_proj = np.interp(np.sqrt(r ** 2 + z_b ** 2), r, result.u_sic_eV)
        w1_sic, ks_sic, nll_sic = _eval_dist_metrics(u_proj, val_d["sic"], 1.15, 2.10)
    else:
        w1_sic, ks_sic, nll_sic = w1_unproj, ks_unproj, nll_unproj

    w1_cc, ks_cc, _ = _eval_dist_metrics(result.u_cc_eV, val_d["cc"], 1.12, 1.72)
    result.extras["heldout_ks_sic"] = ks_sic
    result.extras["heldout_nll_sic"] = nll_sic
    result.extras["heldout_ks_cc"] = ks_cc
    return w1_sic, w1_cc


def score_against_twin(
    result: TrackResult,
    truth_dict: dict[str, Any],
    truth_curves: dict[str, np.ndarray],
) -> tuple[float, float, float]:
    """Compare recovered Si-C parameters and forces against Digital Twin ground truth."""
    params = truth_dict["params"]
    r0_3d_true = float(params["sic_r0"])
    r0_2d_true = float(truth_dict["si_c3_2d_proj_bond_mean_A"])
    k_true = float(params["sic_k_eV_A2"])

    r0_target = r0_3d_true if result.is_3d_deprojected else r0_2d_true
    r0_err = float(abs(result.r0_sic_A - r0_target))
    k_rel_err = float(abs(result.k_sic_eV_A2 - k_true) / max(k_true, 1e-8))

    # Force RMSE around equilibrium well
    r_eval = result.r_grid_A
    f_true_interp = np.interp(r_eval, truth_curves["r_grid_A"], truth_curves["f_sic_true_eV_A"])
    if result.is_3d_deprojected:
        win = (r_eval >= 1.45) & (r_eval <= 2.25)
        f_ref = f_true_interp[win]
        f_pred = result.f_sic_eV_A[win]
    else:
        # Compare shape shifted to 2D-projected equilibrium
        shift = r0_3d_true - r0_2d_true
        win = (r_eval >= 1.35) & (r_eval <= 2.05)
        f_ref = np.interp(r_eval[win] + shift, truth_curves["r_grid_A"], truth_curves["f_sic_true_eV_A"])
        f_pred = result.f_sic_eV_A[win]

    force_rmse = float(np.sqrt(np.mean((f_pred - f_ref) ** 2)))
    result.extras["twin_r0_err_vs_3d_A"] = float(abs(result.r0_sic_A - r0_3d_true))
    result.extras["twin_r0_err_vs_2d_proj_A"] = float(abs(result.r0_sic_A - r0_2d_true))
    return r0_err, k_rel_err, force_rmse


_NET_STIFFNESS_CACHE: float | None = None


def compute_graphene_network_stiffness_factor() -> float:
    """Compute exact harmonic ratio c_net = k_CC,eff / k_CC,bare in a 2D honeycomb lattice.

    Uses the inverse Hessian of a pinned 5x5 pristine graphene patch in JAX x64 so that
    temperature calibration k_B T_eff = k_CC,eff / k_tilde_CC accounts for surrounding C-C
    ring connectivity and angular bending stiffness.
    """
    global _NET_STIFFNESS_CACHE
    if _NET_STIFFNESS_CACHE is not None:
        return _NET_STIFFNESS_CACHE

    init_jax()
    a = GRAPHENE_CC_A
    a1 = np.array([np.sqrt(3.0) * a, 0.0, 0.0])
    a2 = np.array([0.5 * np.sqrt(3.0) * a, 1.5 * a, 0.0])
    pts = []
    for ix in range(5):
        for iy in range(5):
            o = ix * a1 + iy * a2
            pts.append(o)
            pts.append(o + np.array([0.0, a, 0.0]))
    pos = np.array(pts, dtype=np.float64)
    pos -= pos.mean(axis=0)
    sp = np.zeros(len(pos), dtype=np.int32)
    params = DigitalTwinParams()

    # Pin outer boundary atoms in 3D + apply weak z-pin on interior so we isolate 2D bond stiffness
    r_from_center = np.linalg.norm(pos[:, :2], axis=1)
    is_pin = r_from_center > 4.2
    pos_j = jnp.asarray(pos, dtype=jnp.float64)
    sp_j = jnp.asarray(sp, dtype=jnp.int32)
    pin_w = jnp.asarray(is_pin[:, None], dtype=jnp.float64)

    def energy_2d_pinned(xy_flat: jax.Array) -> jax.Array:
        xy = xy_flat.reshape(-1, 2)
        pos3 = jnp.concatenate([xy, jnp.zeros((xy.shape[0], 1), dtype=jnp.float64)], axis=1)
        e_phys = compute_3d_energy(pos3, sp_j, params)
        e_pin = 0.5 * 50.0 * jnp.sum(pin_w[:, 0] * jnp.sum((xy - pos_j[:, :2]) ** 2, axis=1))
        return e_phys + e_pin

    xy0 = pos_j[:, :2].ravel()
    hess = np.asarray(jax.hessian(energy_2d_pinned)(xy0))
    cov = np.linalg.pinv(hess, rcond=1e-10)

    # Pick central interior C-C bond closest to origin
    c_center = int(np.argmin(r_from_center))
    dists = np.linalg.norm(pos[:, :2] - pos[c_center, :2], axis=1)
    nbr = int(np.where((dists > 0.5) & (dists < 1.6))[0][0])
    u = pos[nbr, :2] - pos[c_center, :2]
    u /= np.linalg.norm(u)

    b_vec = np.zeros(len(xy0), dtype=np.float64)
    b_vec[2 * nbr : 2 * nbr + 2] = u
    b_vec[2 * c_center : 2 * c_center + 2] = -u

    var_per_kbt = float(b_vec @ cov @ b_vec)
    k_cc_eff = 1.0 / max(var_per_kbt, 1e-8)
    k_cc_bare = 2.0 * params.cc_de * (params.cc_alpha ** 2)
    _NET_STIFFNESS_CACHE = float(k_cc_eff / k_cc_bare)
    return _NET_STIFFNESS_CACHE


_SIC3_NET_STIFFNESS_CACHE: float | None = None


def compute_sic3_network_stiffness_factor() -> float:
    """Compute harmonic ratio c_net,SiC = k_SiC,eff / k_SiC,bare for a buckled 3D Si-C3 site."""
    global _SIC3_NET_STIFFNESS_CACHE
    if _SIC3_NET_STIFFNESS_CACHE is not None:
        return _SIC3_NET_STIFFNESS_CACHE

    init_jax()
    a = GRAPHENE_CC_A
    a1 = np.array([np.sqrt(3.0) * a, 0.0, 0.0])
    a2 = np.array([0.5 * np.sqrt(3.0) * a, 1.5 * a, 0.0])
    pts = [ix * a1 + iy * a2 + np.array([0.0, b, 0.0]) for ix in range(5) for iy in range(5) for b in (0.0, a)]
    pos = np.array(pts, dtype=np.float64)
    pos -= pos.mean(axis=0)
    r_from_center = np.linalg.norm(pos[:, :2], axis=1)
    c_center = int(np.argmin(r_from_center))

    sp = np.zeros(len(pos), dtype=np.int32)
    sp[c_center] = 1
    pos[c_center, 2] = 0.55

    is_pin = r_from_center > 4.2
    pos_j = jnp.asarray(pos, dtype=jnp.float64)
    sp_j = jnp.asarray(sp, dtype=jnp.int32)
    pin_w = jnp.asarray(is_pin[:, None], dtype=jnp.float64)
    params = DigitalTwinParams()

    def energy_3d_pinned(xyz_flat: jax.Array) -> jax.Array:
        xyz = xyz_flat.reshape(-1, 3)
        e_phys = compute_3d_energy(xyz, sp_j, params)
        e_pin = 0.5 * 50.0 * jnp.sum(pin_w[:, 0] * jnp.sum((xyz - pos_j) ** 2, axis=1))
        return e_phys + e_pin

    grad_fn = jax.jit(jax.grad(energy_3d_pinned))
    xyz_rel, _ = jax.lax.scan(
        lambda x, _: (x + jnp.clip(-0.008 * grad_fn(x), -0.04, 0.04), None),
        pos_j.ravel(),
        None,
        length=250,
    )
    hess = np.asarray(jax.hessian(energy_3d_pinned)(xyz_rel))
    cov = np.linalg.pinv(hess, rcond=1e-10)
    pos_rel = np.asarray(xyz_rel).reshape(-1, 3)

    dists = np.linalg.norm(pos_rel - pos_rel[c_center], axis=1)
    nbr = int(np.where((dists > 0.5) & (dists < 2.2))[0][0])
    u3 = pos_rel[nbr] - pos_rel[c_center]
    u3 /= np.linalg.norm(u3)
    b_vec = np.zeros(len(xyz_rel), dtype=np.float64)
    b_vec[3 * nbr : 3 * nbr + 3] = u3
    b_vec[3 * c_center : 3 * c_center + 3] = -u3

    var_per_kbt = float(b_vec @ cov @ b_vec)
    k_sic_eff = 1.0 / max(var_per_kbt, 1e-8)
    k_sic_bare = 2.0 * params.sic_de * (params.sic_alpha ** 2)
    _SIC3_NET_STIFFNESS_CACHE = float(k_sic_eff / k_sic_bare)
    return _SIC3_NET_STIFFNESS_CACHE


_SIC3_CAGE_COMPLIANCE_CACHE: float | None = None


def compute_sic3_cage_compliance_factor() -> float:
    """Compute ratio of Si-to-C3-cage centroid 2D variance to isolated Si-C bond 3D variance.

    Used by Track F v3 (OU cage-variance estimator) to convert measured collective
    Si-cage spring constants k_cage back to pair bond stiffness k_SiC:
        k_SiC = (2 / z_eff) * k_cage / c_cage  (Wait: actually k_bond / k_eff_per_dof!)
    Specifically returns ratio = (2 / 3) * k_cage / k_sic_bare so dividing by this ratio
    calibrates Track F's (2 / z) * k_cage directly onto true k_sic_bare.
    """
    global _SIC3_CAGE_COMPLIANCE_CACHE
    if _SIC3_CAGE_COMPLIANCE_CACHE is not None:
        return _SIC3_CAGE_COMPLIANCE_CACHE

    init_jax()
    a = GRAPHENE_CC_A
    a1 = np.array([np.sqrt(3.0) * a, 0.0, 0.0])
    a2 = np.array([0.5 * np.sqrt(3.0) * a, 1.5 * a, 0.0])
    pts = [ix * a1 + iy * a2 + np.array([0.0, b, 0.0]) for ix in range(5) for iy in range(5) for b in (0.0, a)]
    pos = np.array(pts, dtype=np.float64)
    pos -= pos.mean(axis=0)
    r_from_center = np.linalg.norm(pos[:, :2], axis=1)
    c_center = int(np.argmin(r_from_center))

    sp = np.zeros(len(pos), dtype=np.int32)
    sp[c_center] = 1
    pos[c_center, 2] = 0.55

    is_pin = r_from_center > 4.2
    pos_j = jnp.asarray(pos, dtype=np.float64)
    sp_j = jnp.asarray(sp, dtype=np.int32)
    pin_w = jnp.asarray(is_pin[:, None], dtype=np.float64)
    is_c = jnp.asarray(sp == 0, dtype=np.float64)
    params = DigitalTwinParams()

    def energy_3d_pinned(xyz_flat: jax.Array) -> jax.Array:
        xyz = xyz_flat.reshape(-1, 3)
        e_phys = compute_3d_energy(xyz, sp_j, params)
        e_pin = 0.5 * 50.0 * jnp.sum(pin_w[:, 0] * jnp.sum((xyz - pos_j) ** 2, axis=1))
        # Mild flexural stabilization on C z-heights prevents finite-patch buckling saddle modes
        e_flex = 0.5 * 0.5 * jnp.sum(is_c * (xyz[:, 2] ** 2))
        return e_phys + e_pin + e_flex

    grad_fn = jax.jit(jax.grad(energy_3d_pinned))
    xyz_rel, _ = jax.lax.scan(
        lambda x, _: (x + jnp.clip(-0.008 * grad_fn(x), -0.04, 0.04), None),
        pos_j.ravel(),
        None,
        length=500,
    )
    hess = np.asarray(jax.hessian(energy_3d_pinned)(xyz_rel))
    eigvals, eigvecs = np.linalg.eigh(hess)
    inv_eigs = np.where(eigvals > 0.1, 1.0 / eigvals, 0.0)
    cov = (eigvecs * inv_eigs) @ eigvecs.T
    pos_rel = np.asarray(xyz_rel).reshape(-1, 3)

    dists = np.linalg.norm(pos_rel - pos_rel[c_center], axis=1)
    nbrs = np.where((dists > 0.5) & (dists < 2.2))[0][:3]
    z_n = max(len(nbrs), 1)

    var_2d_sum = 0.0
    for axis in (0, 1):
        v = np.zeros(len(xyz_rel), dtype=np.float64)
        v[3 * c_center + axis] = 1.0
        for nb in nbrs:
            v[3 * int(nb) + axis] = -1.0 / z_n
        var_2d_sum += float(v @ cov @ v)

    var_per_dof = 0.5 * var_2d_sum
    k_cage_2d = 1.0 / max(var_per_dof, 1e-8)
    k_sic_bare = 2.0 * params.sic_de * (params.sic_alpha ** 2)
    _SIC3_CAGE_COMPLIANCE_CACHE = float((2.0 / z_n) * k_cage_2d / k_sic_bare)
    return _SIC3_CAGE_COMPLIANCE_CACHE
