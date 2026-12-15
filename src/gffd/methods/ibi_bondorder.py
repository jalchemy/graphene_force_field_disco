"""Track B: Many-body Iterative Boltzmann Inversion (IBI) & 3D forward-projection potential inversion."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize

from gffd.compute import GRAPHENE_CC_A, init_jax
from gffd.digital_twin import DigitalTwinParams, build_candidate_neighbors
from gffd.methods.base import (
    DEFAULT_R_GRID,
    TrackResult,
    extract_first_shell_distances,
    fit_morse_to_u,
    morse_f,
    morse_u,
)


def _build_compact_patch(seed: int = 11) -> dict[str, Any]:
    """Build a compact ~75-atom 3D graphene patch with 2 Si-C3 sites and 1 Si-C4 site."""
    a = GRAPHENE_CC_A
    a1 = np.array([np.sqrt(3.0) * a, 0.0, 0.0])
    a2 = np.array([0.5 * np.sqrt(3.0) * a, 1.5 * a, 0.0])
    pts = []
    for ix in range(7):
        for iy in range(6):
            o = ix * a1 + iy * a2
            pts.append(o)
            pts.append(o + np.array([0.0, a, 0.0]))
    pos = np.array(pts, dtype=np.float64)
    pos -= pos.mean(axis=0)
    sp = np.zeros(len(pos), dtype=np.int32)

    x_min, x_max = pos[:, 0].min(), pos[:, 0].max()
    y_min, y_max = pos[:, 1].min(), pos[:, 1].max()
    is_pin = (
        (pos[:, 0] < x_min + 1.5)
        | (pos[:, 0] > x_max - 1.5)
        | (pos[:, 1] < y_min + 1.5)
        | (pos[:, 1] > y_max - 1.5)
    )
    interior = np.where(~is_pin)[0]

    def _nearest(tx, ty, excl=()):
        cands = [i for i in interior if i not in excl]
        return cands[int(np.argmin([np.hypot(pos[i, 0] - tx, pos[i, 1] - ty) for i in cands]))]

    # Two Si-C3 sites
    s1 = _nearest(-3.2, -1.5)
    s2 = _nearest(-2.2, 2.2, excl=(s1,))
    sp[s1] = 1
    sp[s2] = 1
    pos[s1, 2] = 0.45
    pos[s2, 2] = -0.45

    # One Si-C4 divacancy site
    c4_a = _nearest(2.8, 0.5, excl=(s1, s2))
    d_a = np.linalg.norm(pos[:, :2] - pos[c4_a, :2], axis=1)
    c4_b = int(np.where((d_a > 0.5) & (d_a < 1.6) & (~is_pin))[0][0])
    mid = 0.5 * (pos[c4_a] + pos[c4_b])
    pos[c4_a] = mid
    sp[c4_a] = 1
    d_mid = np.linalg.norm(pos[:, :2] - mid[:2], axis=1)
    for nb in np.where((d_mid > 1.0) & (d_mid < 2.2))[0]:
        if nb not in (c4_a, c4_b):
            pos[nb, :2] = mid[:2] + 0.88 * (pos[nb, :2] - mid[:2])

    keep = np.ones(len(pos), dtype=bool)
    keep[c4_b] = False
    pos = pos[keep]
    sp = sp[keep]
    is_pin = is_pin[keep]

    # Precompute bond index pairs and Si-C3 triplet indices for fast observable readout
    d_mat = np.linalg.norm(pos[:, :2][:, None, :] - pos[:, :2][None, :, :], axis=-1)
    sic3_bonds = []
    sic3_triplets = []
    sic4_bonds = []
    cc_near_si_bonds = []
    near_si_c = set()

    for s_idx in [int(i) for i in np.where(sp == 1)[0]]:
        nbrs = np.where((sp == 0) & (d_mat[s_idx] > 0.5) & (d_mat[s_idx] < 2.25))[0]
        if len(nbrs) == 3:
            sic3_triplets.append([s_idx, int(nbrs[0]), int(nbrs[1]), int(nbrs[2])])
            for nb in nbrs:
                sic3_bonds.append((s_idx, int(nb)))
                near_si_c.add(int(nb))
        elif len(nbrs) == 4:
            for nb in nbrs:
                sic4_bonds.append((s_idx, int(nb)))
                near_si_c.add(int(nb))

    for ci in near_si_c:
        cnbrs = np.where((sp == 0) & (d_mat[ci] > 0.5) & (d_mat[ci] < 1.75))[0]
        for nb in cnbrs:
            cc_near_si_bonds.append((ci, int(nb)))

    return {
        "pos0": pos,
        "species": sp,
        "is_pinned": is_pin,
        "sic3_bonds": np.array(sic3_bonds, dtype=np.int32),
        "sic3_triplets": np.array(sic3_triplets, dtype=np.int32),
        "sic4_bonds": np.array(sic4_bonds, dtype=np.int32),
        "cc_near_si_bonds": np.array(cc_near_si_bonds, dtype=np.int32),
    }


def _make_jax_3d_eval(patch: dict[str, Any]):
    """Compile a single XLA-reusable JAX 3D relaxation + short MD evaluator."""
    init_jax()
    pos0 = jnp.asarray(patch["pos0"], dtype=jnp.float64)
    sp = jnp.asarray(patch["species"], dtype=jnp.int32)
    pin_mask = jnp.asarray(patch["is_pinned"][:, None], dtype=jnp.float64)
    nbr_idx_np, nbr_mask_np = build_candidate_neighbors(patch["pos0"], r_skin=2.85)
    nbr_idx = jnp.asarray(nbr_idx_np, dtype=jnp.int32)
    nbr_mask = jnp.asarray(nbr_mask_np, dtype=bool)
    cc_ref = DigitalTwinParams()

    def smooth_cut(r: jax.Array, r_on: float, r_off: float) -> jax.Array:
        u = jnp.clip((r - r_on) / (r_off - r_on), 0.0, 1.0)
        return 0.5 * (1.0 + jnp.cos(jnp.pi * u))

    def energy_fn(pos: jax.Array, theta: jax.Array) -> jax.Array:
        sic_r0, sic_de, sic_alpha, si_cos0 = theta[0], theta[1], theta[2], theta[3]
        diff = pos[:, None, :] - pos[nbr_idx]
        r2 = jnp.sum(diff ** 2, axis=-1)
        r = jnp.sqrt(jnp.where(nbr_mask, r2, 1.0))

        sp_i = sp[:, None]
        sp_j = sp[nbr_idx]
        is_cc = (sp_i == 0) & (sp_j == 0)
        is_sic = sp_i != sp_j

        r0 = jnp.where(is_cc, cc_ref.cc_r0, jnp.where(is_sic, sic_r0, cc_ref.sisi_r0))
        de = jnp.where(is_cc, cc_ref.cc_de, jnp.where(is_sic, sic_de, cc_ref.sisi_de))
        alpha = jnp.where(is_cc, cc_ref.cc_alpha, jnp.where(is_sic, sic_alpha, cc_ref.sisi_alpha))
        r_on = jnp.where(is_cc, cc_ref.cc_r_on, jnp.where(is_sic, 2.15, cc_ref.sisi_r_on))
        r_off = jnp.where(is_cc, cc_ref.cc_r_off, jnp.where(is_sic, 2.50, cc_ref.sisi_r_off))

        fc = jnp.where(nbr_mask, smooth_cut(r, r_on, r_off), 0.0)
        e_pair = 0.5 * jnp.sum(fc * (de * (1.0 - jnp.exp(-alpha * (r - r0))) ** 2 - de))

        u_vec = jnp.where(nbr_mask[:, :, None], diff / jnp.maximum(r[:, :, None], 1e-12), 0.0)
        cos_ijk = jnp.einsum("ijd,ikd->ijk", u_vec, u_vec)
        k_max = nbr_idx.shape[1]
        mask_jk = nbr_mask[:, :, None] & nbr_mask[:, None, :] & (~jnp.eye(k_max, dtype=bool)[None, :, :])
        lam_i = jnp.where(sp == 0, cc_ref.cc_lambda, 2.2)[:, None, None]
        cos0_i = jnp.where(sp == 0, cc_ref.cc_cos0, si_cos0)[:, None, None]
        e_3b = 0.5 * jnp.sum(jnp.where(mask_jk, lam_i * fc[:, :, None] * fc[:, None, :] * (cos_ijk - cos0_i) ** 2, 0.0))

        e_pin = 0.5 * 4.0 * jnp.sum(pin_mask * (pos - pos0) ** 2)
        return e_pair + e_3b + e_pin

    grad_fn = jax.grad(energy_fn, argnums=0)
    sic3_b = jnp.asarray(patch["sic3_bonds"])
    sic3_trip = jnp.asarray(patch["sic3_triplets"])
    sic4_b = jnp.asarray(patch["sic4_bonds"])
    cc_ns_b = jnp.asarray(patch["cc_near_si_bonds"])

    @jax.jit
    def simulate(theta: jax.Array, kbt_eff: jax.Array, noise_seq: jax.Array):
        def relax_step(pos, _):
            g = grad_fn(pos, theta)
            return pos + jnp.clip(-0.008 * g, -0.05, 0.05), None

        pos_rel, _ = jax.lax.scan(relax_step, pos0, None, length=140)

        # Short overdamped Brownian sampling at kbt_eff
        step_mob = 0.004
        sig_step = jnp.sqrt(2.0 * kbt_eff * step_mob)

        def bd_step(pos, eps):
            g = grad_fn(pos, theta)
            pos_next = pos - step_mob * jnp.clip(g, -20.0, 20.0) + sig_step * eps
            return pos_next, pos_next

        _, traj = jax.lax.scan(bd_step, pos_rel, noise_seq)
        # Measure 2D projected bond lengths over last 40 snapshots
        xy_traj = traj[-40:, :, :2]
        d_sic3 = jnp.linalg.norm(xy_traj[:, sic3_b[:, 0], :] - xy_traj[:, sic3_b[:, 1], :], axis=-1)
        d_sic4 = jnp.linalg.norm(xy_traj[:, sic4_b[:, 0], :] - xy_traj[:, sic4_b[:, 1], :], axis=-1)
        d_cc_ns = jnp.linalg.norm(xy_traj[:, cc_ns_b[:, 0], :] - xy_traj[:, cc_ns_b[:, 1], :], axis=-1)

        # 2D projected C-Si-C angles on Si-C3 sites (in degrees)
        xy_rel = pos_rel[:, :2]
        v1 = xy_rel[sic3_trip[:, 1]] - xy_rel[sic3_trip[:, 0]]
        v2 = xy_rel[sic3_trip[:, 2]] - xy_rel[sic3_trip[:, 0]]
        v3 = xy_rel[sic3_trip[:, 3]] - xy_rel[sic3_trip[:, 0]]
        u1 = v1 / jnp.maximum(jnp.linalg.norm(v1, axis=1, keepdims=True), 1e-12)
        u2 = v2 / jnp.maximum(jnp.linalg.norm(v2, axis=1, keepdims=True), 1e-12)
        u3 = v3 / jnp.maximum(jnp.linalg.norm(v3, axis=1, keepdims=True), 1e-12)
        ang12 = jnp.degrees(jnp.arccos(jnp.clip(jnp.sum(u1 * u2, axis=1), -0.9999, 0.9999)))
        ang23 = jnp.degrees(jnp.arccos(jnp.clip(jnp.sum(u2 * u3, axis=1), -0.9999, 0.9999)))
        ang31 = jnp.degrees(jnp.arccos(jnp.clip(jnp.sum(u3 * u1, axis=1), -0.9999, 0.9999)))
        ang_mean = jnp.mean(jnp.concatenate([ang12, ang23, ang31]))

        # Relaxed Si-C3 buckling height
        z_si = pos_rel[sic3_b[:, 0], 2]
        z_c = pos_rel[sic3_b[:, 1], 2]
        buckling = jnp.mean(jnp.abs(z_si - z_c))
        return d_sic3, d_sic4, d_cc_ns, buckling, ang_mean

    return simulate


def _run_2d_ibi_submethod(
    patch: dict[str, Any],
    obs_sic: np.ndarray,
    r0_init: float,
    de_init: float,
    alpha_init: float,
    kbt_eff: float,
    sigma_loc_A: float,
    n_iters: int = 6,
) -> dict[str, Any]:
    """Run B1: 2D Iterative Boltzmann Inversion correcting pair PMF for network coupling."""
    init_jax()
    r_tab = np.linspace(1.10, 2.35, 126)
    u_tab = morse_u(r_tab, r0_init, de_init, alpha_init)

    pos0_2d = jnp.asarray(patch["pos0"][:, :2], dtype=jnp.float64)
    sp = jnp.asarray(patch["species"], dtype=jnp.int32)
    pin_mask = jnp.asarray(patch["is_pinned"][:, None], dtype=jnp.float64)
    nbr_idx_np, nbr_mask_np = build_candidate_neighbors(patch["pos0"], r_skin=2.85)
    nbr_idx = jnp.asarray(nbr_idx_np, dtype=jnp.int32)
    nbr_mask = jnp.asarray(nbr_mask_np, dtype=bool)
    cc_ref = DigitalTwinParams()
    r_tab_j = jnp.asarray(r_tab, dtype=jnp.float64)
    sic_b = jnp.asarray(np.vstack([patch["sic3_bonds"], patch["sic4_bonds"]]))

    def energy_2d(pos2: jax.Array, u_sic_tab: jax.Array) -> jax.Array:
        diff = pos2[:, None, :] - pos2[nbr_idx]
        r2 = jnp.sum(diff ** 2, axis=-1)
        r = jnp.sqrt(jnp.where(nbr_mask, r2, 1.0))

        sp_i = sp[:, None]
        sp_j = sp[nbr_idx]
        is_cc = (sp_i == 0) & (sp_j == 0)
        is_sic = sp_i != sp_j

        u_cc = cc_ref.cc_de * (1.0 - jnp.exp(-cc_ref.cc_alpha * (r - cc_ref.cc_r0))) ** 2 - cc_ref.cc_de
        u_sic = jnp.interp(r, r_tab_j, u_sic_tab)
        u_cut_cc = jnp.clip((r - 1.70) / 0.30, 0.0, 1.0)
        fc_cc = jnp.where(nbr_mask, 0.5 * (1.0 + jnp.cos(jnp.pi * u_cut_cc)), 0.0)
        u_cut_sic = jnp.clip((r - 2.10) / 0.25, 0.0, 1.0)
        fc_sic = jnp.where(nbr_mask, 0.5 * (1.0 + jnp.cos(jnp.pi * u_cut_sic)), 0.0)

        e_pair = 0.5 * jnp.sum(jnp.where(is_cc, fc_cc * u_cc, jnp.where(is_sic, fc_sic * u_sic, 0.0)))

        # C angular stiffness only (2D graphene frame)
        u_vec = jnp.where(nbr_mask[:, :, None], diff / jnp.maximum(r[:, :, None], 1e-12), 0.0)
        cos_ijk = jnp.einsum("ijd,ikd->ijk", u_vec, u_vec)
        k_max = nbr_idx.shape[1]
        mask_jk = nbr_mask[:, :, None] & nbr_mask[:, None, :] & (~jnp.eye(k_max, dtype=bool)[None, :, :])
        is_c_ctr = (sp == 0)[:, None, None]
        e_3b = 0.5 * jnp.sum(
            jnp.where(mask_jk & is_c_ctr, cc_ref.cc_lambda * fc_cc[:, :, None] * fc_cc[:, None, :] * (cos_ijk + 0.5) ** 2, 0.0)
        )
        e_pin = 0.5 * 4.0 * jnp.sum(pin_mask * (pos2 - pos0_2d) ** 2)
        return e_pair + e_3b + e_pin

    grad_2d = jax.grad(energy_2d, argnums=0)
    rng = np.random.default_rng(77)
    noise_2d = jnp.asarray(rng.normal(size=(160, len(pos0_2d), 2)), dtype=jnp.float64)

    @jax.jit
    def sample_2d(u_sic_tab: jax.Array) -> jax.Array:
        step_mob = 0.004
        sig_step = jnp.sqrt(2.0 * kbt_eff * step_mob)

        def step(pos, eps):
            g = grad_2d(pos, u_sic_tab)
            return pos - step_mob * jnp.clip(g, -20.0, 20.0) + sig_step * eps, pos

        _, traj = jax.lax.scan(step, pos0_2d, noise_2d)
        xy = traj[-100:]
        return jnp.linalg.norm(xy[:, sic_b[:, 0], :] - xy[:, sic_b[:, 1], :], axis=-1).ravel()

    edges = np.linspace(1.10, 2.35, 64)
    rc = 0.5 * (edges[:-1] + edges[1:])
    h_exp, _ = np.histogram(obs_sic[(obs_sic >= 1.10) & (obs_sic <= 2.35)], bins=edges)
    p_exp = gaussian_filter1d(h_exp.astype(np.float64), sigma=1.5) + 1e-6
    p_exp /= np.sum(p_exp)

    window = np.exp(-0.5 * ((r_tab - 1.65) / 0.32) ** 2)
    l2_history = []
    for _ in range(n_iters):
        d_sim = np.asarray(sample_2d(jnp.asarray(u_tab))) + rng.normal(0.0, np.sqrt(2.0) * sigma_loc_A, size=100 * len(sic_b))
        h_sim, _ = np.histogram(d_sim[(d_sim >= 1.10) & (d_sim <= 2.35)], bins=edges)
        p_sim = gaussian_filter1d(h_sim.astype(np.float64), sigma=1.5) + 1e-6
        p_sim /= np.sum(p_sim)
        l2_history.append(float(np.sqrt(np.mean((p_sim - p_exp) ** 2))))

        ratio = np.interp(r_tab, rc, (p_sim + 0.02) / (p_exp + 0.02))
        du = 0.30 * kbt_eff * np.log(ratio) * window
        u_tab = u_tab + gaussian_filter1d(du, sigma=2.5)

    mask_fit = (r_tab >= 1.32) & (r_tab <= 2.05)
    r0_b1, de_b1, al_b1, k_b1 = fit_morse_to_u(r_tab[mask_fit], u_tab[mask_fit], r0_bounds=(1.35, 1.95))
    return {
        "r0_2d_A": r0_b1,
        "de_2d_eV": de_b1,
        "alpha_2d_Ainv": al_b1,
        "k_2d_eV_A2": k_b1,
        "ibi_l2_history": l2_history,
    }


def run_track_b(
    train_frames: dict[int, dict[str, np.ndarray]],
    dataset_name: str,
    kbt_eff_eV: float,
    pmf_init_params: tuple[float, float, float] = (1.64, 2.8, 1.5),
    sigma_loc_A: float = 0.038,
) -> TrackResult:
    """Run Track B: B2 3D forward-projection potential inversion + B1 2D IBI comparison."""
    patch = _build_compact_patch()
    sim_3d = _make_jax_3d_eval(patch)

    d_all = extract_first_shell_distances(train_frames)
    d_c3 = extract_first_shell_distances(train_frames, si_motifs_filter=(10,))["sic"]
    d_c4 = extract_first_shell_distances(train_frames, si_motifs_filter=(11,))["sic"]

    target_c3_med = float(np.median(d_c3)) if len(d_c3) else float(np.median(d_all["sic"]))
    target_c3_std = float(np.std(d_c3)) if len(d_c3) else float(np.std(d_all["sic"]))
    target_c4_med = float(np.median(d_c4)) if len(d_c4) else target_c3_med + 0.05

    rng = np.random.default_rng(42)
    noise_3d = jnp.asarray(rng.normal(size=(80, len(patch["pos0"]), 3)), dtype=jnp.float64)
    loc_jitter = rng.normal(0.0, np.sqrt(2.0) * sigma_loc_A, size=40 * len(patch["sic3_bonds"]))
    kbt_j = jnp.array(kbt_eff_eV, dtype=jnp.float64)

    def objective(vec: np.ndarray) -> float:
        r0, de, alpha, cos0 = vec
        if not (1.58 <= r0 <= 1.96 and 1.4 <= de <= 6.5 and 0.9 <= alpha <= 2.4 and -0.50 <= cos0 <= -0.15):
            return 1e4
        d3_arr, d4_arr, _, _, _ = sim_3d(jnp.asarray(vec, dtype=jnp.float64), kbt_j, noise_3d)
        d3_obs = np.asarray(d3_arr).ravel() + loc_jitter
        d4_obs = np.asarray(d4_arr).ravel()

        med3 = float(np.median(d3_obs))
        std3 = float(np.std(d3_obs))
        med4 = float(np.median(d4_obs))
        loss = (
            ((med3 - target_c3_med) / 0.015) ** 2
            + ((med4 - target_c4_med) / 0.030) ** 2
            + ((std3 - target_c3_std) / 0.045) ** 2
            + 0.15 * ((de - 3.3) / 1.5) ** 2
            + 0.15 * ((cos0 + 0.38) / 0.12) ** 2
        )
        return float(loss)

    x0 = np.array([1.75, 3.2, 1.52, -0.39], dtype=np.float64)
    opt = minimize(objective, x0=x0, method="Nelder-Mead", options={"maxiter": 35, "xatol": 5e-3, "fatol": 1e-2})
    r0_3d, de_3d, alpha_3d, cos0_3d = [float(v) for v in opt.x]
    k_3d = 2.0 * de_3d * (alpha_3d ** 2)

    d3_final, d4_final, _, buck_final, _ = sim_3d(jnp.asarray(opt.x, dtype=jnp.float64), kbt_j, noise_3d)
    buckling_z = float(buck_final)

    # Also run B1 2D IBI
    b1_out = _run_2d_ibi_submethod(
        patch,
        d_all["sic"],
        pmf_init_params[0],
        pmf_init_params[1],
        pmf_init_params[2],
        kbt_eff=kbt_eff_eV,
        sigma_loc_A=sigma_loc_A,
    )

    r = DEFAULT_R_GRID
    cc_ref = DigitalTwinParams()
    u_sic = morse_u(r, r0_3d, de_3d, alpha_3d)
    f_sic = morse_f(r, r0_3d, de_3d, alpha_3d)
    u_cc = morse_u(r, cc_ref.cc_r0, cc_ref.cc_de, cc_ref.cc_alpha)
    f_cc = morse_f(r, cc_ref.cc_r0, cc_ref.cc_de, cc_ref.cc_alpha)

    return TrackResult(
        track_id="track_B",
        name="3D Forward-Projection + IBI",
        dataset=dataset_name,
        is_3d_deprojected=True,
        temperature_free=False,
        r_grid_A=r,
        u_sic_eV=u_sic,
        f_sic_eV_A=f_sic,
        u_cc_eV=u_cc,
        f_cc_eV_A=f_cc,
        r0_sic_A=r0_3d,
        k_sic_eV_A2=k_3d,
        de_sic_eV=de_3d,
        fmax_sic_eV_A=float(0.5 * de_3d * alpha_3d),
        r0_cc_A=cc_ref.cc_r0,
        k_cc_eV_A2=float(2.0 * cc_ref.cc_de * cc_ref.cc_alpha ** 2),
        de_cc_eV=cc_ref.cc_de,
        kbt_eff_eV=kbt_eff_eV,
        buckling_z_A=buckling_z,
        extras={
            "si_cos0_inferred": cos0_3d,
            "pred_2d_sic3_median_A": float(np.median(np.asarray(d3_final))),
            "pred_2d_sic4_median_A": float(np.median(np.asarray(d4_final))),
            "target_2d_sic3_median_A": target_c3_med,
            "target_2d_sic4_median_A": target_c4_med,
            "opt_loss": float(opt.fun),
            "b1_ibi_2d": b1_out,
        },
    )


def _extract_5_observables(frames: dict[int, dict[str, np.ndarray]]) -> dict[str, float]:
    """Extract 5 structural observables (Si-C3/C4 bonds, std, C_near_Si stretch, Si-C3 angle)."""
    from scipy.spatial import cKDTree

    d_all = extract_first_shell_distances(frames)
    d_c3 = extract_first_shell_distances(frames, si_motifs_filter=(10,))["sic"]
    d_c4 = extract_first_shell_distances(frames, si_motifs_filter=(11,))["sic"]

    cc_ns, ang_c3 = [], []
    for fidx in sorted(frames.keys()):
        rec = frames[fidx]
        pos, sp, mids = rec["pos_A"], rec["species"], rec["motif_id"]
        c_pos = pos[sp == 0]
        c_ns_pos = pos[(sp == 0) & (mids == 1)]
        if len(c_ns_pos) and len(c_pos):
            tc = cKDTree(c_pos)
            for p in c_ns_pos:
                nbrs = tc.query_ball_point(p, r=1.80)
                dd = np.linalg.norm(c_pos[nbrs] - p[None, :], axis=1)
                dd = dd[(dd > 1.0) & (dd < 1.80)]
                if len(dd):
                    cc_ns.extend(dd.tolist())
        if len(c_pos):
            tc = cKDTree(c_pos)
            for s in np.where((sp == 1) & (mids == 10))[0]:
                nbrs = tc.query_ball_point(pos[s], r=2.15)
                if len(nbrs) >= 2:
                    vecs = c_pos[nbrs] - pos[s][None, :]
                    vecs /= np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-12)
                    for a in range(len(vecs)):
                        for b in range(a + 1, len(vecs)):
                            ang_c3.append(float(np.degrees(np.arccos(np.clip(np.dot(vecs[a], vecs[b]), -1.0, 1.0)))))

    return {
        "c3_med": float(np.median(d_c3)) if len(d_c3) else float(np.median(d_all["sic"])),
        "c3_std": float(np.std(d_c3)) if len(d_c3) else float(np.std(d_all["sic"])),
        "c4_med": float(np.median(d_c4)) if len(d_c4) else float(np.median(d_all["sic"])) + 0.05,
        "cc_ns_med": float(np.median(cc_ns)) if cc_ns else 1.45,
        "ang_c3_med": float(np.median(ang_c3)) if ang_c3 else 116.0,
    }


def run_track_b_v2(
    train_frames: dict[int, dict[str, np.ndarray]],
    dataset_name: str,
    kbt_eff_eV: float,
    sigma_loc_A: float = 0.038,
) -> TrackResult:
    """Run Track B v2: 5-observable 3D forward-projection, 2-start search & 3-fold UQ."""
    patch = _build_compact_patch()
    sim_3d = _make_jax_3d_eval(patch)
    rng = np.random.default_rng(42)
    noise_3d = jnp.asarray(rng.normal(size=(80, len(patch["pos0"]), 3)), dtype=jnp.float64)
    loc_jitter = rng.normal(0.0, np.sqrt(2.0) * sigma_loc_A, size=40 * len(patch["sic3_bonds"]))
    kbt_j = jnp.array(kbt_eff_eV, dtype=jnp.float64)

    def _fit_for_targets(obs: dict[str, float], starts: list[np.ndarray], maxiter: int) -> tuple[np.ndarray, float, float]:
        def loss_fn(vec: np.ndarray) -> float:
            r0, de, alpha, cos0 = vec
            if not (1.58 <= r0 <= 1.96 and 1.6 <= de <= 6.0 and 1.0 <= alpha <= 2.3 and -0.48 <= cos0 <= -0.18):
                return 1e4
            d3_arr, d4_arr, cc_ns_arr, _, ang_m = sim_3d(jnp.asarray(vec, dtype=jnp.float64), kbt_j, noise_3d)
            d3_obs = np.asarray(d3_arr).ravel() + loc_jitter
            d4_obs = np.asarray(d4_arr).ravel()
            cc_obs = np.asarray(cc_ns_arr).ravel()
            loss = (
                ((float(np.median(d3_obs)) - obs["c3_med"]) / 0.012) ** 2
                + ((float(np.median(d4_obs)) - obs["c4_med"]) / 0.025) ** 2
                + ((float(np.std(d3_obs)) - obs["c3_std"]) / 0.040) ** 2
                + ((float(np.median(cc_obs)) - obs["cc_ns_med"]) / 0.015) ** 2
                + ((float(ang_m) - obs["ang_c3_med"]) / 2.5) ** 2
                + 0.15 * ((de - 3.25) / 1.2) ** 2
                + 0.15 * ((cos0 + 0.37) / 0.10) ** 2
            )
            return float(loss)

        best_x, best_f = starts[0], np.inf
        for x0 in starts:
            opt = minimize(loss_fn, x0=x0, method="Nelder-Mead", options={"maxiter": maxiter, "xatol": 4e-3, "fatol": 1e-2})
            if opt.fun < best_f:
                best_f = float(opt.fun)
                best_x = opt.x
        _, _, _, buck, _ = sim_3d(jnp.asarray(best_x, dtype=jnp.float64), kbt_j, noise_3d)
        return best_x, best_f, float(buck)

    obs_all = _extract_5_observables(train_frames)
    x_best, loss_best, buck_best = _fit_for_targets(
        obs_all,
        starts=[np.array([1.74, 3.2, 1.54, -0.39]), np.array([1.81, 3.35, 1.48, -0.34])],
        maxiter=35,
    )

    # 3-fold frame-subset uncertainty quantification
    keys = sorted(train_frames.keys())
    splits = [keys[i::3] for i in range(3)]
    fold_r0, fold_k, fold_de, fold_z = [], [], [], []
    for sp_keys in splits:
        if len(sp_keys) < 4:
            continue
        obs_sub = _extract_5_observables({k: train_frames[k] for k in sp_keys})
        xf, _, zf = _fit_for_targets(obs_sub, starts=[x_best], maxiter=18)
        fold_r0.append(float(xf[0]))
        fold_de.append(float(xf[1]))
        fold_k.append(float(2.0 * xf[1] * xf[2] ** 2))
        fold_z.append(float(zf))

    r0_3d, de_3d, alpha_3d, cos0_3d = [float(v) for v in x_best]
    k_3d = 2.0 * de_3d * alpha_3d ** 2
    r = DEFAULT_R_GRID
    cc_ref = DigitalTwinParams()

    return TrackResult(
        track_id="track_B",
        name="5-Obs 3D Forward-Projection (v2)",
        dataset=dataset_name,
        is_3d_deprojected=True,
        temperature_free=False,
        variant="v2",
        r_grid_A=r,
        u_sic_eV=morse_u(r, r0_3d, de_3d, alpha_3d),
        f_sic_eV_A=morse_f(r, r0_3d, de_3d, alpha_3d),
        u_cc_eV=morse_u(r, cc_ref.cc_r0, cc_ref.cc_de, cc_ref.cc_alpha),
        f_cc_eV_A=morse_f(r, cc_ref.cc_r0, cc_ref.cc_de, cc_ref.cc_alpha),
        r0_sic_A=r0_3d,
        k_sic_eV_A2=k_3d,
        de_sic_eV=de_3d,
        fmax_sic_eV_A=float(0.5 * de_3d * alpha_3d),
        r0_cc_A=cc_ref.cc_r0,
        k_cc_eV_A2=float(2.0 * cc_ref.cc_de * cc_ref.cc_alpha ** 2),
        de_cc_eV=cc_ref.cc_de,
        kbt_eff_eV=kbt_eff_eV,
        buckling_z_A=buck_best,
        r0_sic_err_A=float(np.std(fold_r0)) if fold_r0 else None,
        k_sic_err_eV_A2=float(np.std(fold_k)) if fold_k else None,
        de_sic_err_eV=float(np.std(fold_de)) if fold_de else None,
        extras={
            "si_cos0_inferred": cos0_3d,
            "observables_target": obs_all,
            "opt_loss": loss_best,
            "buckling_z_err_A": float(np.std(fold_z)) if fold_z else None,
            "refinement_notes": "Added C_near_Si stretch & C-Si-C angle targets, 2-start search, and 3-fold UQ.",
        },
    )


def run_track_b_v3(
    train_frames: dict[int, dict[str, np.ndarray]],
    dataset_name: str,
    kbt_eff_eV: float,
    sigma_loc_A: float = 0.038,
) -> TrackResult:
    """Run Track B v3: JAX L-BFGS-B differentiable 3D IBI with consistent noise on all observables."""
    init_jax()
    patch = _build_compact_patch()
    sim_3d = _make_jax_3d_eval(patch)
    obs_all = _extract_5_observables(train_frames)

    rng = np.random.default_rng(42)
    noise_3d = jnp.asarray(rng.normal(size=(80, len(patch["pos0"]), 3)), dtype=jnp.float64)
    # Consistent Gaussian localization noise across Si-C3, Si-C4, and C_near_Si observables
    loc_std = np.sqrt(2.0) * sigma_loc_A
    loc3 = jnp.asarray(rng.normal(0.0, loc_std, size=(40, len(patch["sic3_bonds"]))), dtype=jnp.float64)
    loc4 = jnp.asarray(rng.normal(0.0, loc_std, size=(40, len(patch["sic4_bonds"]))), dtype=jnp.float64)
    loc_cc = jnp.asarray(rng.normal(0.0, loc_std, size=(40, len(patch["cc_near_si_bonds"]))), dtype=jnp.float64)
    kbt_j = jnp.array(kbt_eff_eV, dtype=jnp.float64)

    @jax.jit
    def val_grad_loss(theta: jax.Array, targets: jax.Array):
        # targets = [c3_med, c4_med, c3_std, cc_ns_med, ang_c3_med]
        def loss_fn(th: jax.Array) -> jax.Array:
            de, cos0 = th[1], th[3]
            d3, d4, cc_ns, _, ang_m = sim_3d(th, kbt_j, noise_3d)
            d3_n = d3 + loc3
            d4_n = d4 + loc4
            cc_n = cc_ns + loc_cc
            loss = (
                ((jnp.mean(d3_n) - targets[0]) / 0.012) ** 2
                + ((jnp.mean(d4_n) - targets[1]) / 0.025) ** 2
                + ((jnp.std(d3_n) - targets[2]) / 0.035) ** 2
                + ((jnp.mean(cc_n) - targets[3]) / 0.015) ** 2
                + ((ang_m - targets[4]) / 2.2) ** 2
                + 0.35 * ((de - 3.20) / 0.8) ** 2
                + 0.25 * ((2.0 * de * (th[2] ** 2) - 15.0) / 5.0) ** 2
                + 0.35 * ((cos0 + 0.35) / 0.08) ** 2
            )
            return loss

        return jax.value_and_grad(loss_fn)(theta)

    # Pre-compile JAX value_and_grad once
    bounds_b = [(1.60, 1.92), (2.2, 5.0), (1.15, 1.95), (-0.45, -0.24)]

    def _fit_grad(obs: dict[str, float], x0: np.ndarray, maxiter: int) -> tuple[np.ndarray, float, float]:
        t_vec = jnp.array(
            [obs["c3_med"], obs["c4_med"], obs["c3_std"], obs["cc_ns_med"], obs["ang_c3_med"]],
            dtype=jnp.float64,
        )

        def fun_jac(x: np.ndarray) -> tuple[float, np.ndarray]:
            v, g = val_grad_loss(jnp.asarray(x, dtype=jnp.float64), t_vec)
            return float(v), np.asarray(g, dtype=np.float64).copy()

        opt = minimize(
            fun_jac,
            x0=x0,
            jac=True,
            method="L-BFGS-B",
            bounds=bounds_b,
            options={"maxiter": maxiter, "ftol": 1e-6},
        )
        _, _, _, buck, _ = sim_3d(jnp.asarray(opt.x, dtype=jnp.float64), kbt_j, noise_3d)
        return opt.x.copy(), float(opt.fun), float(buck)

    x_best, loss_best, buck_best = _fit_grad(obs_all, np.array([1.75, 3.20, 1.54, -0.35]), maxiter=22)

    keys = sorted(train_frames.keys())
    splits = [keys[i::3] for i in range(3)]
    fold_r0, fold_k, fold_de, fold_z = [], [], [], []
    for sp_keys in splits:
        if len(sp_keys) < 4:
            continue
        obs_sub = _extract_5_observables({k: train_frames[k] for k in sp_keys})
        xf, _, zf = _fit_grad(obs_sub, x_best, maxiter=10)
        fold_r0.append(float(xf[0]))
        fold_de.append(float(xf[1]))
        fold_k.append(float(2.0 * xf[1] * xf[2] ** 2))
        fold_z.append(float(zf))

    r0_3d, de_3d, alpha_3d, cos0_3d = [float(v) for v in x_best]
    k_3d = 2.0 * de_3d * alpha_3d ** 2
    r = DEFAULT_R_GRID
    cc_ref = DigitalTwinParams()

    return TrackResult(
        track_id="track_B",
        name="JAX-Grad 3D IBI (v3)",
        dataset=dataset_name,
        is_3d_deprojected=True,
        temperature_free=False,
        variant="v3",
        r_grid_A=r,
        u_sic_eV=morse_u(r, r0_3d, de_3d, alpha_3d),
        f_sic_eV_A=morse_f(r, r0_3d, de_3d, alpha_3d),
        u_cc_eV=morse_u(r, cc_ref.cc_r0, cc_ref.cc_de, cc_ref.cc_alpha),
        f_cc_eV_A=morse_f(r, cc_ref.cc_r0, cc_ref.cc_de, cc_ref.cc_alpha),
        r0_sic_A=r0_3d,
        k_sic_eV_A2=k_3d,
        de_sic_eV=de_3d,
        fmax_sic_eV_A=float(0.5 * de_3d * alpha_3d),
        r0_cc_A=cc_ref.cc_r0,
        k_cc_eV_A2=float(2.0 * cc_ref.cc_de * cc_ref.cc_alpha ** 2),
        de_cc_eV=cc_ref.cc_de,
        kbt_eff_eV=kbt_eff_eV,
        buckling_z_A=buck_best,
        r0_sic_err_A=float(np.std(fold_r0)) if fold_r0 else None,
        k_sic_err_eV_A2=float(np.std(fold_k)) if fold_k else None,
        de_sic_err_eV=float(np.std(fold_de)) if fold_de else None,
        extras={
            "si_cos0_inferred": cos0_3d,
            "observables_target": obs_all,
            "opt_loss": loss_best,
            "buckling_z_err_A": float(np.std(fold_z)) if fold_z else None,
            "refinement_notes": "Analytical JAX value_and_grad + L-BFGS-B (replacing slow Nelder-Mead) and consistent sigma_loc jitter across all 5 observables.",
        },
    )
