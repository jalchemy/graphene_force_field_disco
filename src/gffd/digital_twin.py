"""JAX-accelerated 3D Digital Twin STEM generator with known ground-truth potentials."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from gffd.compute import GRAPHENE_CC_A, KB_EV_PER_K, init_jax


@dataclass(frozen=True)
class DigitalTwinParams:
    """Ground-truth 3D interatomic potential parameters for synthetic STEM benchmark."""

    # C-C Morse + SW 3-body
    cc_r0: float = 1.420
    cc_de: float = 5.00
    cc_alpha: float = 1.70
    cc_r_on: float = 1.70
    cc_r_off: float = 2.00
    cc_lambda: float = 5.50
    cc_cos0: float = -0.50  # 120 deg sp2 planar

    # Si-C Morse + SW 3-body
    sic_r0: float = 1.760
    sic_de: float = 3.20
    sic_alpha: float = 1.55
    sic_r_on: float = 2.10
    sic_r_off: float = 2.45
    si_lambda: float = 2.00
    si_cos0: float = -0.39  # ~113 deg pyramidal preference matching DFT Si-C3 buckling
    sic_gamma_bo: float = 0.0  # 0.0 preserves exact Morse pair (b_ij = exp(-gamma*(Z-3)) == 1)
    si_c4_angular_scale: float = 1.0  # 1.0 preserves uniform Si angular weight across Z

    # Si-Si Morse
    sisi_r0: float = 2.350
    sisi_de: float = 2.20
    sisi_alpha: float = 1.35
    sisi_r_on: float = 2.60
    sisi_r_off: float = 3.00

    # Simulation & STEM observation parameters
    sim_temp_k: float = 950.0
    sigma_loc_A: float = 0.035
    scan_anisotropy: float = 0.012
    c_dropout_near_si: float = 0.05

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["cc_k_eV_A2"] = 2.0 * self.cc_de * (self.cc_alpha ** 2)
        d["sic_k_eV_A2"] = 2.0 * self.sic_de * (self.sic_alpha ** 2)
        d["sisi_k_eV_A2"] = 2.0 * self.sisi_de * (self.sisi_alpha ** 2)
        return d


def _smooth_cutoff(r: jax.Array, r_on: float, r_off: float) -> jax.Array:
    """C^1-smooth cosine switching function: 1 for r <= r_on, 0 for r >= r_off."""
    u = jnp.clip((r - r_on) / (r_off - r_on), 0.0, 1.0)
    return 0.5 * (1.0 + jnp.cos(jnp.pi * u))


def _bond_order_morse_potential(r: jax.Array, r0: jax.Array, de: jax.Array, alpha: jax.Array, b_ij: jax.Array) -> jax.Array:
    """Abell/Tersoff-Morse energy U(r; b_ij); identical to `_morse_potential` when b_ij == 1."""
    exp_term = jnp.exp(-alpha * (r - r0))
    return de * (exp_term ** 2 - 2.0 * b_ij * exp_term)


def compute_3d_energy(
    positions: jax.Array,
    species: jax.Array,
    params: DigitalTwinParams = DigitalTwinParams(),
) -> jax.Array:
    """Compute E(3)-invariant 3D total potential energy (eV) for (N, 3) positions in Angstroms.

    Species coding: 0 = C, 1 = Si.
    """
    n = positions.shape[0]
    diff = positions[:, None, :] - positions[None, :, :]  # (N, N, 3)
    r2 = jnp.sum(diff ** 2, axis=-1)
    eye = jnp.eye(n, dtype=bool)
    r = jnp.sqrt(jnp.where(eye, 1.0, r2))

    sp_i = species[:, None]
    sp_j = species[None, :]
    is_cc = (sp_i == 0) & (sp_j == 0)
    is_sic = (sp_i != sp_j)

    r0 = jnp.where(is_cc, params.cc_r0, jnp.where(is_sic, params.sic_r0, params.sisi_r0))
    de = jnp.where(is_cc, params.cc_de, jnp.where(is_sic, params.sic_de, params.sisi_de))
    alpha = jnp.where(is_cc, params.cc_alpha, jnp.where(is_sic, params.sic_alpha, params.sisi_alpha))
    r_on = jnp.where(is_cc, params.cc_r_on, jnp.where(is_sic, params.sic_r_on, params.sisi_r_on))
    r_off = jnp.where(is_cc, params.cc_r_off, jnp.where(is_sic, params.sic_r_off, params.sisi_r_off))

    fc = jnp.where(eye, 0.0, _smooth_cutoff(r, r_on, r_off))
    # Smooth C-neighbor coordination on each atom for Z-dependent Si-C bond order
    z_eff = jnp.sum(jnp.where((~eye) & (sp_j == 0), fc, 0.0), axis=1)
    z_si_pair = jnp.where(sp_i == 1, z_eff[:, None], z_eff[None, :])
    b_ij = jnp.where(is_sic, jnp.exp(-params.sic_gamma_bo * (z_si_pair - 3.0)), 1.0)
    e_pair_mat = fc * _bond_order_morse_potential(r, r0, de, alpha, b_ij)
    e_pair = 0.5 * jnp.sum(e_pair_mat)

    # 3-body Stillinger-Weber angular term centered on atom i: sum_{j != k}
    # Use upper triangular over (j, k) with j < k via factor 0.5
    u_vec = jnp.where(eye[:, :, None], 0.0, diff / jnp.maximum(r[:, :, None], 1e-12))
    # u_vec[i, j] points j -> i; dot product across neighbors j, k of i
    cos_ijk = jnp.einsum("ijd,ikd->ijk", u_vec, u_vec)  # (N, N, N)
    mask_jk = (~eye[:, :, None]) & (~eye[:, None, :]) & (~jnp.eye(n, dtype=bool)[None, :, :])

    w_si_ang = params.si_c4_angular_scale + (1.0 - params.si_c4_angular_scale) * jax.nn.sigmoid((3.5 - z_eff) / 0.12)
    lam_i = jnp.where(species == 0, params.cc_lambda, params.si_lambda * w_si_ang)[:, None, None]
    cos0_i = jnp.where(species == 0, params.cc_cos0, params.si_cos0)[:, None, None]
    w_ijk = fc[:, :, None] * fc[:, None, :]
    e_3body_all = jnp.where(mask_jk, lam_i * w_ijk * (cos_ijk - cos0_i) ** 2, 0.0)
    e_3body = 0.5 * jnp.sum(e_3body_all)

    return e_pair + e_3body


def build_candidate_neighbors(pos: np.ndarray, r_skin: float = 4.2) -> tuple[np.ndarray, np.ndarray]:
    """Build padded static candidate neighbor indices (N, K) within `r_skin` for fast MD."""
    d = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=-1)
    n = len(pos)
    np.fill_diagonal(d, np.inf)
    adj = [np.where(d[i] <= r_skin)[0] for i in range(n)]
    k_max = max((len(a) for a in adj), default=1)
    nbr_idx = np.zeros((n, k_max), dtype=np.int32)
    nbr_mask = np.zeros((n, k_max), dtype=bool)
    for i, a in enumerate(adj):
        if len(a):
            nbr_idx[i, : len(a)] = a
            nbr_mask[i, : len(a)] = True
    return nbr_idx, nbr_mask


def compute_3d_energy_nbr(
    positions: jax.Array,
    species: jax.Array,
    nbr_idx: jax.Array,
    nbr_mask: jax.Array,
    params: DigitalTwinParams = DigitalTwinParams(),
) -> jax.Array:
    """Neighbor-list equivalent of `compute_3d_energy` in O(N K^2) for fast JAX MD."""
    diff = positions[:, None, :] - positions[nbr_idx]  # (N, K, 3)
    r2 = jnp.sum(diff ** 2, axis=-1)
    r = jnp.sqrt(jnp.where(nbr_mask, r2, 1.0))

    sp_i = species[:, None]
    sp_j = species[nbr_idx]
    is_cc = (sp_i == 0) & (sp_j == 0)
    is_sic = (sp_i != sp_j)

    r0 = jnp.where(is_cc, params.cc_r0, jnp.where(is_sic, params.sic_r0, params.sisi_r0))
    de = jnp.where(is_cc, params.cc_de, jnp.where(is_sic, params.sic_de, params.sisi_de))
    alpha = jnp.where(is_cc, params.cc_alpha, jnp.where(is_sic, params.sic_alpha, params.sisi_alpha))
    r_on = jnp.where(is_cc, params.cc_r_on, jnp.where(is_sic, params.sic_r_on, params.sisi_r_on))
    r_off = jnp.where(is_cc, params.cc_r_off, jnp.where(is_sic, params.sic_r_off, params.sisi_r_off))

    fc = jnp.where(nbr_mask, _smooth_cutoff(r, r_on, r_off), 0.0)
    z_eff = jnp.sum(jnp.where(nbr_mask & (sp_j == 0), fc, 0.0), axis=1)
    z_si_pair = jnp.where(sp_i == 1, z_eff[:, None], z_eff[nbr_idx])
    b_ij = jnp.where(is_sic, jnp.exp(-params.sic_gamma_bo * (z_si_pair - 3.0)), 1.0)
    e_pair = 0.5 * jnp.sum(fc * _bond_order_morse_potential(r, r0, de, alpha, b_ij))

    u_vec = jnp.where(nbr_mask[:, :, None], diff / jnp.maximum(r[:, :, None], 1e-12), 0.0)
    cos_ijk = jnp.einsum("ijd,ikd->ijk", u_vec, u_vec)  # (N, K, K)
    k_max = nbr_idx.shape[1]
    not_same_nbr = ~jnp.eye(k_max, dtype=bool)[None, :, :]
    mask_jk = nbr_mask[:, :, None] & nbr_mask[:, None, :] & not_same_nbr

    w_si_ang = params.si_c4_angular_scale + (1.0 - params.si_c4_angular_scale) * jax.nn.sigmoid((3.5 - z_eff) / 0.12)
    lam_i = jnp.where(species == 0, params.cc_lambda, params.si_lambda * w_si_ang)[:, None, None]
    cos0_i = jnp.where(species == 0, params.cc_cos0, params.si_cos0)[:, None, None]
    w_ijk = fc[:, :, None] * fc[:, None, :]
    e_3body = 0.5 * jnp.sum(jnp.where(mask_jk, lam_i * w_ijk * (cos_ijk - cos0_i) ** 2, 0.0))

    return e_pair + e_3body


def build_doped_graphene_patch(
    nx_cells: int = 8,
    ny_cells: int = 7,
    a_cc: float = GRAPHENE_CC_A,
    seed: int = 42,
) -> dict[str, Any]:
    """Construct a finite 3D graphene patch containing Si-C3, Si-C4, and edge Si-C2 defects."""
    rng = np.random.default_rng(seed)
    a1 = np.array([np.sqrt(3.0) * a_cc, 0.0, 0.0])
    a2 = np.array([0.5 * np.sqrt(3.0) * a_cc, 1.5 * a_cc, 0.0])
    basis = [np.array([0.0, 0.0, 0.0]), np.array([0.0, a_cc, 0.0])]

    pts = []
    for ix in range(nx_cells):
        for iy in range(ny_cells):
            origin = ix * a1 + iy * a2
            for b in basis:
                pts.append(origin + b)
    pos = np.array(pts, dtype=np.float64)
    pos -= pos.mean(axis=0)
    sp = np.zeros(len(pos), dtype=np.int32)

    # Identify boundary rim atoms (to be gently pinned in MD)
    x_min, x_max = pos[:, 0].min(), pos[:, 0].max()
    y_min, y_max = pos[:, 1].min(), pos[:, 1].max()
    is_pin = (
        (pos[:, 0] < x_min + 1.6)
        | (pos[:, 0] > x_max - 1.6)
        | (pos[:, 1] < y_min + 1.6)
        | (pos[:, 1] > y_max - 1.6)
    )

    # Helper to pick interior C atom nearest target (tx, ty)
    interior_idx = np.where(~is_pin)[0]
    used: set[int] = set()

    def _nearest_free_c(tx: float, ty: float) -> int:
        cands = [i for i in interior_idx if i not in used]
        d = [np.hypot(pos[i, 0] - tx, pos[i, 1] - ty) for i in cands]
        return cands[int(np.argmin(d))]

    # 1) Place 4 isolated Si-C3 sites with slight +-z nudge to break planar saddle symmetry
    si_c3_targets = [(-4.8, -2.5), (4.2, -3.0), (-3.8, 3.0), (-0.5, -3.8)]
    si_c3_indices = []
    for k, (tx, ty) in enumerate(si_c3_targets):
        idx = _nearest_free_c(tx, ty)
        sp[idx] = 1
        pos[idx, 2] = 0.45 if (k % 2 == 0) else -0.45
        si_c3_indices.append(idx)
        # Mark 1st & 2nd shell around this site as used so defects stay isolated
        d_near = np.linalg.norm(pos[:, :2] - pos[idx, :2], axis=1)
        used.update(np.where(d_near < 3.0)[0].tolist())

    # 2) Place 1 Si-C4 divacancy site: remove 1 neighbor C and place Si at midpoint
    c4_center = _nearest_free_c(4.2, 2.2)
    d_c4 = np.linalg.norm(pos[:, :2] - pos[c4_center, :2], axis=1)
    nn_c4 = np.where((d_c4 > 0.5) & (d_c4 < 1.7) & (~is_pin))[0]
    remove_set: set[int] = set()
    if len(nn_c4) > 0:
        partner = int(nn_c4[0])
        mid = 0.5 * (pos[c4_center] + pos[partner])
        pos[c4_center] = mid
        sp[c4_center] = 1
        remove_set.add(partner)
        # Nudge the 4 immediate C neighbors slightly inward so they lie cleanly inside Si-C cutoff
        d_mid = np.linalg.norm(pos[:, :2] - mid[:2], axis=1)
        four_nbrs = np.where((d_mid > 1.0) & (d_mid < 2.2))[0]
        for nb in four_nbrs:
            if nb not in (c4_center, partner):
                pos[nb, :2] = mid[:2] + 0.90 * (pos[nb, :2] - mid[:2])

    # 3) Place a small vacancy hole near (0.2, 0.2) with an edge Si-C2
    hole_seed = _nearest_free_c(0.2, 0.2)
    d_h = np.linalg.norm(pos[:, :2] - pos[hole_seed, :2], axis=1)
    hole_nbrs = np.where((d_h > 0.5) & (d_h < 1.65) & (~is_pin))[0]
    if len(hole_nbrs) >= 2:
        remove_set.add(int(hole_seed))
        remove_set.add(int(hole_nbrs[0]))
        sp[int(hole_nbrs[1])] = 1
        pos[int(hole_nbrs[1]), 2] = 0.20 * rng.choice([-1.0, 1.0])

    keep_mask = np.ones(len(pos), dtype=bool)
    for r_i in remove_set:
        keep_mask[r_i] = False

    pos = pos[keep_mask]
    sp = sp[keep_mask]
    is_pin = is_pin[keep_mask]

    return {
        "positions_A": pos,
        "species": sp,
        "is_pinned": is_pin,
    }


def _relax_and_run_md_jax(
    pos0: np.ndarray,
    species: np.ndarray,
    is_pinned: np.ndarray,
    params: DigitalTwinParams,
    n_relax_steps: int = 350,
    n_equil_steps: int = 400,
    n_frames: int = 50,
    steps_per_frame: int = 60,
    dt_fs: float = 0.5,
    k_pin: float = 4.0,
    seed: int = 123,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Minimize 3D patch and sample 50 Langevin MD frames in JAX."""
    init_jax()
    pos_init = jnp.asarray(pos0, dtype=jnp.float64)
    sp_jax = jnp.asarray(species, dtype=jnp.int32)
    nbr_idx_np, nbr_mask_np = build_candidate_neighbors(pos0, r_skin=4.2)
    nbr_idx = jnp.asarray(nbr_idx_np, dtype=jnp.int32)
    nbr_mask = jnp.asarray(nbr_mask_np, dtype=bool)
    pin_mask = jnp.asarray(is_pinned[:, None], dtype=jnp.float64)
    ref_pin = pos_init

    def pinned_energy(pos: jax.Array) -> jax.Array:
        e_phys = compute_3d_energy_nbr(pos, sp_jax, nbr_idx, nbr_mask, params)
        e_pin = 0.5 * k_pin * jnp.sum(pin_mask * (pos - ref_pin) ** 2)
        return e_phys + e_pin

    val_and_grad = jax.jit(jax.value_and_grad(pinned_energy))

    # Overdamped steepest-descent relaxation (fast & unconditional descent)
    def relax_step(pos: jax.Array, _):
        _, g = val_and_grad(pos)
        step = jnp.clip(-0.008 * g, -0.05, 0.05)
        return pos + step, None

    pos_relaxed, _ = jax.lax.scan(relax_step, pos_init, None, length=n_relax_steps)

    # Underdamped BAOAB-style Langevin MD in atomic units:
    # mass_C = 12 u, mass_Si = 28 u -> convert eV/A / u to A/fs^2 via 0.0096485
    conv = 0.0096485332
    mass = jnp.where(sp_jax == 0, 12.011, 28.085)[:, None]
    kT = KB_EV_PER_K * params.sim_temp_k
    gamma_fs = 0.05  # damping rate (1/fs)
    c1 = jnp.exp(-gamma_fs * dt_fs)
    sigma_v = jnp.sqrt((kT * conv / mass) * (1.0 - c1 ** 2))

    def md_step(carry, key):
        pos, vel = carry
        _, grad = val_and_grad(pos)
        acc = -grad * conv / mass
        vel = vel + 0.5 * dt_fs * acc
        pos = pos + 0.5 * dt_fs * vel
        noise = jax.random.normal(key, shape=pos.shape, dtype=jnp.float64)
        vel = c1 * vel + sigma_v * noise
        pos = pos + 0.5 * dt_fs * vel
        _, grad2 = val_and_grad(pos)
        acc2 = -grad2 * conv / mass
        vel = vel + 0.5 * dt_fs * acc2
        return (pos, vel), None

    md_block = jax.jit(
        lambda carry, keys: jax.lax.scan(md_step, carry, keys)
    )

    key = jax.random.PRNGKey(seed)
    key, k_eq = jax.random.split(key)
    vel0 = jnp.zeros_like(pos_relaxed)
    eq_keys = jax.random.split(k_eq, n_equil_steps)
    (pos_eq, vel_eq), _ = md_block((pos_relaxed, vel0), eq_keys)

    frames_3d = np.empty((n_frames, len(pos0), 3), dtype=np.float64)
    carry = (pos_eq, vel_eq)
    for t in range(n_frames):
        key, k_sub = jax.random.split(key)
        step_keys = jax.random.split(k_sub, steps_per_frame)
        carry, _ = md_block(carry, step_keys)
        frames_3d[t] = np.asarray(carry[0])

    return np.asarray(pos_relaxed), frames_3d, np.asarray(pinned_energy(pos_relaxed))


def generate_digital_twin_benchmark(
    params: DigitalTwinParams = DigitalTwinParams(),
    n_frames: int = 50,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate a 50-frame synthetic STEM benchmark from a known 3D JAX potential."""
    patch = build_doped_graphene_patch(seed=seed)
    pos_relaxed, frames_3d, e_min = _relax_and_run_md_jax(
        patch["positions_A"],
        patch["species"],
        patch["is_pinned"],
        params=params,
        n_frames=n_frames,
        seed=seed + 100,
    )

    species = patch["species"]
    si_idx = np.where(species == 1)[0]
    c_idx = np.where(species == 0)[0]

    # Measure relaxed 3D Si buckling & 3D vs 2D Si-C bond lengths
    buckling_z = []
    sic_3d_lens = []
    sic_2d_lens = []
    for s in si_idx:
        d3 = np.linalg.norm(pos_relaxed[c_idx] - pos_relaxed[s], axis=1)
        nbrs = c_idx[d3 < 2.25]
        if len(nbrs) == 3:
            z_plane = float(np.mean(pos_relaxed[nbrs, 2]))
            buckling_z.append(abs(float(pos_relaxed[s, 2]) - z_plane))
            sic_3d_lens.extend(np.linalg.norm(pos_relaxed[nbrs] - pos_relaxed[s], axis=1).tolist())
            sic_2d_lens.extend(
                np.linalg.norm(pos_relaxed[nbrs, :2] - pos_relaxed[s, :2], axis=1).tolist()
            )

    # Apply realistic STEM observation corruption (3D->2D projection, affine anisotropy, loc noise)
    rng = np.random.default_rng(seed + 999)
    # 1.2% anisotropic scaling along axis 0
    distortion = np.array([[1.0 + 0.5 * params.scan_anisotropy, 0.0], [0.0, 1.0 - 0.5 * params.scan_anisotropy]])
    frames_obs_2d: dict[int, np.ndarray] = {}
    frames_clean_2d: dict[int, np.ndarray] = {}

    for t in range(n_frames):
        xy_clean = frames_3d[t, :, :2].copy()
        frames_clean_2d[t] = np.column_stack([xy_clean, species])

        xy_obs = xy_clean @ distortion.T + rng.normal(0.0, params.sigma_loc_A, size=xy_clean.shape)
        # Optional dropout of a small fraction of C atoms directly adjacent to Si
        keep = np.ones(len(species), dtype=bool)
        if params.c_dropout_near_si > 0:
            for s in si_idx:
                d2 = np.linalg.norm(xy_clean[c_idx] - xy_clean[s], axis=1)
                near_c = c_idx[d2 < 2.1]
                for ci in near_c:
                    if rng.random() < params.c_dropout_near_si:
                        keep[ci] = False
        frames_obs_2d[t] = np.column_stack([xy_obs[keep], species[keep]])

    # Ground-truth analytical curves on r = 1.0..3.5 A
    r_grid = np.linspace(1.0, 3.5, 251)
    u_sic_true = np.asarray(
        _bond_order_morse_potential(jnp.asarray(r_grid), params.sic_r0, params.sic_de, params.sic_alpha, 1.0)
    )
    f_sic_true = np.asarray(
        -2.0
        * params.sic_de
        * params.sic_alpha
        * (1.0 - np.exp(-params.sic_alpha * (r_grid - params.sic_r0)))
        * np.exp(-params.sic_alpha * (r_grid - params.sic_r0))
    )
    u_cc_true = np.asarray(
        _bond_order_morse_potential(jnp.asarray(r_grid), params.cc_r0, params.cc_de, params.cc_alpha, 1.0)
    )
    f_cc_true = np.asarray(
        -2.0
        * params.cc_de
        * params.cc_alpha
        * (1.0 - np.exp(-params.cc_alpha * (r_grid - params.cc_r0)))
        * np.exp(-params.cc_alpha * (r_grid - params.cc_r0))
    )

    truth_summary = {
        "params": params.to_dict(),
        "n_atoms": len(species),
        "n_c": int(np.sum(species == 0)),
        "n_si": int(np.sum(species == 1)),
        "n_frames": n_frames,
        "relaxed_energy_eV": float(e_min),
        "si_c3_buckling_z_A": buckling_z,
        "si_c3_buckling_z_mean_A": float(np.mean(buckling_z)) if buckling_z else 0.0,
        "si_c3_3d_bond_mean_A": float(np.mean(sic_3d_lens)) if sic_3d_lens else float("nan"),
        "si_c3_2d_proj_bond_mean_A": float(np.mean(sic_2d_lens)) if sic_2d_lens else float("nan"),
        "finite_check_ok": bool(np.all(np.isfinite(frames_3d))),
    }

    return {
        "truth": truth_summary,
        "pos_relaxed_3d": pos_relaxed,
        "species": species,
        "is_pinned": patch["is_pinned"],
        "frames_3d": frames_3d,
        "frames_clean_2d": frames_clean_2d,
        "frames_obs_2d": frames_obs_2d,
        "r_grid_A": r_grid,
        "u_sic_true_eV": u_sic_true,
        "f_sic_true_eV_A": f_sic_true,
        "u_cc_true_eV": u_cc_true,
        "f_cc_true_eV_A": f_cc_true,
    }
