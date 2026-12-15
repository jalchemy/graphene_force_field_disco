"""Erhart-Albe (2005) SiC-II analytical Tersoff bond-order potential in JAX x64."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from gffd.compute import init_jax
from gffd.methods.base import DEFAULT_R_GRID

# Erhart & Albe (2005), Phys. Rev. B 71, 035211, Table II (SiC-II parameterization)
# Pair index mapping for species pair (0=C, 1=Si): pair_type = sp_i + sp_j -> 0: C-C, 1: Si-C, 2: Si-Si
_EA_D0_NP = np.array([6.0, 4.36, 3.24], dtype=np.float64)
_EA_R0_NP = np.array([1.4276, 1.7900, 2.2320], dtype=np.float64)
_EA_S_NP = np.array([2.167, 1.847, 1.842], dtype=np.float64)
_EA_BETA_NP = np.array([2.0099, 1.6991, 1.4761], dtype=np.float64)
_EA_GAMMA_NP = np.array([0.11233, 0.011877, 0.114354], dtype=np.float64)
_EA_C_NP = np.array([181.910, 273987.0, 2.00494], dtype=np.float64)
_EA_D_NP = np.array([6.28433, 180.314, 0.81472], dtype=np.float64)
_EA_H_NP = np.array([-0.5556, -0.6800, -0.2590], dtype=np.float64)
_EA_RCUT_NP = np.array([1.85, 2.40, 2.82], dtype=np.float64)
_EA_DCUT_NP = np.array([0.15, 0.20, 0.14], dtype=np.float64)


def _cutoff_fc(r: jax.Array, r_cut: jax.Array, d_cut: jax.Array) -> jax.Array:
    """Erhart-Albe C^1 cutoff function."""
    r_lo = r_cut - d_cut
    r_hi = r_cut + d_cut
    mid = 0.5 - 0.5 * jnp.sin(0.5 * jnp.pi * (r - r_cut) / d_cut)
    return jnp.where(r <= r_lo, 1.0, jnp.where(r >= r_hi, 0.0, mid))


def _cutoff_fc_np(r: np.ndarray, r_cut: float, d_cut: float) -> np.ndarray:
    r_lo, r_hi = r_cut - d_cut, r_cut + d_cut
    mid = 0.5 - 0.5 * np.sin(0.5 * np.pi * (r - r_cut) / d_cut)
    return np.where(r <= r_lo, 1.0, np.where(r >= r_hi, 0.0, mid))


def compute_erhart_albe_energy(
    positions: jax.Array,
    species: jax.Array,
) -> jax.Array:
    """Compute E(3)-invariant total energy (eV) under Erhart-Albe (2005) SiC-II Tersoff.

    Args:
        positions: (N, 3) Cartesian coordinates in Angstroms.
        species: (N,) integer array (0 = C, 1 = Si).
    """
    init_jax()
    d0_t = jnp.asarray(_EA_D0_NP, dtype=jnp.float64)
    r0_t = jnp.asarray(_EA_R0_NP, dtype=jnp.float64)
    s_t = jnp.asarray(_EA_S_NP, dtype=jnp.float64)
    beta_t = jnp.asarray(_EA_BETA_NP, dtype=jnp.float64)
    gamma_t = jnp.asarray(_EA_GAMMA_NP, dtype=jnp.float64)
    c_t = jnp.asarray(_EA_C_NP, dtype=jnp.float64)
    d_t = jnp.asarray(_EA_D_NP, dtype=jnp.float64)
    h_t = jnp.asarray(_EA_H_NP, dtype=jnp.float64)
    rc_t = jnp.asarray(_EA_RCUT_NP, dtype=jnp.float64)
    dc_t = jnp.asarray(_EA_DCUT_NP, dtype=jnp.float64)

    n = positions.shape[0]
    diff = positions[:, None, :] - positions[None, :, :]  # i - j
    r2 = jnp.sum(diff ** 2, axis=-1)
    eye = jnp.eye(n, dtype=bool)
    r = jnp.sqrt(jnp.where(eye, 1.0, r2))

    ptype = species[:, None] + species[None, :]  # 0: C-C, 1: Si-C, 2: Si-Si
    d0 = d0_t[ptype]
    r0 = r0_t[ptype]
    s_par = s_t[ptype]
    beta = beta_t[ptype]
    gamma = gamma_t[ptype]
    c_par = c_t[ptype]
    d_par = d_t[ptype]
    h_par = h_t[ptype]
    rc = rc_t[ptype]
    dc = dc_t[ptype]

    fc = jnp.where(eye, 0.0, _cutoff_fc(r, rc, dc))
    f_r = (d0 / (s_par - 1.0)) * jnp.exp(-beta * jnp.sqrt(2.0 * s_par) * (r - r0))
    f_a = ((s_par * d0) / (s_par - 1.0)) * jnp.exp(-beta * jnp.sqrt(2.0 / s_par) * (r - r0))

    u_vec = jnp.where(eye[:, :, None], 0.0, (-diff) / jnp.maximum(r[:, :, None], 1e-12))
    cos_ijk = jnp.einsum("ijd,ikd->ijk", u_vec, u_vec)

    g_ang_ij_k = gamma[:, :, None] * (
        1.0
        + (c_par[:, :, None] ** 2) / (d_par[:, :, None] ** 2)
        - (c_par[:, :, None] ** 2) / ((d_par[:, :, None] ** 2) + (h_par[:, :, None] - cos_ijk) ** 2)
    )
    idx = jnp.arange(n)
    mask_k = (idx[None, None, :] != idx[:, None, None]) & (idx[None, None, :] != idx[None, :, None])
    mask_k = mask_k & (~eye[:, :, None])

    fc_ik = fc[:, None, :]
    chi_ij = jnp.sum(jnp.where(mask_k, fc_ik * g_ang_ij_k, 0.0), axis=-1)
    b_ij = (1.0 + jnp.maximum(chi_ij, 0.0)) ** (-0.5)

    v_ij = 0.5 * fc * (f_r - b_ij * f_a)
    return jnp.sum(v_ij)


def relax_erhart_albe(
    pos0: np.ndarray,
    species: np.ndarray,
    is_pinned: np.ndarray | None = None,
    pin_k: float = 5.0,
    n_steps: int = 450,
    step_size: float = 0.008,
) -> tuple[np.ndarray, float]:
    """Relax a 3D atomic patch under Erhart-Albe Tersoff via JAX gradient descent."""
    init_jax()
    pos0_j = jnp.asarray(pos0, dtype=jnp.float64)
    sp_j = jnp.asarray(species, dtype=jnp.int32)
    pin_w = (
        jnp.asarray(is_pinned[:, None], dtype=jnp.float64)
        if is_pinned is not None
        else jnp.zeros((len(pos0), 1), dtype=jnp.float64)
    )

    def tot_energy(pos: jax.Array) -> jax.Array:
        e_phys = compute_erhart_albe_energy(pos, sp_j)
        e_pin = 0.5 * pin_k * jnp.sum(pin_w * (pos - pos0_j) ** 2)
        return e_phys + e_pin

    val_grad = jax.jit(jax.value_and_grad(tot_energy))

    def body(pos: jax.Array, _: None):
        _, g = val_grad(pos)
        pos_next = pos + jnp.clip(-step_size * g, -0.04, 0.04)
        return pos_next, None

    pos_rel, _ = jax.lax.scan(body, pos0_j, None, length=n_steps)
    e_fin, _ = val_grad(pos_rel)
    return np.asarray(pos_rel, dtype=np.float64).copy(), float(e_fin)


def build_sic3_and_sic4_patch(a_cc: float = 1.454) -> dict[str, Any]:
    """Construct a ~100-atom graphene patch containing isolated buckled Si-C3 and planar Si-C4."""
    a = float(a_cc)
    a1 = np.array([np.sqrt(3.0) * a, 0.0, 0.0])
    a2 = np.array([0.5 * np.sqrt(3.0) * a, 1.5 * a, 0.0])
    pts = [ix * a1 + iy * a2 + np.array([0.0, b, 0.0]) for ix in range(7) for iy in range(7) for b in (0.0, a)]
    pos = np.array(pts, dtype=np.float64)
    pos -= pos.mean(axis=0)
    r_c = np.linalg.norm(pos[:, :2], axis=1)
    keep_patch = r_c <= 8.8 * (a / 1.42)
    pos = pos[keep_patch]
    sp = np.zeros(len(pos), dtype=np.int32)
    is_pin = np.linalg.norm(pos[:, :2], axis=1) > 7.4 * (a / 1.42)

    def _nearest(tx: float, ty: float, excl: tuple[int, ...] = ()) -> int:
        cands = [i for i in range(len(pos)) if not is_pin[i] and i not in excl]
        return cands[int(np.argmin([np.hypot(pos[i, 0] - tx, pos[i, 1] - ty) for i in cands]))]

    # Substitutional Si-C3 (slight z seed breaks symmetry; Si-C4 stays strictly z=0)
    si3 = _nearest(-2.6, -0.8)
    sp[si3] = 1
    pos[si3, 2] = 0.55

    # Divacancy Si-C4 (planar)
    c4a = _nearest(2.8, 0.6, excl=(si3,))
    d_a = np.linalg.norm(pos[:, :2] - pos[c4a, :2], axis=1)
    c4b = int(np.where((d_a > 0.5) & (d_a < 1.65 * (a / 1.42)) & (~is_pin))[0][0])
    mid = 0.5 * (pos[c4a] + pos[c4b])
    pos[c4a] = mid
    sp[c4a] = 1
    d_mid = np.linalg.norm(pos[:, :2] - mid[:2], axis=1)
    for nb in np.where((d_mid > 1.0) & (d_mid < 2.25))[0]:
        if nb not in (c4a, c4b):
            pos[nb, :2] = mid[:2] + 0.88 * (pos[nb, :2] - mid[:2])

    keep = np.ones(len(pos), dtype=bool)
    keep[c4b] = False
    pos = pos[keep]
    sp = sp[keep]
    is_pin = is_pin[keep]
    si_idxs = np.where(sp == 1)[0]
    return {"pos0": pos, "species": sp, "is_pinned": is_pin, "si_indices": si_idxs}


def _bond_order_pair_curve(r: np.ndarray, b_eff: float) -> np.ndarray:
    """Analytical Si-C Erhart-Albe effective pair curve fC(r) * [fR(r) - b_eff * fA(r)]."""
    idx = 1  # Si-C
    d0 = _EA_D0_NP[idx]
    r0 = _EA_R0_NP[idx]
    s_p = _EA_S_NP[idx]
    beta = _EA_BETA_NP[idx]
    rc, dc = _EA_RCUT_NP[idx], _EA_DCUT_NP[idx]

    fc = _cutoff_fc_np(r, rc, dc)
    f_r = (d0 / (s_p - 1.0)) * np.exp(-beta * np.sqrt(2.0 * s_p) * (r - r0))
    f_a = ((s_p * d0) / (s_p - 1.0)) * np.exp(-beta * np.sqrt(2.0 / s_p) * (r - r0))
    return fc * (f_r - b_eff * f_a)


def compute_erhart_albe_sic_curves(r_grid: np.ndarray | None = None) -> dict[str, Any]:
    """Compute effective Z=3 Erhart-Albe Si-C bond-order U(r)/F(r) plus relaxed patch benchmarks."""
    init_jax()
    r = DEFAULT_R_GRID.copy() if r_grid is None else np.asarray(r_grid, dtype=np.float64)

    # 1. Relax lattice-matched graphene patch containing Si-C3 & Si-C4
    patch = build_sic3_and_sic4_patch(a_cc=1.468)
    pos_rel, _ = relax_erhart_albe(patch["pos0"], patch["species"], patch["is_pinned"], n_steps=600)
    sp = patch["species"]

    d_mat = np.linalg.norm(pos_rel[:, None, :] - pos_rel[None, :, :], axis=-1)
    r3_bonds, r4_bonds = [], []
    z_sic3, z_sic4 = 0.0, 0.0
    ang_sic3 = []

    for si in np.where(sp == 1)[0]:
        nbrs = np.where((sp == 0) & (d_mat[si] > 0.5) & (d_mat[si] < 2.25))[0]
        if len(nbrs) == 3:
            r3_bonds = d_mat[si, nbrs].tolist()
            z_sic3 = float(abs(pos_rel[si, 2] - np.mean(pos_rel[nbrs, 2])))
            vecs = pos_rel[nbrs] - pos_rel[si][None, :]
            vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
            for i in range(3):
                for j in range(i + 1, 3):
                    ang_sic3.append(float(np.degrees(np.arccos(np.clip(np.dot(vecs[i], vecs[j]), -1.0, 1.0)))))
        elif len(nbrs) == 4:
            r4_bonds = d_mat[si, nbrs].tolist()
            z_sic4 = float(abs(pos_rel[si, 2] - np.mean(pos_rel[nbrs, 2])))

    cc_dists = []
    for ci in np.where((sp == 0) & (~patch["is_pinned"]))[0]:
        if np.min(d_mat[ci, sp == 1]) < 3.0:
            continue
        nbrs_c = d_mat[ci, (sp == 0) & (d_mat[ci] > 0.5) & (d_mat[ci] < 1.7)]
        cc_dists.extend(nbrs_c.tolist())
    r0_cc_ea = float(np.median(cc_dists)) if cc_dists else 1.454

    # 2. Analytical Z=3 Si-C3 bond-order parameter b_eff = 0.5*(b_Si->C + b_C->Si) at relaxed Si-C3 angles
    theta_3d = np.mean(ang_sic3) if ang_sic3 else 108.0
    cos_si = float(np.cos(np.radians(theta_3d)))
    g_si = _EA_GAMMA_NP[1] * (
        1.0 + (_EA_C_NP[1] / _EA_D_NP[1]) ** 2 - (_EA_C_NP[1] ** 2) / (_EA_D_NP[1] ** 2 + (_EA_H_NP[1] - cos_si) ** 2)
    )
    chi_sic = 2.0 * g_si
    b_sic = float((1.0 + chi_sic) ** (-0.5))

    cos_c = -0.5  # C neighbor has 2 C + 1 Si at ~120 deg
    g_c = _EA_GAMMA_NP[1] * (
        1.0 + (_EA_C_NP[1] / _EA_D_NP[1]) ** 2 - (_EA_C_NP[1] ** 2) / (_EA_D_NP[1] ** 2 + (_EA_H_NP[1] - cos_c) ** 2)
    )
    chi_csi = 2.0 * g_c
    b_csi = float((1.0 + chi_csi) ** (-0.5))
    b_eff = 0.5 * (b_sic + b_csi)

    u_sic = _bond_order_pair_curve(r, b_eff=b_eff)
    f_sic = -np.gradient(u_sic, float(r[1] - r[0]))

    well = (r >= 1.50) & (r <= 2.15)
    idx_min = int(np.argmin(u_sic[well]))
    r0_bo = float(r[well][idx_min])
    near = np.abs(r - r0_bo) <= 0.12
    coef = np.polyfit(r[near] - r0_bo, u_sic[near], deg=2)
    k_eff_sic3 = float(2.0 * coef[0])

    well_f = (r >= r0_bo) & (r <= 2.22)
    return {
        "r_grid_A": r,
        "u_sic_eV": u_sic,
        "f_sic_eV_A": f_sic,
        "b_eff_sic3": b_eff,
        "r0_cc_A": r0_cc_ea,
        "r0_sic3_3d_A": float(np.mean(r3_bonds)) if r3_bonds else r0_bo,
        "r0_sic3_bond_order_A": r0_bo,
        "z_sic3_A": z_sic3,
        "ang_sic3_deg": float(theta_3d),
        "r0_sic4_A": float(np.mean(r4_bonds)) if r4_bonds else 1.85,
        "z_sic4_A": z_sic4,
        "k_sic3_effective_eV_A2": k_eff_sic3,
        "de_effective_eV": float(-np.min(u_sic)),
        "fmax_sic_eV_A": float(np.max(-f_sic[well_f])) if np.any(well_f) else float(np.max(-f_sic[r >= r0_bo])),
    }
