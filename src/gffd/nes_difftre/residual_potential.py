"""C1: Zero-initialized E(3)-invariant C^1 many-body residual over Erhart-Albe SiC-II."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from gffd.compute import init_jax
from gffd.methods.base import DEFAULT_R_GRID
from gffd.tersoff_ea import (
    _EA_BETA_NP,
    _EA_C_NP,
    _EA_D0_NP,
    _EA_D_NP,
    _EA_DCUT_NP,
    _EA_GAMMA_NP,
    _EA_H_NP,
    _EA_R0_NP,
    _EA_RCUT_NP,
    _EA_S_NP,
    _cutoff_fc,
    _cutoff_fc_np,
)

# Basis hyperparameter constants (fixed, E(3)-invariant, C^1 smooth)
_CC_BULK_CENTERS = np.array([1.35, 1.48, 1.65], dtype=np.float64)
_CC_BULK_SIGMA = 0.16

_CC_DEFECT_CENTERS = np.array([1.38, 1.50, 1.66], dtype=np.float64)
_CC_DEFECT_SIGMA = 0.15

_SIC_BASE_CENTERS = np.array([1.50, 1.66, 1.82, 2.02, 2.25], dtype=np.float64)
_SIC_BASE_SIGMA = 0.17

_SIC_BOLIN_CENTERS = np.array([1.55, 1.72, 1.92, 2.15], dtype=np.float64)
_SIC_BOLIN_SIGMA = 0.18

_SIC_BOQUAD_CENTERS = np.array([1.60, 1.80, 2.05], dtype=np.float64)
_SIC_BOQUAD_SIGMA = 0.20

_SISI_CENTERS = np.array([2.05, 2.35, 2.65], dtype=np.float64)
_SISI_SIGMA = 0.22

PARAM_NAMES: tuple[str, ...] = (
    # 0..3: Pristine / bulk C-C
    "cc_bulk_rbf_1p35",
    "cc_bulk_rbf_1p48",
    "cc_bulk_rbf_1p65",
    "cc_bulk_ang_sp2",
    # 4..6: Defect-adjacent C-C near Si
    "cc_near_si_rbf_1p38",
    "cc_near_si_rbf_1p50",
    "cc_near_si_rbf_1p66",
    # 7..9: Si-C4 coupled defect-ring C-C softening
    "cc_sic4_ring_rbf_1p38",
    "cc_sic4_ring_rbf_1p50",
    "cc_sic4_ring_rbf_1p66",
    # 10..14: Si-C base (Z=3) radial RBFs
    "sic_base_rbf_1p50",
    "sic_base_rbf_1p66",
    "sic_base_rbf_1p82",
    "sic_base_rbf_2p02",
    "sic_base_rbf_2p25",
    # 15..18: Si-C linear bond-order (Z - 3)
    "sic_bo_lin_rbf_1p55",
    "sic_bo_lin_rbf_1p72",
    "sic_bo_lin_rbf_1p92",
    "sic_bo_lin_rbf_2p15",
    # 19..21: Si-C quadratic bond-order (Z - 3)^2
    "sic_bo_quad_rbf_1p60",
    "sic_bo_quad_rbf_1p80",
    "sic_bo_quad_rbf_2p05",
    # 22..25: C-Si-C 3-body angular terms (including planarity-screened umbrella barrier)
    "ang_csc_lin",
    "ang_csc_quad",
    "ang_csc_planar_z4",
    "ang_csc_umbrella_barrier",
    # 26: Si-C-C 3-body angular term centered on C
    "ang_scc_sp2",
    # 27..29: Si-Si core radial RBFs
    "sisi_rbf_2p05",
    "sisi_rbf_2p35",
    "sisi_rbf_2p65",
)

N_RESIDUAL_PARAMS: int = len(PARAM_NAMES)

PARAM_GROUPS: dict[str, slice] = {
    "cc_bulk": slice(0, 4),
    "cc_near_si": slice(4, 7),
    "cc_sic4_ring": slice(7, 10),
    "sic_base": slice(10, 15),
    "sic_bo_lin": slice(15, 19),
    "sic_bo_quad": slice(19, 22),
    "ang_csc": slice(22, 26),
    "ang_scc": slice(26, 27),
    "sisi": slice(27, 30),
}


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class ErhartAlbeResidualParams:
    """Compact 30-parameter residual over frozen Erhart-Albe SiC-II Tersoff."""

    theta: jax.Array

    @classmethod
    def zero(cls) -> ErhartAlbeResidualParams:
        """Return exact zero-residual initialization (U_theta == U_EA)."""
        init_jax()
        return cls(theta=jnp.zeros((N_RESIDUAL_PARAMS,), dtype=jnp.float64))

    @classmethod
    def from_array(cls, arr: np.ndarray | jax.Array) -> ErhartAlbeResidualParams:
        vec = jnp.asarray(arr, dtype=jnp.float64).reshape((N_RESIDUAL_PARAMS,))
        return cls(theta=vec)

    def to_dict(self) -> dict[str, float]:
        arr = np.asarray(self.theta, dtype=np.float64)
        return {name: float(val) for name, val in zip(PARAM_NAMES, arr, strict=True)}

    @classmethod
    def from_dict(cls, d: dict[str, float]) -> ErhartAlbeResidualParams:
        arr = np.array([float(d.get(name, 0.0)) for name in PARAM_NAMES], dtype=np.float64)
        return cls.from_array(arr)

    def tree_flatten(self):
        return ((self.theta,), None)

    @classmethod
    def tree_unflatten(cls, aux_data: Any, children: tuple[jax.Array, ...]) -> ErhartAlbeResidualParams:
        return cls(theta=children[0])


def build_padded_neighbor_list(
    pos: np.ndarray,
    atom_mask: np.ndarray | None = None,
    r_skin: float = 3.10,
    k_max: int = 16,
    box: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build fixed-shape (N, K_max) candidate neighbor indices with optional orthogonal PBC."""
    pos_arr = np.asarray(pos, dtype=np.float64)
    n = len(pos_arr)
    if atom_mask is None:
        mask_a = np.ones(n, dtype=bool)
    else:
        mask_a = np.asarray(atom_mask, dtype=bool)

    diff = pos_arr[:, None, :] - pos_arr[None, :, :]
    if box is not None:
        box_arr = np.asarray(box, dtype=np.float64).reshape((1, 1, 3))
        diff = diff - box_arr * np.round(diff / box_arr)
    d = np.linalg.norm(diff, axis=-1)
    np.fill_diagonal(d, np.inf)
    invalid = ~(mask_a[:, None] & mask_a[None, :])
    d[invalid] = np.inf

    nbr_idx = np.zeros((n, k_max), dtype=np.int32)
    nbr_mask = np.zeros((n, k_max), dtype=bool)
    for i in range(n):
        if not mask_a[i]:
            continue
        nbrs = np.where(d[i] <= r_skin)[0]
        if len(nbrs) > k_max:
            order = np.argsort(d[i, nbrs])[:k_max]
            nbrs = nbrs[order]
        m = len(nbrs)
        if m > 0:
            nbr_idx[i, :m] = nbrs
            nbr_mask[i, :m] = True
    return nbr_idx, nbr_mask


def _rbf_gaussian(r: jax.Array, centers: np.ndarray, sigma: float) -> jax.Array:
    c = jnp.asarray(centers, dtype=jnp.float64)
    return jnp.exp(-0.5 * ((r[..., None] - c) / sigma) ** 2)


def _compute_ea_and_basis_dense(
    positions: jax.Array,
    species: jax.Array,
    atom_mask: jax.Array | None = None,
    box: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Compute (E_EA, phi_30) via dense O(N^3) contraction (exact reference)."""
    n = positions.shape[0]
    a_mask = jnp.ones((n,), dtype=bool) if atom_mask is None else jnp.asarray(atom_mask, dtype=bool)

    diff = positions[:, None, :] - positions[None, :, :]
    if box is not None:
        b = jnp.asarray(box, dtype=jnp.float64).reshape((1, 1, 3))
        diff = diff - b * jnp.round(diff / b)

    eye = jnp.eye(n, dtype=bool)
    pair_ok = (~eye) & a_mask[:, None] & a_mask[None, :]
    r2 = jnp.sum(diff ** 2, axis=-1)
    r = jnp.sqrt(jnp.where(pair_ok, jnp.maximum(r2, 1e-16), 1.0))

    sp_i = species[:, None]
    sp_j = species[None, :]
    ptype = sp_i + sp_j  # 0: C-C, 1: Si-C, 2: Si-Si

    d0 = jnp.asarray(_EA_D0_NP, dtype=jnp.float64)[ptype]
    r0 = jnp.asarray(_EA_R0_NP, dtype=jnp.float64)[ptype]
    s_par = jnp.asarray(_EA_S_NP, dtype=jnp.float64)[ptype]
    beta = jnp.asarray(_EA_BETA_NP, dtype=jnp.float64)[ptype]
    gamma = jnp.asarray(_EA_GAMMA_NP, dtype=jnp.float64)[ptype]
    c_par = jnp.asarray(_EA_C_NP, dtype=jnp.float64)[ptype]
    d_par = jnp.asarray(_EA_D_NP, dtype=jnp.float64)[ptype]
    h_par = jnp.asarray(_EA_H_NP, dtype=jnp.float64)[ptype]
    rc = jnp.asarray(_EA_RCUT_NP, dtype=jnp.float64)[ptype]
    dc = jnp.asarray(_EA_DCUT_NP, dtype=jnp.float64)[ptype]

    fc = jnp.where(pair_ok, _cutoff_fc(r, rc, dc), 0.0)
    f_r = (d0 / (s_par - 1.0)) * jnp.exp(-beta * jnp.sqrt(2.0 * s_par) * (r - r0))
    f_a = ((s_par * d0) / (s_par - 1.0)) * jnp.exp(-beta * jnp.sqrt(2.0 / s_par) * (r - r0))

    u_vec = jnp.where(pair_ok[:, :, None], (-diff) / jnp.maximum(r[:, :, None], 1e-12), 0.0)
    cos_ijk = jnp.einsum("ijd,ikd->ijk", u_vec, u_vec)

    g_ang = gamma[:, :, None] * (
        1.0
        + (c_par[:, :, None] ** 2) / (d_par[:, :, None] ** 2)
        - (c_par[:, :, None] ** 2) / ((d_par[:, :, None] ** 2) + (h_par[:, :, None] - cos_ijk) ** 2)
    )
    not_same_jk = ~jnp.eye(n, dtype=bool)[None, :, :]
    mask_k = pair_ok[:, :, None] & pair_ok[:, None, :] & not_same_jk
    chi_ij = jnp.sum(jnp.where(mask_k, fc[:, None, :] * g_ang, 0.0), axis=-1)
    b_ij = (1.0 + jnp.maximum(chi_ij, 0.0)) ** (-0.5)
    e_ea = 0.5 * jnp.sum(fc * (f_r - b_ij * f_a))

    # --- 30 E(3)-invariant C^1 residual basis functions ---
    is_cc = pair_ok & (sp_i == 0) & (sp_j == 0)
    is_sic = pair_ok & (sp_i != sp_j)
    is_sisi = pair_ok & (sp_i == 1) & (sp_j == 1)

    fc_cc = jnp.where(pair_ok, _cutoff_fc(r, _EA_RCUT_NP[0], _EA_DCUT_NP[0]), 0.0)
    fc_sic = jnp.where(pair_ok, _cutoff_fc(r, _EA_RCUT_NP[1], _EA_DCUT_NP[1]), 0.0)
    fc_sisi = jnp.where(pair_ok, _cutoff_fc(r, _EA_RCUT_NP[2], _EA_DCUT_NP[2]), 0.0)

    # Smooth 1st-shell C coordination and Si proximity weights
    z_c = jnp.sum(jnp.where(pair_ok & (sp_j == 0), fc_sic, 0.0), axis=1)
    n_si_nbr = jnp.sum(jnp.where(pair_ok & (sp_j == 1), fc_sic, 0.0), axis=1)
    w_si_i = 1.0 - jnp.exp(-2.5 * n_si_nbr)
    w_cc_near_si = 1.0 - (1.0 - w_si_i[:, None]) * (1.0 - w_si_i[None, :])

    z_si_shift_num = jnp.sum(jnp.where(pair_ok & (sp_j == 1), fc_sic * (z_c[None, :] - 3.0), 0.0), axis=1)
    z_bar_si_nbr = z_si_shift_num / (n_si_nbr + 0.1)
    z_cc_shift = 0.5 * (z_bar_si_nbr[:, None] + z_bar_si_nbr[None, :])

    # 0..2: Bulk C-C radial RBFs
    w_cc = jnp.where(is_cc, fc_cc, 0.0)
    phi_cc_bulk = 0.5 * jnp.sum(
        w_cc[:, :, None] * _rbf_gaussian(r, _CC_BULK_CENTERS, _CC_BULK_SIGMA),
        axis=(0, 1),
    )

    # 3: Bulk C-C-C angular
    is_ccc_ijk = (sp_i[:, None] == 0) & (sp_j[:, :, None] == 0) & (sp_k_mask := (sp_j[None, :, :] == 0))
    # Broadcast sp_k properly: shape (N, N, N)
    del is_ccc_ijk, sp_k_mask
    sp_j3 = sp_j[:, :, None]
    sp_k3 = species[None, None, :]
    sp_i3 = species[:, None, None]
    is_ccc = mask_k & (sp_i3 == 0) & (sp_j3 == 0) & (sp_k3 == 0)
    w_ijk_cc = fc_cc[:, :, None] * fc_cc[:, None, :]
    phi_cc_ang = 0.5 * jnp.sum(jnp.where(is_ccc, w_ijk_cc * (cos_ijk + 0.5) ** 2, 0.0))

    # 4..6: Defect-adjacent C-C near Si
    w_cc_ns = w_cc * w_cc_near_si
    phi_cc_ns = 0.5 * jnp.sum(
        w_cc_ns[:, :, None] * _rbf_gaussian(r, _CC_DEFECT_CENTERS, _CC_DEFECT_SIGMA),
        axis=(0, 1),
    )

    # 7..9: Si-C4 coupled defect-ring C-C
    w_cc_c4 = w_cc_ns * z_cc_shift
    phi_cc_c4 = 0.5 * jnp.sum(
        w_cc_c4[:, :, None] * _rbf_gaussian(r, _CC_DEFECT_CENTERS, _CC_DEFECT_SIGMA),
        axis=(0, 1),
    )

    # 10..21: Si-C radial (base, linear Z-3, quadratic (Z-3)^2)
    w_sic = jnp.where(is_sic, fc_sic, 0.0)
    z_si_pair = jnp.where(sp_i == 1, z_c[:, None], z_c[None, :])
    dz_sic = z_si_pair - 3.0
    phi_sic_base = 0.5 * jnp.sum(
        w_sic[:, :, None] * _rbf_gaussian(r, _SIC_BASE_CENTERS, _SIC_BASE_SIGMA),
        axis=(0, 1),
    )
    phi_sic_lin = 0.5 * jnp.sum(
        (w_sic * dz_sic)[:, :, None] * _rbf_gaussian(r, _SIC_BOLIN_CENTERS, _SIC_BOLIN_SIGMA),
        axis=(0, 1),
    )
    phi_sic_quad = 0.5 * jnp.sum(
        (w_sic * (dz_sic ** 2))[:, :, None] * _rbf_gaussian(r, _SIC_BOQUAD_CENTERS, _SIC_BOQUAD_SIGMA),
        axis=(0, 1),
    )

    # 22..25: C-Si-C 3-body angular terms centered on Si
    is_csc = mask_k & (sp_i3 == 1) & (sp_j3 == 0) & (sp_k3 == 0)
    w_ijk_csc = fc_sic[:, :, None] * fc_sic[:, None, :]
    w_csc_mask = jnp.where(is_csc, w_ijk_csc, 0.0)
    sig_plan = jax.nn.sigmoid((z_c - 3.5) / 0.15)[:, None, None]
    phi_csc_lin = 0.5 * jnp.sum(w_csc_mask * (cos_ijk + 0.39))
    phi_csc_quad = 0.5 * jnp.sum(w_csc_mask * (cos_ijk + 0.39) ** 2)
    phi_csc_z4 = 0.5 * jnp.sum(w_csc_mask * sig_plan * (cos_ijk + 0.5) ** 2)
    phi_csc_umb = 0.5 * jnp.sum(
        w_csc_mask * (1.0 - sig_plan) * jnp.exp(-((cos_ijk + 0.5) ** 2) / 0.04)
    )

    # 26: Si-C-C 3-body angular term centered on C
    is_scc = mask_k & (sp_i3 == 0) & ((sp_j3 + sp_k3) == 1)
    fc_c_nbr = jnp.where(sp_j == 1, fc_sic, fc_cc)
    w_ijk_scc = fc_c_nbr[:, :, None] * fc_c_nbr[:, None, :]
    phi_scc_ang = 0.5 * jnp.sum(jnp.where(is_scc, w_ijk_scc * (cos_ijk + 0.5) ** 2, 0.0))

    # 27..29: Si-Si radial
    w_sisi = jnp.where(is_sisi, fc_sisi, 0.0)
    phi_sisi = 0.5 * jnp.sum(
        w_sisi[:, :, None] * _rbf_gaussian(r, _SISI_CENTERS, _SISI_SIGMA),
        axis=(0, 1),
    )

    phi = jnp.concatenate(
        [
            phi_cc_bulk,
            jnp.array([phi_cc_ang], dtype=jnp.float64),
            phi_cc_ns,
            phi_cc_c4,
            phi_sic_base,
            phi_sic_lin,
            phi_sic_quad,
            jnp.array([phi_csc_lin, phi_csc_quad, phi_csc_z4, phi_csc_umb, phi_scc_ang], dtype=jnp.float64),
            phi_sisi,
        ]
    )
    return e_ea, phi


def compute_ea_residual_basis_energies_nbr(
    positions: jax.Array,
    species: jax.Array,
    nbr_idx: jax.Array,
    nbr_mask: jax.Array,
    atom_mask: jax.Array | None = None,
    box: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Compute (E_EA, phi_30) in O(N K^2) using padded neighbor lists."""
    n, k_max = nbr_idx.shape
    a_mask = jnp.ones((n,), dtype=bool) if atom_mask is None else jnp.asarray(atom_mask, dtype=bool)
    pair_ok = nbr_mask & a_mask[:, None] & a_mask[nbr_idx]

    diff = positions[:, None, :] - positions[nbr_idx]  # (N, K, 3)
    if box is not None:
        b = jnp.asarray(box, dtype=jnp.float64).reshape((1, 1, 3))
        diff = diff - b * jnp.round(diff / b)

    r2 = jnp.sum(diff ** 2, axis=-1)
    r = jnp.sqrt(jnp.where(pair_ok, jnp.maximum(r2, 1e-16), 1.0))

    sp_i = species[:, None]
    sp_j = species[nbr_idx]
    ptype = sp_i + sp_j

    d0 = jnp.asarray(_EA_D0_NP, dtype=jnp.float64)[ptype]
    r0 = jnp.asarray(_EA_R0_NP, dtype=jnp.float64)[ptype]
    s_par = jnp.asarray(_EA_S_NP, dtype=jnp.float64)[ptype]
    beta = jnp.asarray(_EA_BETA_NP, dtype=jnp.float64)[ptype]
    gamma = jnp.asarray(_EA_GAMMA_NP, dtype=jnp.float64)[ptype]
    c_par = jnp.asarray(_EA_C_NP, dtype=jnp.float64)[ptype]
    d_par = jnp.asarray(_EA_D_NP, dtype=jnp.float64)[ptype]
    h_par = jnp.asarray(_EA_H_NP, dtype=jnp.float64)[ptype]
    rc = jnp.asarray(_EA_RCUT_NP, dtype=jnp.float64)[ptype]
    dc = jnp.asarray(_EA_DCUT_NP, dtype=jnp.float64)[ptype]

    fc = jnp.where(pair_ok, _cutoff_fc(r, rc, dc), 0.0)
    f_r = (d0 / (s_par - 1.0)) * jnp.exp(-beta * jnp.sqrt(2.0 * s_par) * (r - r0))
    f_a = ((s_par * d0) / (s_par - 1.0)) * jnp.exp(-beta * jnp.sqrt(2.0 / s_par) * (r - r0))

    u_vec = jnp.where(pair_ok[:, :, None], (-diff) / jnp.maximum(r[:, :, None], 1e-12), 0.0)
    cos_ijk = jnp.einsum("ijd,ikd->ijk", u_vec, u_vec)  # (N, K, K)

    g_ang = gamma[:, :, None] * (
        1.0
        + (c_par[:, :, None] ** 2) / (d_par[:, :, None] ** 2)
        - (c_par[:, :, None] ** 2) / ((d_par[:, :, None] ** 2) + (h_par[:, :, None] - cos_ijk) ** 2)
    )
    not_same_jk = ~jnp.eye(k_max, dtype=bool)[None, :, :]
    mask_k = pair_ok[:, :, None] & pair_ok[:, None, :] & not_same_jk
    chi_ij = jnp.sum(jnp.where(mask_k, fc[:, None, :] * g_ang, 0.0), axis=-1)
    b_ij = (1.0 + jnp.maximum(chi_ij, 0.0)) ** (-0.5)
    e_ea = 0.5 * jnp.sum(fc * (f_r - b_ij * f_a))

    # --- 30 residual basis functions ---
    is_cc = pair_ok & (sp_i == 0) & (sp_j == 0)
    is_sic = pair_ok & (sp_i != sp_j)
    is_sisi = pair_ok & (sp_i == 1) & (sp_j == 1)

    fc_cc = jnp.where(pair_ok, _cutoff_fc(r, _EA_RCUT_NP[0], _EA_DCUT_NP[0]), 0.0)
    fc_sic = jnp.where(pair_ok, _cutoff_fc(r, _EA_RCUT_NP[1], _EA_DCUT_NP[1]), 0.0)
    fc_sisi = jnp.where(pair_ok, _cutoff_fc(r, _EA_RCUT_NP[2], _EA_DCUT_NP[2]), 0.0)

    z_c = jnp.sum(jnp.where(pair_ok & (sp_j == 0), fc_sic, 0.0), axis=1)
    n_si_nbr = jnp.sum(jnp.where(pair_ok & (sp_j == 1), fc_sic, 0.0), axis=1)
    w_si_i = 1.0 - jnp.exp(-2.5 * n_si_nbr)
    w_cc_near_si = 1.0 - (1.0 - w_si_i[:, None]) * (1.0 - w_si_i[nbr_idx])

    z_si_shift_num = jnp.sum(
        jnp.where(pair_ok & (sp_j == 1), fc_sic * (z_c[nbr_idx] - 3.0), 0.0), axis=1
    )
    z_bar_si_nbr = z_si_shift_num / (n_si_nbr + 0.1)
    z_cc_shift = 0.5 * (z_bar_si_nbr[:, None] + z_bar_si_nbr[nbr_idx])

    w_cc = jnp.where(is_cc, fc_cc, 0.0)
    phi_cc_bulk = 0.5 * jnp.sum(
        w_cc[:, :, None] * _rbf_gaussian(r, _CC_BULK_CENTERS, _CC_BULK_SIGMA),
        axis=(0, 1),
    )

    sp_i3 = species[:, None, None]
    sp_j3 = sp_j[:, :, None]
    sp_k3 = sp_j[:, None, :]

    is_ccc = mask_k & (sp_i3 == 0) & (sp_j3 == 0) & (sp_k3 == 0)
    w_ijk_cc = fc_cc[:, :, None] * fc_cc[:, None, :]
    phi_cc_ang = 0.5 * jnp.sum(jnp.where(is_ccc, w_ijk_cc * (cos_ijk + 0.5) ** 2, 0.0))

    w_cc_ns = w_cc * w_cc_near_si
    phi_cc_ns = 0.5 * jnp.sum(
        w_cc_ns[:, :, None] * _rbf_gaussian(r, _CC_DEFECT_CENTERS, _CC_DEFECT_SIGMA),
        axis=(0, 1),
    )

    w_cc_c4 = w_cc_ns * z_cc_shift
    phi_cc_c4 = 0.5 * jnp.sum(
        w_cc_c4[:, :, None] * _rbf_gaussian(r, _CC_DEFECT_CENTERS, _CC_DEFECT_SIGMA),
        axis=(0, 1),
    )

    w_sic = jnp.where(is_sic, fc_sic, 0.0)
    z_si_pair = jnp.where(sp_i == 1, z_c[:, None], z_c[nbr_idx])
    dz_sic = z_si_pair - 3.0
    phi_sic_base = 0.5 * jnp.sum(
        w_sic[:, :, None] * _rbf_gaussian(r, _SIC_BASE_CENTERS, _SIC_BASE_SIGMA),
        axis=(0, 1),
    )
    phi_sic_lin = 0.5 * jnp.sum(
        (w_sic * dz_sic)[:, :, None] * _rbf_gaussian(r, _SIC_BOLIN_CENTERS, _SIC_BOLIN_SIGMA),
        axis=(0, 1),
    )
    phi_sic_quad = 0.5 * jnp.sum(
        (w_sic * (dz_sic ** 2))[:, :, None] * _rbf_gaussian(r, _SIC_BOQUAD_CENTERS, _SIC_BOQUAD_SIGMA),
        axis=(0, 1),
    )

    is_csc = mask_k & (sp_i3 == 1) & (sp_j3 == 0) & (sp_k3 == 0)
    w_ijk_csc = fc_sic[:, :, None] * fc_sic[:, None, :]
    w_csc_mask = jnp.where(is_csc, w_ijk_csc, 0.0)
    sig_plan = jax.nn.sigmoid((z_c - 3.5) / 0.15)[:, None, None]
    phi_csc_lin = 0.5 * jnp.sum(w_csc_mask * (cos_ijk + 0.39))
    phi_csc_quad = 0.5 * jnp.sum(w_csc_mask * (cos_ijk + 0.39) ** 2)
    phi_csc_z4 = 0.5 * jnp.sum(w_csc_mask * sig_plan * (cos_ijk + 0.5) ** 2)
    phi_csc_umb = 0.5 * jnp.sum(
        w_csc_mask * (1.0 - sig_plan) * jnp.exp(-((cos_ijk + 0.5) ** 2) / 0.04)
    )

    is_scc = mask_k & (sp_i3 == 0) & ((sp_j3 + sp_k3) == 1)
    fc_c_nbr = jnp.where(sp_j == 1, fc_sic, fc_cc)
    w_ijk_scc = fc_c_nbr[:, :, None] * fc_c_nbr[:, None, :]
    phi_scc_ang = 0.5 * jnp.sum(jnp.where(is_scc, w_ijk_scc * (cos_ijk + 0.5) ** 2, 0.0))

    w_sisi = jnp.where(is_sisi, fc_sisi, 0.0)
    phi_sisi = 0.5 * jnp.sum(
        w_sisi[:, :, None] * _rbf_gaussian(r, _SISI_CENTERS, _SISI_SIGMA),
        axis=(0, 1),
    )

    phi = jnp.concatenate(
        [
            phi_cc_bulk,
            jnp.array([phi_cc_ang], dtype=jnp.float64),
            phi_cc_ns,
            phi_cc_c4,
            phi_sic_base,
            phi_sic_lin,
            phi_sic_quad,
            jnp.array([phi_csc_lin, phi_csc_quad, phi_csc_z4, phi_csc_umb, phi_scc_ang], dtype=jnp.float64),
            phi_sisi,
        ]
    )
    return e_ea, phi


def compute_erhart_albe_energy_nbr(
    positions: jax.Array,
    species: jax.Array,
    nbr_idx: jax.Array,
    nbr_mask: jax.Array,
    atom_mask: jax.Array | None = None,
    box: jax.Array | None = None,
) -> jax.Array:
    """Neighbor-list Erhart-Albe SiC-II total energy (eV) matching dense evaluation."""
    e_ea, _ = compute_ea_residual_basis_energies_nbr(
        positions, species, nbr_idx, nbr_mask, atom_mask=atom_mask, box=box
    )
    return e_ea


def compute_ea_residual_energy(
    positions: jax.Array,
    species: jax.Array,
    params: ErhartAlbeResidualParams,
    atom_mask: jax.Array | None = None,
    box: jax.Array | None = None,
) -> jax.Array:
    """Compute E(3)-invariant total energy U_theta = U_EA + DeltaU_theta (dense O(N^3))."""
    e_ea, phi = _compute_ea_and_basis_dense(positions, species, atom_mask=atom_mask, box=box)
    return e_ea + jnp.dot(params.theta, phi)


def compute_ea_residual_energy_nbr(
    positions: jax.Array,
    species: jax.Array,
    nbr_idx: jax.Array,
    nbr_mask: jax.Array,
    params: ErhartAlbeResidualParams,
    atom_mask: jax.Array | None = None,
    box: jax.Array | None = None,
) -> jax.Array:
    """Compute E(3)-invariant total energy U_theta = U_EA + DeltaU_theta in O(N K^2)."""
    e_ea, phi = compute_ea_residual_basis_energies_nbr(
        positions, species, nbr_idx, nbr_mask, atom_mask=atom_mask, box=box
    )
    return e_ea + jnp.dot(params.theta, phi)


def compute_residual_regularization(theta: jax.Array) -> jax.Array:
    """Smoothness + hierarchical L2 penalty preventing RBF ringing and null-space drift."""
    l2_core = (
        jnp.sum(theta[PARAM_GROUPS["sic_base"]] ** 2)
        + jnp.sum(theta[PARAM_GROUPS["sic_bo_lin"]] ** 2)
    )
    l2_ring_ang = (
        4.0 * jnp.sum(theta[PARAM_GROUPS["cc_near_si"]] ** 2)
        + 2.0 * jnp.sum(theta[PARAM_GROUPS["cc_sic4_ring"]] ** 2)
        + 2.5 * jnp.sum(theta[PARAM_GROUPS["ang_csc"]] ** 2)
        + 1.5 * jnp.sum(theta[PARAM_GROUPS["sic_bo_quad"]] ** 2)
        + 8.0 * jnp.sum(theta[PARAM_GROUPS["ang_scc"]] ** 2)
        + 8.0 * jnp.sum(theta[PARAM_GROUPS["sisi"]] ** 2)
        + 4.0 * jnp.sum(theta[PARAM_GROUPS["cc_bulk"]] ** 2)
    )
    smooth = jnp.array(0.0, dtype=jnp.float64)
    for sl in (
        slice(0, 3),
        PARAM_GROUPS["cc_near_si"],
        PARAM_GROUPS["cc_sic4_ring"],
        PARAM_GROUPS["sic_base"],
        PARAM_GROUPS["sic_bo_lin"],
        PARAM_GROUPS["sic_bo_quad"],
        PARAM_GROUPS["sisi"],
    ):
        g = theta[sl]
        smooth = smooth + jnp.sum((g[1:] - g[:-1]) ** 2)
    return l2_core + l2_ring_ang + 3.0 * smooth


def _ea_pair_bond_energy(r: np.ndarray, ptype: int, b_eff: float) -> np.ndarray:
    d0 = _EA_D0_NP[ptype]
    r0 = _EA_R0_NP[ptype]
    s_p = _EA_S_NP[ptype]
    beta = _EA_BETA_NP[ptype]
    fc = _cutoff_fc_np(r, _EA_RCUT_NP[ptype], _EA_DCUT_NP[ptype])
    fr = (d0 / (s_p - 1.0)) * np.exp(-beta * np.sqrt(2.0 * s_p) * (r - r0))
    fa = (s_p * d0 / (s_p - 1.0)) * np.exp(-beta * np.sqrt(2.0 / s_p) * (r - r0))
    return fc * (fr - b_eff * fa)


def _ea_b_eff_sic(z_coord: float, theta_deg: float) -> float:
    cos_si = float(np.cos(np.radians(theta_deg)))
    g_si = _EA_GAMMA_NP[1] * (
        1.0
        + (_EA_C_NP[1] / _EA_D_NP[1]) ** 2
        - (_EA_C_NP[1] ** 2) / (_EA_D_NP[1] ** 2 + (_EA_H_NP[1] - cos_si) ** 2)
    )
    chi_si = max(z_coord - 1.0, 0.0) * g_si
    b_si = float((1.0 + chi_si) ** (-0.5))

    cos_c = -0.5
    g_c = _EA_GAMMA_NP[1] * (
        1.0
        + (_EA_C_NP[1] / _EA_D_NP[1]) ** 2
        - (_EA_C_NP[1] ** 2) / (_EA_D_NP[1] ** 2 + (_EA_H_NP[1] - cos_c) ** 2)
    )
    chi_c = 2.0 * g_c
    b_c = float((1.0 + chi_c) ** (-0.5))
    return 0.5 * (b_si + b_c)


def _summarize_1d_curve(r: np.ndarray, u: np.ndarray, r_lo: float, r_hi: float) -> dict[str, float]:
    f = -np.gradient(u, float(r[1] - r[0]))
    win = (r >= r_lo) & (r <= r_hi)
    rw = r[win]
    uw = u[win]
    idx = int(np.argmin(uw))
    r0 = float(rw[idx])
    de = float(-uw[idx])
    near = np.abs(r - r0) <= 0.12
    coef = np.polyfit(r[near] - r0, u[near], deg=2)
    k = float(max(2.0 * coef[0], 0.0))
    fmax_win = (r >= r0) & (r <= r_hi + 0.15)
    fmax = float(np.max(-f[fmax_win])) if np.any(fmax_win) else float(np.max(-f))
    return {"r0_A": r0, "de_eV": de, "k_eV_A2": k, "fmax_eV_A": fmax}


def extract_effective_curves(
    params: ErhartAlbeResidualParams,
    r_grid: np.ndarray | None = None,
) -> dict[str, Any]:
    """Extract effective 1D U(r; Z) and F(r; Z) curves and physical scalars from residual params."""
    r = DEFAULT_R_GRID.copy() if r_grid is None else np.asarray(r_grid, dtype=np.float64)
    th = np.asarray(params.theta, dtype=np.float64)
    dr = float(r[1] - r[0])

    def _rbf_np(centers: np.ndarray, sigma: float) -> np.ndarray:
        return np.exp(-0.5 * ((r[:, None] - centers[None, :]) / sigma) ** 2)

    fc_cc = _cutoff_fc_np(r, _EA_RCUT_NP[0], _EA_DCUT_NP[0])
    fc_sic = _cutoff_fc_np(r, _EA_RCUT_NP[1], _EA_DCUT_NP[1])
    fc_sisi = _cutoff_fc_np(r, _EA_RCUT_NP[2], _EA_DCUT_NP[2])

    # C-C curves
    g_cc = _EA_GAMMA_NP[0] * (
        1.0
        + (_EA_C_NP[0] / _EA_D_NP[0]) ** 2
        - (_EA_C_NP[0] ** 2) / (_EA_D_NP[0] ** 2 + (_EA_H_NP[0] + 0.5) ** 2)
    )
    b_cc = float((1.0 + 2.0 * g_cc) ** (-0.5))
    u_cc_ea = _ea_pair_bond_energy(r, 0, b_cc)
    du_cc_bulk = fc_cc * (_rbf_np(_CC_BULK_CENTERS, _CC_BULK_SIGMA) @ th[PARAM_GROUPS["cc_bulk"]][:3])
    u_cc_bulk = u_cc_ea + du_cc_bulk

    du_cc_ns = fc_cc * (_rbf_np(_CC_DEFECT_CENTERS, _CC_DEFECT_SIGMA) @ th[PARAM_GROUPS["cc_near_si"]])
    du_cc_c4 = fc_cc * (_rbf_np(_CC_DEFECT_CENTERS, _CC_DEFECT_SIGMA) @ th[PARAM_GROUPS["cc_sic4_ring"]])
    u_cc_near_sic3 = u_cc_bulk + 0.92 * du_cc_ns
    u_cc_near_sic4 = u_cc_bulk + 0.92 * (du_cc_ns + 0.91 * du_cc_c4)

    # Si-C curves across Z = 3 (Si-C3), 4 (Si-C4), 2 (Si-C2)
    b_base = _rbf_np(_SIC_BASE_CENTERS, _SIC_BASE_SIGMA)
    b_lin = _rbf_np(_SIC_BOLIN_CENTERS, _SIC_BOLIN_SIGMA)
    b_quad = _rbf_np(_SIC_BOQUAD_CENTERS, _SIC_BOQUAD_SIGMA)

    def _sic_curve(z_coord: float, theta_deg: float) -> np.ndarray:
        b_eff = _ea_b_eff_sic(z_coord, theta_deg)
        u_ea = _ea_pair_bond_energy(r, 1, b_eff)
        dz = z_coord - 3.0
        du = fc_sic * (
            b_base @ th[PARAM_GROUPS["sic_base"]]
            + dz * (b_lin @ th[PARAM_GROUPS["sic_bo_lin"]])
            + (dz ** 2) * (b_quad @ th[PARAM_GROUPS["sic_bo_quad"]])
        )
        return u_ea + du

    u_sic3 = _sic_curve(3.0, 111.5)
    u_sic4 = _sic_curve(4.0, 90.0)
    u_sic2 = _sic_curve(2.0, 120.0)

    # Si-Si curve (dimer Z_Si~3 -> b_eff ~ 1.0)
    b_sisi_base = _rbf_np(_SISI_CENTERS, _SISI_SIGMA)
    u_sisi = _ea_pair_bond_energy(r, 2, 0.96) + fc_sisi * (b_sisi_base @ th[PARAM_GROUPS["sisi"]])

    curves = {
        "r_grid_A": r,
        "u_sic3_eV": u_sic3,
        "f_sic3_eV_A": -np.gradient(u_sic3, dr),
        "u_sic4_eV": u_sic4,
        "f_sic4_eV_A": -np.gradient(u_sic4, dr),
        "u_sic2_eV": u_sic2,
        "f_sic2_eV_A": -np.gradient(u_sic2, dr),
        "u_cc_bulk_eV": u_cc_bulk,
        "f_cc_bulk_eV_A": -np.gradient(u_cc_bulk, dr),
        "u_cc_near_sic3_eV": u_cc_near_sic3,
        "f_cc_near_sic3_eV_A": -np.gradient(u_cc_near_sic3, dr),
        "u_cc_near_sic4_eV": u_cc_near_sic4,
        "f_cc_near_sic4_eV_A": -np.gradient(u_cc_near_sic4, dr),
        "u_sisi_eV": u_sisi,
        "f_sisi_eV_A": -np.gradient(u_sisi, dr),
    }
    scalars = {
        "sic3": _summarize_1d_curve(r, u_sic3, 1.45, 2.25),
        "sic4": _summarize_1d_curve(r, u_sic4, 1.45, 2.25),
        "sic2": _summarize_1d_curve(r, u_sic2, 1.40, 2.20),
        "cc_bulk": _summarize_1d_curve(r, u_cc_bulk, 1.22, 1.75),
        "cc_near_sic4": _summarize_1d_curve(r, u_cc_near_sic4, 1.22, 1.80),
        "sisi": _summarize_1d_curve(r, u_sisi, 1.90, 2.75),
    }
    return {"curves": curves, "scalars": scalars}
