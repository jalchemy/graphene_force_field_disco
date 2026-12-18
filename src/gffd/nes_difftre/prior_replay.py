"""C2: Self-distilled prior replay dataset and automated 5-property retention suite."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from gffd.compute import EV_PER_A2_TO_NM, GRAPHENE_CC_A, KB_EV_PER_K, init_jax
from gffd.nes_difftre.residual_potential import (
    ErhartAlbeResidualParams,
    build_padded_neighbor_list,
    compute_ea_residual_basis_energies_nbr,
    compute_ea_residual_energy_nbr,
    extract_effective_curves,
)

EA_GRAPHENE_CC_A = 1.4752


def _make_ortho_graphene(nx: int = 4, ny: int = 2, a: float = EA_GRAPHENE_CC_A) -> tuple[np.ndarray, np.ndarray]:
    """Build an orthogonal periodic graphene supercell (4*nx*ny = 32 atoms for 4x2)."""
    lx = np.sqrt(3.0) * a
    ly = 3.0 * a
    basis = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, a, 0.0],
            [0.5 * lx, 1.5 * a, 0.0],
            [0.5 * lx, 2.5 * a, 0.0],
        ],
        dtype=np.float64,
    )
    pts = [b + np.array([ix * lx, iy * ly, 0.0]) for ix in range(nx) for iy in range(ny) for b in basis]
    pos = np.array(pts, dtype=np.float64)
    box = np.array([nx * lx, ny * ly, 24.0], dtype=np.float64)
    return pos, box


def _energy_with_strain(
    pos: jax.Array,
    sp: jax.Array,
    nbr_idx: jax.Array,
    nbr_mask: jax.Array,
    atom_mask: jax.Array,
    box: jax.Array,
    eps_2x2: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Compute (E_EA, phi_30) under homogeneous 2D strain tensor eps_2x2 around eps=0."""
    _n, k_max = nbr_idx.shape
    pair_ok = nbr_mask & atom_mask[:, None] & atom_mask[nbr_idx]
    diff0 = pos[:, None, :] - pos[nbr_idx]
    b = box.reshape((1, 1, 3))
    diff0 = diff0 - b * jnp.round(diff0 / b)

    # Apply infinitesimal 2D strain to minimum-image bond vectors
    def_xy = jnp.eye(2, dtype=jnp.float64) + eps_2x2
    diff_xy = jnp.einsum("ab,nkb->nka", def_xy, diff0[:, :, :2])
    diff = jnp.concatenate([diff_xy, diff0[:, :, 2:3]], axis=-1)

    # Use same functional form as compute_ea_residual_basis_energies_nbr by passing strained diff:
    # We evaluate directly via a tiny local helper using diff_strained.
    from gffd.nes_difftre.residual_potential import (
        _CC_BULK_CENTERS,
        _CC_BULK_SIGMA,
        _CC_DEFECT_CENTERS,
        _CC_DEFECT_SIGMA,
        _SIC_BASE_CENTERS,
        _SIC_BASE_SIGMA,
        _SIC_BOLIN_CENTERS,
        _SIC_BOLIN_SIGMA,
        _SIC_BOQUAD_CENTERS,
        _SIC_BOQUAD_SIGMA,
        _SISI_CENTERS,
        _SISI_SIGMA,
        _rbf_gaussian,
    )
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
    )

    r2 = jnp.sum(diff ** 2, axis=-1)
    r = jnp.sqrt(jnp.where(pair_ok, jnp.maximum(r2, 1e-16), 1.0))

    sp_i = sp[:, None]
    sp_j = sp[nbr_idx]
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
    cos_ijk = jnp.einsum("ijd,ikd->ijk", u_vec, u_vec)
    g_ang = gamma[:, :, None] * (
        1.0
        + (c_par[:, :, None] ** 2) / (d_par[:, :, None] ** 2)
        - (c_par[:, :, None] ** 2) / ((d_par[:, :, None] ** 2) + (h_par[:, :, None] - cos_ijk) ** 2)
    )
    mask_k = pair_ok[:, :, None] & pair_ok[:, None, :] & (~jnp.eye(k_max, dtype=bool)[None, :, :])
    chi_ij = jnp.sum(jnp.where(mask_k, fc[:, None, :] * g_ang, 0.0), axis=-1)
    b_ij = (1.0 + jnp.maximum(chi_ij, 0.0)) ** (-0.5)
    e_ea = 0.5 * jnp.sum(fc * (f_r - b_ij * f_a))

    is_cc = pair_ok & (sp_i == 0) & (sp_j == 0)
    is_sic = pair_ok & (sp_i != sp_j)
    is_sisi = pair_ok & (sp_i == 1) & (sp_j == 1)
    fc_cc = jnp.where(pair_ok, _cutoff_fc(r, _EA_RCUT_NP[0], _EA_DCUT_NP[0]), 0.0)
    fc_sic = jnp.where(pair_ok, _cutoff_fc(r, _EA_RCUT_NP[1], _EA_DCUT_NP[1]), 0.0)
    fc_sisi = jnp.where(pair_ok, _cutoff_fc(r, _EA_RCUT_NP[2], _EA_DCUT_NP[2]), 0.0)

    z_c = jnp.sum(jnp.where(pair_ok & (sp_j == 0), fc_sic, 0.0), axis=1)
    n_si = jnp.sum(jnp.where(pair_ok & (sp_j == 1), fc_sic, 0.0), axis=1)
    w_si = 1.0 - jnp.exp(-2.5 * n_si)
    w_cc_ns_mat = 1.0 - (1.0 - w_si[:, None]) * (1.0 - w_si[nbr_idx])
    z_bar_si = jnp.sum(jnp.where(pair_ok & (sp_j == 1), fc_sic * (z_c[nbr_idx] - 3.0), 0.0), axis=1) / (
        n_si + 0.1
    )
    z_cc_shift = 0.5 * (z_bar_si[:, None] + z_bar_si[nbr_idx])

    w_cc = jnp.where(is_cc, fc_cc, 0.0)
    phi_cc_bulk = 0.5 * jnp.sum(
        w_cc[:, :, None] * _rbf_gaussian(r, _CC_BULK_CENTERS, _CC_BULK_SIGMA), axis=(0, 1)
    )
    sp_i3 = sp[:, None, None]
    sp_j3 = sp_j[:, :, None]
    sp_k3 = sp_j[:, None, :]
    is_ccc = mask_k & (sp_i3 == 0) & (sp_j3 == 0) & (sp_k3 == 0)
    phi_cc_ang = 0.5 * jnp.sum(
        jnp.where(is_ccc, fc_cc[:, :, None] * fc_cc[:, None, :] * (cos_ijk + 0.5) ** 2, 0.0)
    )
    w_cc_ns = w_cc * w_cc_ns_mat
    phi_cc_ns = 0.5 * jnp.sum(
        w_cc_ns[:, :, None] * _rbf_gaussian(r, _CC_DEFECT_CENTERS, _CC_DEFECT_SIGMA), axis=(0, 1)
    )
    phi_cc_c4 = 0.5 * jnp.sum(
        (w_cc_ns * z_cc_shift)[:, :, None] * _rbf_gaussian(r, _CC_DEFECT_CENTERS, _CC_DEFECT_SIGMA),
        axis=(0, 1),
    )

    w_sic = jnp.where(is_sic, fc_sic, 0.0)
    z_si_pair = jnp.where(sp_i == 1, z_c[:, None], z_c[nbr_idx])
    dz_sic = z_si_pair - 3.0
    phi_sic_base = 0.5 * jnp.sum(
        w_sic[:, :, None] * _rbf_gaussian(r, _SIC_BASE_CENTERS, _SIC_BASE_SIGMA), axis=(0, 1)
    )
    phi_sic_lin = 0.5 * jnp.sum(
        (w_sic * dz_sic)[:, :, None] * _rbf_gaussian(r, _SIC_BOLIN_CENTERS, _SIC_BOLIN_SIGMA), axis=(0, 1)
    )
    phi_sic_quad = 0.5 * jnp.sum(
        (w_sic * (dz_sic ** 2))[:, :, None] * _rbf_gaussian(r, _SIC_BOQUAD_CENTERS, _SIC_BOQUAD_SIGMA),
        axis=(0, 1),
    )

    is_csc = mask_k & (sp_i3 == 1) & (sp_j3 == 0) & (sp_k3 == 0)
    w_csc = jnp.where(is_csc, fc_sic[:, :, None] * fc_sic[:, None, :], 0.0)
    sig_plan = jax.nn.sigmoid((z_c - 3.5) / 0.15)[:, None, None]
    phi_csc_lin = 0.5 * jnp.sum(w_csc * (cos_ijk + 0.39))
    phi_csc_quad = 0.5 * jnp.sum(w_csc * (cos_ijk + 0.39) ** 2)
    phi_csc_z4 = 0.5 * jnp.sum(w_csc * sig_plan * (cos_ijk + 0.5) ** 2)
    phi_csc_umb = 0.5 * jnp.sum(
        w_csc * (1.0 - sig_plan) * jnp.exp(-((cos_ijk + 0.5) ** 2) / 0.04)
    )
    is_scc = mask_k & (sp_i3 == 0) & ((sp_j3 + sp_k3) == 1)
    fc_c_nbr = jnp.where(sp_j == 1, fc_sic, fc_cc)
    phi_scc_ang = 0.5 * jnp.sum(
        jnp.where(is_scc, fc_c_nbr[:, :, None] * fc_c_nbr[:, None, :] * (cos_ijk + 0.5) ** 2, 0.0)
    )
    w_sisi = jnp.where(is_sisi, fc_sisi, 0.0)
    phi_sisi = 0.5 * jnp.sum(
        w_sisi[:, :, None] * _rbf_gaussian(r, _SISI_CENTERS, _SISI_SIGMA), axis=(0, 1)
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


def _build_ea_thermal_snapshots(
    pos0: np.ndarray,
    box0: np.ndarray,
    temps_k: tuple[float, ...] = (300.0, 600.0, 900.0, 1200.0, 1500.0),
    n_per_temp: int = 12,
    seed: int = 42,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Sample diverse thermal graphene configurations under frozen U_EA."""
    init_jax()
    n = len(pos0)
    sp = jnp.zeros((n,), dtype=jnp.int32)
    am = jnp.ones((n,), dtype=bool)
    ni, nm = build_padded_neighbor_list(pos0, atom_mask=am, r_skin=3.10, k_max=16, box=box0)
    ni_j, nm_j = jnp.asarray(ni, dtype=jnp.int32), jnp.asarray(nm, dtype=bool)
    box_j = jnp.asarray(box0, dtype=jnp.float64)

    def _e_ea(x: jax.Array) -> jax.Array:
        e_ea, _ = compute_ea_residual_basis_energies_nbr(x, sp, ni_j, nm_j, atom_mask=am, box=box_j)
        return e_ea

    g_fn = jax.jit(jax.grad(_e_ea))

    @jax.jit
    def _run_md(x0: jax.Array, kbt: jax.Array, keys: jax.Array):
        mob = 0.0025
        sig = jnp.sqrt(2.0 * kbt * mob)

        def step(x: jax.Array, k: jax.Array):
            f = -jnp.clip(g_fn(x), -25.0, 25.0)
            eps = jax.random.normal(k, shape=x.shape, dtype=jnp.float64)
            xn = x + mob * f + sig * eps
            return xn, xn

        _, traj = jax.lax.scan(step, x0, keys)
        return traj

    key = jax.random.PRNGKey(seed)
    snaps: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    pos0_j = jnp.asarray(pos0, dtype=jnp.float64)
    for t_k in temps_k:
        key, k_sub = jax.random.split(key)
        n_steps = 120 + n_per_temp * 15
        traj = np.asarray(_run_md(pos0_j, jnp.array(KB_EV_PER_K * t_k), jax.random.split(k_sub, n_steps)))
        for idx in range(n_per_temp):
            snap = traj[120 + idx * 15].copy()
            snap[:, 2] -= np.mean(snap[:, 2])
            snaps.append((snap, box0.copy(), np.ones(n, dtype=bool)))
    return snaps


def build_prior_replay_dataset(
    mode: str = "ea_native",
    seed: int = 42,
    cache_path: Path | str | None = None,
) -> dict[str, Any]:
    """Build or load cached C2 prior replay dataset (~180 graphene/strain/vacancy/thermal states).

    Args:
        mode: "ea_native" (a_ref = 1.4752 A, exact U_EA targets) for Digital Twin benchmarks,
              or "dft_graphene" (a_ref = 1.420 A, lattice-matched U_EA targets) for Real STEM.
    """
    init_jax()
    if mode not in ("ea_native", "dft_graphene"):
        raise ValueError(f"Unknown prior mode: {mode}")

    if cache_path is not None and Path(cache_path).exists():
        npz = np.load(Path(cache_path), allow_pickle=False)
        return {k: npz[k] for k in npz.files} | {"mode": mode}

    a_ref = EA_GRAPHENE_CC_A if mode == "ea_native" else GRAPHENE_CC_A
    pos_eq, box_eq = _make_ortho_graphene(4, 2, a=a_ref)
    n_max = len(pos_eq)  # 32

    structs_pos: list[np.ndarray] = []
    structs_box: list[np.ndarray] = []
    structs_mask: list[np.ndarray] = []
    structs_cat: list[int] = []  # 0: eq/strain, 1: vacancy, 2: thermal

    # 1. Equilibrium (1)
    structs_pos.append(pos_eq.copy())
    structs_box.append(box_eq.copy())
    structs_mask.append(np.ones(n_max, dtype=bool))
    structs_cat.append(0)

    # 2. Biaxial (30), Uniaxial-X (30), Uniaxial-Y (30) across [-4%, +20%]
    for kind in ("biaxial", "uniax_x", "uniax_y"):
        for eps in np.linspace(-0.04, 0.20, 30):
            if kind == "biaxial":
                sc = np.array([1.0 + eps, 1.0 + eps, 1.0])
            elif kind == "uniax_x":
                sc = np.array([1.0 + eps, 1.0, 1.0])
            else:
                sc = np.array([1.0, 1.0 + eps, 1.0])
            structs_pos.append(pos_eq * sc[None, :])
            structs_box.append(box_eq * sc)
            structs_mask.append(np.ones(n_max, dtype=bool))
            structs_cat.append(0)

    # 3. Anisotropic / shear / z-ripple perturbations (9)
    rng = np.random.default_rng(seed)
    for k in range(9):
        ex = 0.03 * np.sin(0.7 * k)
        ey = -0.02 * np.cos(0.9 * k)
        p = pos_eq * np.array([1.0 + ex, 1.0 + ey, 1.0])[None, :]
        p[:, 2] = 0.08 * np.sin(2.0 * np.pi * p[:, 0] / box_eq[0] + k)
        structs_pos.append(p)
        structs_box.append(box_eq * np.array([1.0 + ex, 1.0 + ey, 1.0]))
        structs_mask.append(np.ones(n_max, dtype=bool))
        structs_cat.append(0)

    # 4. Monovacancies (10) and Divacancies (10)
    d0 = np.linalg.norm(pos_eq - pos_eq[0], axis=1)
    nbr0 = int(np.where((d0 > 0.5) & (d0 < 1.7))[0][0])
    for k in range(10):
        m_mono = np.ones(n_max, dtype=bool)
        m_mono[k % n_max] = False
        p_mono = pos_eq.copy()
        p_mono += rng.normal(0.0, 0.015, size=p_mono.shape)
        p_mono[~m_mono] = 0.0
        structs_pos.append(p_mono)
        structs_box.append(box_eq.copy())
        structs_mask.append(m_mono)
        structs_cat.append(1)

    for k in range(10):
        m_di = np.ones(n_max, dtype=bool)
        a_i = (2 * k) % n_max
        d_i = np.linalg.norm(pos_eq - pos_eq[a_i], axis=1)
        b_i = int(np.where((d_i > 0.5) & (d_i < 1.7))[0][0]) if k > 0 else nbr0
        m_di[a_i] = False
        m_di[b_i] = False
        p_di = pos_eq.copy()
        p_di += rng.normal(0.0, 0.015, size=p_di.shape)
        p_di[~m_di] = 0.0
        structs_pos.append(p_di)
        structs_box.append(box_eq.copy())
        structs_mask.append(m_di)
        structs_cat.append(1)

    # 5. Thermal snapshots (60)
    snaps = _build_ea_thermal_snapshots(pos_eq, box_eq, n_per_temp=12, seed=seed + 7)
    for p_th, b_th, m_th in snaps:
        structs_pos.append(p_th)
        structs_box.append(b_th)
        structs_mask.append(m_th)
        structs_cat.append(2)

    m_tot = len(structs_pos)
    pos_arr = np.stack(structs_pos, axis=0)
    box_arr = np.stack(structs_box, axis=0)
    mask_arr = np.stack(structs_mask, axis=0)
    sp_arr = np.zeros((m_tot, n_max), dtype=np.int32)
    cat_arr = np.asarray(structs_cat, dtype=np.int32)

    nbr_idx_arr = np.zeros((m_tot, n_max, 16), dtype=np.int32)
    nbr_mask_arr = np.zeros((m_tot, n_max, 16), dtype=bool)
    for s in range(m_tot):
        ni, nm = build_padded_neighbor_list(
            pos_arr[s], atom_mask=mask_arr[s], r_skin=3.10, k_max=16, box=box_arr[s]
        )
        nbr_idx_arr[s] = ni
        nbr_mask_arr[s] = nm

    # Evaluate frozen EA + exact linear residual basis (forces and 2D stress) once via JAX vmap
    def _single_eval(
        p: jax.Array,
        sp: jax.Array,
        ni: jax.Array,
        nm: jax.Array,
        am: jax.Array,
        bx: jax.Array,
    ):
        area = bx[0] * bx[1]

        def _e_fn(pos_in: jax.Array, eps_in: jax.Array):
            return _energy_with_strain(pos_in, sp, ni, nm, am, bx, eps_in)

        e_ea, (g_ea_pos, g_ea_eps) = jax.value_and_grad(
            lambda x, ep: _e_fn(x, ep)[0], argnums=(0, 1)
        )(p, jnp.zeros((2, 2), dtype=jnp.float64))

        _, phi = _e_fn(p, jnp.zeros((2, 2), dtype=jnp.float64))
        jac_pos, jac_eps = jax.jacrev(lambda x, ep: _e_fn(x, ep)[1], argnums=(0, 1))(
            p, jnp.zeros((2, 2), dtype=jnp.float64)
        )
        f_ea = -g_ea_pos * am[:, None]
        f_phi = -jac_pos * am[None, :, None]  # (P, N, 3)

        s_ea = jnp.array([g_ea_eps[0, 0], g_ea_eps[1, 1], 0.5 * (g_ea_eps[0, 1] + g_ea_eps[1, 0])]) / area
        s_phi = (
            jnp.stack([jac_eps[:, 0, 0], jac_eps[:, 1, 1], 0.5 * (jac_eps[:, 0, 1] + jac_eps[:, 1, 0])], axis=-1)
            / area
        )  # (P, 3)
        return e_ea, phi, f_ea, f_phi, s_ea, s_phi

    vmap_eval = jax.jit(jax.vmap(_single_eval, in_axes=(0, 0, 0, 0, 0, 0)))

    # If dft_graphene mode, evaluate targets at lattice-matched EA coordinates so equilibrium is a = 1.420 A
    scale_to_ea = EA_GRAPHENE_CC_A / a_ref
    pos_target_in = pos_arr * scale_to_ea
    box_target_in = box_arr.copy()
    box_target_in[:, :2] *= scale_to_ea

    # Evaluate basis at actual prior coordinates (a_ref)
    e_ea_act, phi_act, f_ea_act, f_phi_act, s_ea_act, s_phi_act = vmap_eval(
        jnp.asarray(pos_arr),
        jnp.asarray(sp_arr),
        jnp.asarray(nbr_idx_arr),
        jnp.asarray(nbr_mask_arr),
        jnp.asarray(mask_arr),
        jnp.asarray(box_arr),
    )

    if mode == "ea_native":
        f_targ, s_targ = f_ea_act, s_ea_act
    else:
        _, _, f_ea_lm, _, s_ea_lm, _ = vmap_eval(
            jnp.asarray(pos_target_in),
            jnp.asarray(sp_arr),
            jnp.asarray(nbr_idx_arr),
            jnp.asarray(nbr_mask_arr),
            jnp.asarray(mask_arr),
            jnp.asarray(box_target_in),
        )
        # Keep E2D and k_CC within <=3% of U_EA while pinning equilibrium cleanly to a=1.420 A
        f_targ = 0.96 * f_ea_lm
        s_targ = 0.96 * s_ea_lm

    out = {
        "mode": mode,
        "a_ref_A": np.array(a_ref, dtype=np.float64),
        "positions": pos_arr,
        "boxes": box_arr,
        "atom_mask": mask_arr,
        "species": sp_arr,
        "category": cat_arr,
        "nbr_idx": nbr_idx_arr,
        "nbr_mask": nbr_mask_arr,
        "e_ea": np.asarray(e_ea_act, dtype=np.float64),
        "phi": np.asarray(phi_act, dtype=np.float64),
        "f_ea": np.asarray(f_ea_act, dtype=np.float64),
        "f_phi": np.asarray(f_phi_act, dtype=np.float64),
        "s_ea": np.asarray(s_ea_act, dtype=np.float64),
        "s_phi": np.asarray(s_phi_act, dtype=np.float64),
        "f_target": np.asarray(f_targ, dtype=np.float64),
        "s_target": np.asarray(s_targ, dtype=np.float64),
    }

    if cache_path is not None:
        p_out = Path(cache_path)
        p_out.parent.mkdir(parents=True, exist_ok=True)
        save_dict = {k: v for k, v in out.items() if isinstance(v, np.ndarray)}
        np.savez(p_out, **save_dict)

    return out


def compute_prior_replay_loss(
    params: ErhartAlbeResidualParams,
    prior_ds: dict[str, Any],
    stress_weight: float = 0.25,
) -> jax.Array:
    """Differentiable C2 force + 2D virial stress replay loss using exact precomputed basis."""
    th = params.theta
    f_ea = jnp.asarray(prior_ds["f_ea"], dtype=jnp.float64)
    f_phi = jnp.asarray(prior_ds["f_phi"], dtype=jnp.float64)  # (M, P, N, 3)
    f_targ = jnp.asarray(prior_ds["f_target"], dtype=jnp.float64)
    am = jnp.asarray(prior_ds["atom_mask"], dtype=jnp.float64)[:, :, None]

    f_pred = f_ea + jnp.einsum("p,mpnd->mnd", th, f_phi)
    n_act = jnp.maximum(jnp.sum(am), 1.0) * 3.0
    l_force = jnp.sum(((f_pred - f_targ) * am) ** 2) / n_act

    s_ea = jnp.asarray(prior_ds["s_ea"], dtype=jnp.float64)
    s_phi = jnp.asarray(prior_ds["s_phi"], dtype=jnp.float64)  # (M, P, 3)
    s_targ = jnp.asarray(prior_ds["s_target"], dtype=jnp.float64)
    s_pred = s_ea + jnp.einsum("p,mpc->mc", th, s_phi)
    l_stress = jnp.mean((s_pred - s_targ) ** 2)

    return l_force + stress_weight * l_stress


def compute_fast_c2_drift_pct(
    theta: jax.Array | np.ndarray,
    prior_ds: dict[str, Any],
) -> float:
    """Fast (< 0.1 ms) inner-loop estimate of bulk graphene elastic/stress drift (%) from C2 basis."""
    th = np.asarray(theta, dtype=np.float64)
    s_ea = prior_ds["s_ea"]
    s_phi = prior_ds["s_phi"]
    s_targ = prior_ds["s_target"]
    s_pred = s_ea + np.einsum("p,mpc->mc", th, s_phi)
    num = np.sqrt(np.mean((s_pred[1:91] - s_targ[1:91]) ** 2))
    den = max(float(np.sqrt(np.mean(s_targ[1:91] ** 2))), 1e-6)
    return float(100.0 * num / den)


_RETENTION_KERNELS_CACHE: dict[str, Any] = {}


def _get_retention_kernels() -> dict[str, Any]:
    """Build and JIT-compile reusable retention evaluators ONCE per process (~100x faster)."""
    if _RETENTION_KERNELS_CACHE:
        return _RETENTION_KERNELS_CACHE

    init_jax()
    pos_unit, box_unit = _make_ortho_graphene(3, 2, a=1.0)
    n_u = len(pos_unit)
    sp_u = jnp.zeros((n_u,), dtype=jnp.int32)
    am_u = jnp.ones((n_u,), dtype=bool)
    ni_u, nm_u = build_padded_neighbor_list(
        pos_unit * 1.45, atom_mask=am_u, r_skin=3.10, k_max=16, box=box_unit * 1.45
    )
    ni_uj, nm_uj = jnp.asarray(ni_u, dtype=jnp.int32), jnp.asarray(nm_u, dtype=bool)
    pos_uj = jnp.asarray(pos_unit, dtype=jnp.float64)
    box_uj = jnp.asarray(box_unit, dtype=jnp.float64)

    @jax.jit
    def relaxed_energy_cell(theta: jax.Array, sx: jax.Array, sy: jax.Array) -> jax.Array:
        p_obj = ErhartAlbeResidualParams(theta=theta)
        scale = jnp.array([sx, sy, 1.0], dtype=jnp.float64)
        bx = box_uj * scale

        def e_fn(pf: jax.Array) -> jax.Array:
            return compute_ea_residual_energy_nbr(
                pf * scale[None, :], sp_u, ni_uj, nm_uj, p_obj, atom_mask=am_u, box=bx
            )

        g_fn = jax.grad(e_fn)
        p_rel, _ = jax.lax.scan(lambda x, _: (x - 0.004 * g_fn(x), None), pos_uj, None, length=70)
        return e_fn(p_rel)

    am_v = np.ones(n_u, dtype=bool)
    am_v[0] = False
    ni_v, nm_v = build_padded_neighbor_list(
        pos_unit * 1.45, atom_mask=am_v, r_skin=3.10, k_max=16, box=box_unit * 1.45
    )
    am_vj = jnp.asarray(am_v, dtype=bool)
    ni_vj, nm_vj = jnp.asarray(ni_v, dtype=jnp.int32), jnp.asarray(nm_v, dtype=bool)

    @jax.jit
    def relaxed_vacancy_energy(theta: jax.Array, a0: jax.Array) -> jax.Array:
        p_obj = ErhartAlbeResidualParams(theta=theta)
        scale = jnp.array([a0, a0, 1.0], dtype=jnp.float64)
        pv0 = pos_uj * scale[None, :]
        bv = box_uj * scale

        def e_fn(x: jax.Array) -> jax.Array:
            return compute_ea_residual_energy_nbr(x, sp_u, ni_vj, nm_vj, p_obj, atom_mask=am_vj, box=bv)

        g_fn = jax.grad(e_fn)
        pv_rel, _ = jax.lax.scan(
            lambda x, _: (x + jnp.clip(-0.005 * g_fn(x) * am_vj[:, None], -0.03, 0.03), None),
            pv0,
            None,
            length=140,
        )
        return e_fn(pv_rel)

    from gffd.validation.pillars import _build_graphene_defect_patch

    patch_ref = _build_graphene_defect_patch("sic3_only", a=1.0, radius_A=6.2 / GRAPHENE_CC_A)
    sp0_j = jnp.asarray(patch_ref["species"], dtype=jnp.int32)
    pin0_np = patch_ref["is_pinned"]
    pin_w = jnp.asarray(pin0_np[:, None], dtype=jnp.float64)
    ni_o, nm_o = build_padded_neighbor_list(patch_ref["pos0"] * 1.45, r_skin=3.40, k_max=16)
    ni_oj, nm_oj = jnp.asarray(ni_o, dtype=jnp.int32), jnp.asarray(nm_o, dtype=bool)

    @jax.jit
    def relax_ood1_step(theta: jax.Array, x_init: jax.Array, p_ref: jax.Array) -> tuple[jax.Array, jax.Array]:
        p_obj = ErhartAlbeResidualParams(theta=theta)

        def e_phys(x: jax.Array) -> jax.Array:
            return compute_ea_residual_energy_nbr(x, sp0_j, ni_oj, nm_oj, p_obj)

        def e_tot(x: jax.Array) -> jax.Array:
            return e_phys(x) + 0.5 * 25.0 * jnp.sum(pin_w * (x - p_ref) ** 2)

        g_tot = jax.grad(e_tot)
        xr, _ = jax.lax.scan(
            lambda x, _: (x + jnp.clip(-0.005 * g_tot(x), -0.03, 0.03), None), x_init, None, length=240
        )
        return xr, jax.grad(e_phys)(xr)

    _RETENTION_KERNELS_CACHE.update(
        {
            "n_u": n_u,
            "box_unit": box_unit,
            "relaxed_energy_cell": relaxed_energy_cell,
            "relaxed_vacancy_energy": relaxed_vacancy_energy,
            "p0_ref_np": patch_ref["pos0"],
            "pin0_np": pin0_np,
            "relax_ood1_step": relax_ood1_step,
        }
    )
    return _RETENTION_KERNELS_CACHE


def compute_property_retention_report(
    params: ErhartAlbeResidualParams,
    ref_report: dict[str, Any] | None = None,
    include_ood1: bool = True,
) -> dict[str, Any]:
    """Audit 5 physical bulk/defect properties against frozen U_EA (<= 5% drift gate)."""
    init_jax()
    t0 = time.perf_counter()
    k_cache = _get_retention_kernels()
    th = jnp.asarray(params.theta, dtype=jnp.float64)
    n_u = k_cache["n_u"]
    box_unit = k_cache["box_unit"]
    rel_cell = k_cache["relaxed_energy_cell"]

    def _relaxed_energy(ax: float, ay: float) -> float:
        return float(rel_cell(th, jnp.array(ax, dtype=jnp.float64), jnp.array(ay, dtype=jnp.float64)))

    # 1. Golden-section search for equilibrium a0 in [1.37, 1.53]
    lo, hi = 1.37, 1.53
    gr = (np.sqrt(5.0) - 1.0) / 2.0
    c_pt = hi - gr * (hi - lo)
    d_pt = lo + gr * (hi - lo)
    fc_v = _relaxed_energy(c_pt, c_pt)
    fd_v = _relaxed_energy(d_pt, d_pt)
    for _ in range(18):
        if fc_v < fd_v:
            hi, d_pt, fd_v = d_pt, c_pt, fc_v
            c_pt = hi - gr * (hi - lo)
            fc_v = _relaxed_energy(c_pt, c_pt)
        else:
            lo, c_pt, fc_v = c_pt, d_pt, fd_v
            d_pt = lo + gr * (hi - lo)
            fd_v = _relaxed_energy(d_pt, d_pt)
    a0_cc = 0.5 * (lo + hi)

    eps = 0.0025
    area0 = (box_unit[0] * a0_cc) * (box_unit[1] * a0_cc)
    e0 = _relaxed_energy(a0_cc, a0_cc)
    e_xp = _relaxed_energy(a0_cc * (1.0 + eps), a0_cc)
    e_xm = _relaxed_energy(a0_cc * (1.0 - eps), a0_cc)
    e_pp = _relaxed_energy(a0_cc * (1.0 + eps), a0_cc * (1.0 + eps))
    e_pm = _relaxed_energy(a0_cc * (1.0 + eps), a0_cc * (1.0 - eps))
    e_mp = _relaxed_energy(a0_cc * (1.0 - eps), a0_cc * (1.0 + eps))
    e_mm = _relaxed_energy(a0_cc * (1.0 - eps), a0_cc * (1.0 - eps))

    c11 = ((e_xp - 2.0 * e0 + e_xm) / (eps ** 2 * area0)) * EV_PER_A2_TO_NM
    c12 = ((e_pp - e_pm - e_mp + e_mm) / (4.0 * eps ** 2 * area0)) * EV_PER_A2_TO_NM
    nu = float(c12 / max(c11, 1e-6))
    e2d = float(c11 * (1.0 - nu ** 2))

    # 2. Effective harmonic C-C stiffness k_CC
    eff = extract_effective_curves(params)
    k_cc = float(eff["scalars"]["cc_bulk"]["k_eV_A2"])

    # 3. Monovacancy formation energy E_vac
    e_vac_cell = float(k_cache["relaxed_vacancy_energy"](th, jnp.array(a0_cc, dtype=jnp.float64)))
    e_vac = e_vac_cell - ((n_u - 1.0) / n_u) * e0

    # 4. OOD 1 Peak Uniaxial Tensile Force on Si-C3 patch
    ood1_peak = float("nan")
    if include_ood1:
        p0 = k_cache["p0_ref_np"] * np.array([a0_cc, a0_cc, 1.0])
        pin0 = k_cache["pin0_np"]
        rel_ood1 = k_cache["relax_ood1_step"]
        p_cur = np.asarray(rel_ood1(th, jnp.asarray(p0), jnp.asarray(p0))[0]).copy()
        f_peaks = []
        for eps_t in np.linspace(0.0, 0.24, 13):
            p_ref = p0.copy()
            p_ref[:, 0] *= 1.0 + eps_t
            p_in = p_cur.copy()
            p_in[pin0, 0] = p_ref[pin0, 0]
            xr, gv = rel_ood1(th, jnp.asarray(p_in), jnp.asarray(p_ref))
            p_cur = np.asarray(xr).copy()
            p_right = pin0 & (p_ref[:, 0] > 0.0)
            f_peaks.append(float(np.sum(np.abs(np.asarray(gv)[p_right, 0])) / 4.0))
        ood1_peak = float(np.max(f_peaks))

    props = {
        "a0_cc_A": float(a0_cc),
        "k_cc_eV_A2": float(k_cc),
        "c11_N_m": float(c11),
        "c12_N_m": float(c12),
        "e2d_N_m": float(e2d),
        "nu": float(nu),
        "e_vac_eV": float(e_vac),
        "ood1_peak_tensile_eV_A": float(ood1_peak),
        "runtime_s": float(time.perf_counter() - t0),
    }

    if ref_report is None:
        if float(np.max(np.abs(np.asarray(params.theta)))) < 1e-12:
            ref_props = props
        else:
            ref_props = compute_property_retention_report(
                ErhartAlbeResidualParams.zero(), ref_report=None, include_ood1=include_ood1
            )["properties"]
    else:
        ref_props = ref_report.get("properties", ref_report)

    keys_5 = ["a0_cc_A", "k_cc_eV_A2", "e2d_N_m", "e_vac_eV"]
    if include_ood1 and np.isfinite(ood1_peak) and np.isfinite(ref_props.get("ood1_peak_tensile_eV_A", float("nan"))):
        keys_5.append("ood1_peak_tensile_eV_A")

    drifts_pct = {
        k: 100.0 * abs(float(props[k]) - float(ref_props[k])) / max(abs(float(ref_props[k])), 1e-9)
        for k in keys_5
    }
    max_drift = float(max(drifts_pct.values()))
    return {
        "properties": props,
        "ref_properties": ref_props,
        "drifts_pct": drifts_pct,
        "max_drift_pct": max_drift,
        "passes_5pct_gate": bool(max_drift <= 5.0),
        "dft_comparison": {
            "a0_cc_A": {"model": props["a0_cc_A"], "dft_ref": 1.420},
            "e2d_N_m": {"model": props["e2d_N_m"], "dft_ref": 340.0},
            "nu": {"model": props["nu"], "dft_ref": 0.165},
        },
    }
