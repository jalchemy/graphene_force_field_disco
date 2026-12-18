"""Gate 6 verification tests for C1 residual potential, C2 prior replay, and C3 subvolumes."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from gffd.compute import init_jax
from gffd.methods.base import load_stem_split
from gffd.nes_difftre.prior_replay import (
    build_prior_replay_dataset,
    compute_prior_replay_loss,
    compute_property_retention_report,
)
from gffd.nes_difftre.residual_potential import (
    N_RESIDUAL_PARAMS,
    ErhartAlbeResidualParams,
    build_padded_neighbor_list,
    compute_ea_residual_basis_energies_nbr,
    compute_ea_residual_energy,
    compute_ea_residual_energy_nbr,
)
from gffd.nes_difftre.subvolumes import (
    build_stem_subvolume_bank,
    generate_manybody_twin_dataset,
)
from gffd.tersoff_ea import compute_erhart_albe_energy


def test_c1_zero_init_and_dense_nbr_equivalence():
    """Verify U_0 == U_EA to 1e-12 and dense == neighbor-list energy/forces to 1e-10."""
    init_jax()
    rng = np.random.default_rng(123)
    pos = np.array(
        [
            [0.0, 0.0, 0.55],
            [1.42, 0.0, 0.0],
            [-0.71, 1.23, 0.0],
            [-0.71, -1.23, 0.0],
            [2.13, 1.23, 0.0],
            [2.13, -1.23, 0.0],
            [-1.42, 2.46, 0.0],
            [-2.13, 0.0, 0.0],
            [0.71, -2.46, 0.0],
            [3.55, 0.0, -0.4],
        ],
        dtype=np.float64,
    )
    pos += rng.normal(0.0, 0.04, size=pos.shape)
    sp = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 1], dtype=np.int32)
    ni, nm = build_padded_neighbor_list(pos, r_skin=3.10, k_max=16)

    pos_j = jnp.asarray(pos)
    sp_j = jnp.asarray(sp)
    ni_j = jnp.asarray(ni)
    nm_j = jnp.asarray(nm)

    p0 = ErhartAlbeResidualParams.zero()
    e_ea, g_ea = jax.value_and_grad(compute_erhart_albe_energy)(pos_j, sp_j)
    e_d0, g_d0 = jax.value_and_grad(lambda x: compute_ea_residual_energy(x, sp_j, p0))(pos_j)
    e_n0, g_n0 = jax.value_and_grad(lambda x: compute_ea_residual_energy_nbr(x, sp_j, ni_j, nm_j, p0))(pos_j)

    assert abs(float(e_d0 - e_ea)) < 1e-12
    assert abs(float(e_n0 - e_ea)) < 1e-12
    assert np.max(np.abs(np.asarray(g_d0 - g_ea))) < 1e-12
    assert np.max(np.abs(np.asarray(g_n0 - g_ea))) < 1e-12

    # Non-zero random theta: dense == neighbor list and jax.grad == finite differences
    theta_nz = rng.normal(0.0, 0.25, size=N_RESIDUAL_PARAMS)
    p_nz = ErhartAlbeResidualParams.from_array(theta_nz)
    e_d1, g_d1 = jax.value_and_grad(lambda x: compute_ea_residual_energy(x, sp_j, p_nz))(pos_j)
    e_n1, g_n1 = jax.value_and_grad(lambda x: compute_ea_residual_energy_nbr(x, sp_j, ni_j, nm_j, p_nz))(pos_j)
    assert abs(float(e_d1 - e_n1)) < 1e-10
    assert np.max(np.abs(np.asarray(g_d1 - g_n1))) < 1e-10

    # Finite-difference check on energy gradient (optimal central-FD step eps=1e-5 in x64)
    eps = 1e-5
    fd = np.zeros_like(pos)
    for i in range(len(pos)):
        for d in range(3):
            dp = np.zeros_like(pos)
            dp[i, d] = eps
            ep = float(compute_ea_residual_energy_nbr(jnp.asarray(pos + dp), sp_j, ni_j, nm_j, p_nz))
            em = float(compute_ea_residual_energy_nbr(jnp.asarray(pos - dp), sp_j, ni_j, nm_j, p_nz))
            fd[i, d] = (ep - em) / (2.0 * eps)
    assert np.max(np.abs(fd - np.asarray(g_n1))) < 1e-5


def test_c1_e3_invariance_and_umbrella_symmetry():
    """Verify E(3) rotation/translation invariance and exact +z <-> -z umbrella symmetry."""
    init_jax()
    rng = np.random.default_rng(7)
    pos = np.array(
        [
            [0.0, 0.0, 0.58],
            [1.45, 0.0, 0.0],
            [-0.725, 1.255, 0.0],
            [-0.725, -1.255, 0.0],
            [2.175, 1.255, 0.0],
            [2.175, -1.255, 0.0],
        ],
        dtype=np.float64,
    )
    sp = np.array([1, 0, 0, 0, 0, 0], dtype=np.int32)
    p_nz = ErhartAlbeResidualParams.from_array(rng.normal(0.0, 0.3, size=N_RESIDUAL_PARAMS))

    # +z vs -z mirror symmetry
    pos_flip = pos.copy()
    pos_flip[:, 2] *= -1.0
    e_plus = float(compute_ea_residual_energy(jnp.asarray(pos), jnp.asarray(sp), p_nz))
    e_minus = float(compute_ea_residual_energy(jnp.asarray(pos_flip), jnp.asarray(sp), p_nz))
    assert abs(e_plus - e_minus) < 1e-10

    # Random SO(3) rotation + translation
    q_mat, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q_mat) < 0:
        q_mat[:, 0] *= -1.0
    pos_rot = pos @ q_mat.T + np.array([3.2, -1.7, 5.1])
    e_rot = float(compute_ea_residual_energy(jnp.asarray(pos_rot), jnp.asarray(sp), p_nz))
    assert abs(e_plus - e_rot) < 1e-10


def test_c2_prior_replay_and_retention_gate():
    """Verify C2 prior dataset construction, exact basis force match, and 5% retention at zero init."""
    init_jax()
    p0 = ErhartAlbeResidualParams.zero()
    rep = compute_property_retention_report(p0, include_ood1=False)
    assert rep["passes_5pct_gate"]
    assert rep["max_drift_pct"] < 1e-9

    prior = build_prior_replay_dataset("ea_native")
    assert len(prior["positions"]) == 180
    loss0 = float(compute_prior_replay_loss(p0, prior))
    assert loss0 < 1e-12

    # Verify linear basis matches full JAX force gradient on prior snapshot
    rng = np.random.default_rng(11)
    p_nz = ErhartAlbeResidualParams.from_array(rng.normal(0.0, 0.1, size=N_RESIDUAL_PARAMS))
    s = 0
    f_lin = prior["f_ea"][s] + np.einsum("p,pnd->nd", np.asarray(p_nz.theta), prior["f_phi"][s])
    g_direct = jax.grad(
        lambda x: compute_ea_residual_energy_nbr(
            x,
            jnp.asarray(prior["species"][s]),
            jnp.asarray(prior["nbr_idx"][s]),
            jnp.asarray(prior["nbr_mask"][s]),
            p_nz,
            atom_mask=jnp.asarray(prior["atom_mask"][s]),
            box=jnp.asarray(prior["boxes"][s]),
        )
    )(jnp.asarray(prior["positions"][s]))
    assert np.max(np.abs(f_lin - (-np.asarray(g_direct)))) < 1e-10


def test_c3_stem_sanitization_and_manybody_twin():
    """Verify C3 STEM sanitization has 0% motif drift, finite forces, and valid Many-Body Twin."""
    init_jax()
    stem_tr, _, _ = load_stem_split()
    sv_stem = build_stem_subvolume_bank(stem_tr, scale_to_ea_lattice=True, include_c_bulk=12)
    rep = sv_stem["sanitization_report"]
    assert rep["motif_drift_pct"] == 0.0
    assert rep["max_xy_shift_A"] <= 0.0401
    assert 0.45 <= rep["z_sic3_mean_A"] <= 0.70
    assert rep["z_sic4_mean_A"] <= 0.05
    assert np.all(np.isfinite(sv_stem["pos_3d"]))

    # Verify zero NaN forces across all sanitized subvolumes under U_EA
    def _max_f(p, sp, ni, nm, am):
        e_fn = lambda x: compute_ea_residual_basis_energies_nbr(x, sp, ni, nm, atom_mask=am)[0]
        return jnp.max(jnp.abs(jax.grad(e_fn)(p)))

    f_vals = jax.jit(jax.vmap(_max_f))(
        jnp.asarray(sv_stem["pos_3d"]),
        jnp.asarray(sv_stem["species"]),
        jnp.asarray(sv_stem["nbr_idx"]),
        jnp.asarray(sv_stem["nbr_mask"]),
        jnp.asarray(sv_stem["atom_mask"]),
    )
    assert np.all(np.isfinite(np.asarray(f_vals)))

    twin = generate_manybody_twin_dataset(n_frames=40, seed=101)
    assert np.all(np.isfinite(twin["frames_3d"]))
    assert np.all(np.isfinite(twin["forces_true_eV_A"]))
    assert twin["truth_meta"]["ea_baseline_force_rmse_eV_A"] > 0.4
