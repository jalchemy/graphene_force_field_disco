"""Tests for JAX 3D Digital Twin potential gradients, E(3) symmetries, buckling, and MD."""

import jax
import jax.numpy as jnp
import numpy as np

from gffd.compute import init_jax
from gffd.digital_twin import (
    DigitalTwinParams,
    _relax_and_run_md_jax,
    build_candidate_neighbors,
    build_doped_graphene_patch,
    compute_3d_energy,
    compute_3d_energy_nbr,
)


def test_digital_twin_gradients_match_finite_differences():
    init_jax()
    pos = jnp.array(
        [
            [0.0, 0.0, 0.1],
            [1.45, 0.05, -0.05],
            [-0.72, 1.24, 0.02],
            [-0.70, -1.20, 0.48],
            [2.45, 1.15, 0.0],
        ],
        dtype=jnp.float64,
    )
    sp = jnp.array([1, 0, 0, 0, 0], dtype=jnp.int32)
    params = DigitalTwinParams()

    grad_ad = np.asarray(jax.grad(compute_3d_energy)(pos, sp, params))
    eps = 1e-6
    grad_fd = np.zeros_like(grad_ad)
    pos_np = np.asarray(pos)
    for i in range(pos_np.shape[0]):
        for d in range(3):
            p_plus = pos_np.copy()
            p_minus = pos_np.copy()
            p_plus[i, d] += eps
            p_minus[i, d] -= eps
            e_plus = float(compute_3d_energy(jnp.asarray(p_plus), sp, params))
            e_minus = float(compute_3d_energy(jnp.asarray(p_minus), sp, params))
            grad_fd[i, d] = (e_plus - e_minus) / (2.0 * eps)

    assert np.max(np.abs(grad_ad - grad_fd)) < 1e-6


def test_digital_twin_e3_invariance_and_force_equivariance():
    init_jax()
    pos = jnp.array(
        [
            [0.0, 0.0, 0.4],
            [1.50, 0.10, 0.0],
            [-0.75, 1.32, -0.05],
            [-0.70, -1.28, 0.03],
        ],
        dtype=jnp.float64,
    )
    sp = jnp.array([1, 0, 0, 0], dtype=jnp.int32)
    params = DigitalTwinParams()

    # Random orthogonal rotation R in SO(3) + translation t
    rng = np.random.default_rng(11)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    r_mat = jnp.asarray(q, dtype=jnp.float64)
    t_vec = jnp.array([3.2, -5.1, 1.7], dtype=jnp.float64)

    e0, g0 = jax.value_and_grad(compute_3d_energy)(pos, sp, params)
    pos_rot = pos @ r_mat.T + t_vec[None, :]
    e1, g1 = jax.value_and_grad(compute_3d_energy)(pos_rot, sp, params)

    f0 = -g0
    f1 = -g1
    assert np.isclose(float(e0), float(e1), atol=1e-10)
    assert np.allclose(np.asarray(f1), np.asarray(f0 @ r_mat.T), atol=1e-10)


def test_digital_twin_si_c3_buckles_and_md_stable():
    patch = build_doped_graphene_patch(nx_cells=8, ny_cells=7)
    params = DigitalTwinParams()
    pos_rel, frames_3d, e_min = _relax_and_run_md_jax(
        patch["positions_A"],
        patch["species"],
        patch["is_pinned"],
        params=params,
        n_relax_steps=250,
        n_equil_steps=100,
        n_frames=5,
        steps_per_frame=20,
    )
    assert np.isfinite(float(e_min))
    assert np.all(np.isfinite(frames_3d))

    sp = patch["species"]
    c_idx = np.where(sp == 0)[0]
    si_idx = np.where(sp == 1)[0]
    bucklings = []
    for s in si_idx:
        d3 = np.linalg.norm(pos_rel[c_idx] - pos_rel[s], axis=1)
        nbrs = c_idx[d3 < 2.25]
        if len(nbrs) == 3:
            bucklings.append(abs(pos_rel[s, 2] - np.mean(pos_rel[nbrs, 2])))
    assert len(bucklings) >= 2
    assert np.mean(bucklings) > 0.25


def test_neighbor_energy_matches_dense_energy():
    init_jax()
    patch = build_doped_graphene_patch(nx_cells=5, ny_cells=5)
    pos = patch["positions_A"]
    sp = patch["species"]
    params = DigitalTwinParams()
    nbr_idx, nbr_mask = build_candidate_neighbors(pos, r_skin=4.2)

    e_dense, g_dense = jax.value_and_grad(compute_3d_energy)(
        jnp.asarray(pos), jnp.asarray(sp), params
    )
    e_nbr, g_nbr = jax.value_and_grad(compute_3d_energy_nbr)(
        jnp.asarray(pos), jnp.asarray(sp), jnp.asarray(nbr_idx), jnp.asarray(nbr_mask), params
    )
    assert np.isclose(float(e_dense), float(e_nbr), atol=1e-10)
    assert np.allclose(np.asarray(g_dense), np.asarray(g_nbr), atol=1e-10)
