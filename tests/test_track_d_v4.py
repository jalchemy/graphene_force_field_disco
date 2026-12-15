"""Unit and physics tests for Track D v4 (bond-order + angular) & streaming discovery."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from gffd.compute import init_jax
from gffd.digital_twin import (
    DigitalTwinParams,
    build_candidate_neighbors,
    build_doped_graphene_patch,
    compute_3d_energy,
    compute_3d_energy_nbr,
)
from gffd.methods.base import load_digital_twin_blind, score_against_twin
from gffd.methods.elastic_dipole import _align_ideal_lattice_to_outer_shell
from gffd.methods.eshelby_bondorder import (
    _align_ideal_lattice_fast,
    effective_bond_props,
    morse_bo_f,
    morse_bo_u,
    run_track_d_v4,
    run_track_d_v4_streaming,
    run_track_d_v4_tfree,
)


def test_bond_order_energy_matches_nbr_and_autograd():
    init_jax()
    patch = build_doped_graphene_patch(seed=7)
    pos = jnp.asarray(patch["positions_A"], dtype=jnp.float64)
    sp = jnp.asarray(patch["species"], dtype=jnp.int32)
    ni, nm = build_candidate_neighbors(patch["positions_A"], r_skin=3.2)
    ni_j, nm_j = jnp.asarray(ni, dtype=jnp.int32), jnp.asarray(nm, dtype=bool)

    params = DigitalTwinParams(
        sic_r0=1.76,
        sic_de=3.55,
        sic_alpha=1.40,
        si_lambda=1.80,
        si_cos0=-0.40,
        sic_gamma_bo=-0.10,
        si_c4_angular_scale=0.15,
    )

    e_dense, g_dense = jax.value_and_grad(compute_3d_energy)(pos, sp, params)
    e_nbr, g_nbr = jax.value_and_grad(compute_3d_energy_nbr)(pos, sp, ni_j, nm_j, params)
    assert np.isclose(float(e_dense), float(e_nbr), rtol=1e-10, atol=1e-10)
    assert np.allclose(np.asarray(g_dense), np.asarray(g_nbr), atol=1e-9)

    # Central finite difference check on one Si atom z-coordinate
    si_i = int(np.where(patch["species"] == 1)[0][0])
    eps = 1e-5
    p_plus = np.asarray(pos).copy()
    p_plus[si_i, 2] += eps
    p_minus = np.asarray(pos).copy()
    p_minus[si_i, 2] -= eps
    fd = (
        float(compute_3d_energy_nbr(jnp.asarray(p_plus), sp, ni_j, nm_j, params))
        - float(compute_3d_energy_nbr(jnp.asarray(p_minus), sp, ni_j, nm_j, params))
    ) / (2.0 * eps)
    assert np.isclose(float(g_nbr[si_i, 2]), fd, rtol=1e-5, atol=1e-5)

    # Mirror inversion symmetry E(+z) == E(-z)
    p_flip = np.asarray(pos).copy()
    p_flip[:, 2] *= -1.0
    e_flip = float(compute_3d_energy_nbr(jnp.asarray(p_flip), sp, ni_j, nm_j, params))
    assert np.isclose(float(e_nbr), e_flip, atol=1e-10)


def test_bond_order_pair_formulas_exact():
    r_eq, de_eff, k_eff = effective_bond_props(1.76, 3.5, 1.5, -0.09, 4.0)
    r_grid = np.linspace(r_eq - 1e-4, r_eq + 1e-4, 3)
    u = morse_bo_u(r_grid, 1.76, 3.5, 1.5, gamma_bo=-0.09, z_coord=4.0)
    f = morse_bo_f(r_grid, 1.76, 3.5, 1.5, gamma_bo=-0.09, z_coord=4.0)
    assert np.isclose(f[1], 0.0, atol=1e-8)
    assert np.isclose(u[1], -de_eff, atol=1e-8)
    k_num = (u[0] + u[2] - 2.0 * u[1]) / (1e-4 ** 2)
    assert np.isclose(k_eff, k_num, rtol=1e-4)


def test_fast_fourier_alignment_matches_baseline():
    train_frames, _, _, _ = load_digital_twin_blind()
    rec = train_frames[0]
    pos, sp, mids = rec["pos_A"], rec["species"], rec["motif_id"]
    c_pos = pos[sp == 0]
    s = int(np.where((sp == 1) & (mids == 10))[0][0])
    near = (c_pos - pos[s][None, :])
    near = near[np.linalg.norm(near, axis=1) <= 9.0]
    a_slow = _align_ideal_lattice_to_outer_shell(near)
    a_fast = _align_ideal_lattice_fast(near, r_excl_center=0.50)
    assert a_slow is not None and a_fast is not None
    # Displacements should match closely across shared inner sites
    assert abs(np.median(a_slow[1]) - np.median(a_fast[1])) < 0.02


def test_track_d_v4_and_tfree_recover_digital_twin_and_stream():
    dt_train, _, truth, truth_c = load_digital_twin_blind()

    res_v4 = run_track_d_v4(dt_train, "digital_twin", kbt_eff_eV=0.0819)
    res_tf = run_track_d_v4_tfree(dt_train, "digital_twin", n_bootstrap=10)

    for res in (res_v4, res_tf):
        assert res.is_3d_deprojected is True
        assert res.r0_sic_err_A is not None and res.r0_sic_err_A > 0.0
        assert res.k_sic_err_eV_A2 is not None and res.k_sic_err_eV_A2 > 0.0
        assert "manybody_params" in res.extras
        r0_err, k_rel_err, f_rmse = score_against_twin(res, truth, truth_c)
        assert r0_err < 0.04
        assert k_rel_err < 0.22
        assert f_rmse < 0.60

    assert res_tf.temperature_free is True
    assert res_tf.kbt_eff_eV is None

    # Streaming prefix test on first 5 frames
    sub_frames = {k: dt_train[k] for k in sorted(dt_train.keys())[:5]}
    stream = run_track_d_v4_streaming(sub_frames, "digital_twin", kbt_eff_eV=0.0819)
    hv4 = stream["history_v4"]
    assert len(hv4) == 5
    counts = [h["n_c3_sites"] for h in hv4]
    assert all(counts[i] <= counts[i + 1] for i in range(len(counts) - 1))
    assert np.all(np.isfinite(hv4[-1]["u_z3_eV"]))
