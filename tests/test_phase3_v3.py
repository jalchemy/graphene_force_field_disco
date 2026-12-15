"""Unit and physics tests for v3 track improvements and cumulative consensus timing."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from gffd.compute import GRAPHENE_CC_A, init_jax
from gffd.methods.base import (
    DEFAULT_R_GRID,
    TrackResult,
    compute_sic3_cage_compliance_factor,
    morse_f,
    morse_u,
)
from gffd.methods.consensus import (
    build_consensus_force_field_v3,
    compute_parameter_specific_twin_weights,
)
from gffd.methods.elastic_dipole import estimate_eshelby_multipole_v3
from gffd.methods.score_matching import SmoothPhysicsDSMNet


def test_sic3_cage_compliance_factor():
    init_jax()
    c_cage = compute_sic3_cage_compliance_factor()
    assert np.isfinite(c_cage)
    # Collective relaxation of 3 C neighbors makes cage softer than single-bond stiffness (ratio < 1)
    assert 0.10 < c_cage < 0.95


def test_track_d_v3_multipole_recovers_1_over_r_with_core_term():
    rng = np.random.default_rng(19)
    angles = rng.uniform(0, 2 * np.pi, size=100)
    radii = rng.uniform(2.1, 7.0, size=100)
    r_ideal = np.column_stack([radii * np.cos(angles), radii * np.sin(angles)])

    c_true = 0.13
    d_true = -0.18  # core r^-3 term that would bias a pure 1/r fit
    u_hat = r_ideal / radii[:, None]
    u_rad = c_true / radii + d_true / (radii ** 3)
    u_disp = u_rad[:, None] * u_hat

    dip = estimate_eshelby_multipole_v3(r_ideal, u_disp, mu_2d=9.1)
    assert np.isclose(dip["c_eshelby_A2"], c_true, atol=1e-4)
    assert np.isclose(dip["d_core_A4"], d_true, atol=5e-4)


def test_track_e_v3_smooth_net_equivariance_and_continuity():
    init_jax()
    net = SmoothPhysicsDSMNet(jax.random.PRNGKey(7))
    net = jax.tree_util.tree_map(
        lambda x: x.astype(jnp.float64) if hasattr(x, "dtype") and jnp.issubdtype(x.dtype, jnp.floating) else x,
        net,
    )
    rel = jnp.array([[1.62, 0.05], [-0.82, 1.40], [-0.80, -1.42], [0.0, 0.0]], dtype=jnp.float64)
    nbr_shift = jnp.zeros_like(rel)
    nsp = jnp.array([0, 0, 0, 0], dtype=jnp.int32)
    msk = jnp.array([True, True, True, False], dtype=bool)
    csp = jnp.array(1, dtype=jnp.int32)
    delta0 = jnp.array([0.04, -0.02], dtype=jnp.float64)
    sigma = jnp.array(0.035, dtype=jnp.float64)

    th = 0.77
    rot = jnp.array([[jnp.cos(th), -jnp.sin(th)], [jnp.sin(th), jnp.cos(th)]], dtype=jnp.float64)
    e0, g0 = jax.value_and_grad(lambda d: net(d, rel, nsp, msk, csp, sigma, nbr_shift))(delta0)
    e1, g1 = jax.value_and_grad(lambda d: net(d, rel @ rot.T, nsp, msk, csp, sigma, nbr_shift))(delta0 @ rot.T)

    assert np.isclose(float(e0), float(e1), atol=1e-10)
    assert np.allclose(np.asarray(g1), np.asarray(g0 @ rot.T), atol=1e-9)


def test_consensus_v3_parameter_weights_and_cumulative_timing():
    r_g = DEFAULT_R_GRID.copy()
    v3_list = []
    # Track A (2s), B (8s), C (1s), D (0.5s, placeholder De=3.20), G (1.5s)
    specs = [
        ("track_A", 1.59, 3.1, 1.6, False, 2.0, False),
        ("track_B", 1.76, 3.25, 1.55, True, 8.0, False),
        ("track_C", 1.78, 3.10, 1.50, True, 1.0, True),
        ("track_D", 1.75, 3.20, 1.50, True, 0.5, True),
        ("track_G", 1.77, 3.30, 1.60, True, 1.5, False),
    ]
    for tid, r0, de, al, is3d, t_s, tfree in specs:
        u = morse_u(r_g, r0, de, al)
        f = morse_f(r_g, r0, de, al)
        tr = TrackResult(
            track_id=tid,
            name=tid,
            dataset="digital_twin",
            is_3d_deprojected=is3d,
            temperature_free=tfree,
            r_grid_A=r_g,
            u_sic_eV=u,
            f_sic_eV_A=f,
            u_cc_eV=morse_u(r_g, GRAPHENE_CC_A, 5.2, 2.2),
            f_cc_eV_A=morse_f(r_g, GRAPHENE_CC_A, 5.2, 2.2),
            r0_sic_A=r0,
            k_sic_eV_A2=2.0 * de * al ** 2,
            de_sic_eV=de,
            fmax_sic_eV_A=float(0.5 * de * al),
            r0_cc_A=GRAPHENE_CC_A,
            k_cc_eV_A2=50.0,
            de_cc_eV=5.2,
            buckling_z_A=0.65 if is3d else None,
            heldout_w1_sic_A=0.03,
            twin_r0_err_A=abs(r0 - 1.76),
            twin_k_rel_err=0.10,
            twin_force_rmse_eV_A=1.0,
            runtime_s=t_s,
            self_runtime_s=t_s,
            variant="v3",
        )
        v3_list.append(tr)

    pw = compute_parameter_specific_twin_weights(v3_list)
    assert "track_D" not in pw["de"]
    assert "track_D" in pw["r0"]

    cons, summary = build_consensus_force_field_v3(v3_list, "digital_twin", twin_param_weights=pw)
    assert cons.variant == "consensus_v3"
    # Cumulative runtime MUST exceed every individual track and equal sum(A+B+C+D+G) + agg >= 13.0 s
    assert cons.runtime_s >= 13.0
    assert cons.self_runtime_s is not None and cons.self_runtime_s < 1.0
    assert summary["pipeline_runtime_s"] >= 13.0
