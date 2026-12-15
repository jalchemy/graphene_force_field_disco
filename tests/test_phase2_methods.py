"""Unit and synthetic ground-truth recovery tests for Phase 2 discovery tracks A-G."""

import jax
import jax.numpy as jnp
import numpy as np

from gffd.compute import GRAPHENE_CC_A, init_jax
from gffd.digital_twin import DigitalTwinParams, build_candidate_neighbors, compute_3d_energy_nbr
from gffd.methods.base import morse_f, morse_u
from gffd.methods.elastic_dipole import estimate_eshelby_dipole_from_displacements
from gffd.methods.force_balance import extract_dynamometer_samples
from gffd.methods.langevin_msm import build_reversible_msm
from gffd.methods.latent3d_symbolic import run_track_g
from gffd.methods.pmf_deconv import _fit_pmf_curve
from gffd.methods.score_matching import EquivariantPairAngleNet


def test_track_a_deconvolved_pmf_recovers_synthetic_morse():
    r_grid = np.linspace(1.0, 3.2, 221)
    r0_true, de_true, alpha_true, kbt = 1.68, 3.20, 1.55, 0.22
    sigma_loc = 0.038

    p_true = r_grid * np.exp(-morse_u(r_grid, r0_true, de_true, alpha_true) / kbt)
    p_true /= np.sum(p_true)
    rng = np.random.default_rng(12)
    samples = rng.choice(r_grid, size=4000, p=p_true) + rng.normal(0.0, np.sqrt(2.0) * sigma_loc, size=4000)

    g_phys, w_tilde, r_min, k_tilde = _fit_pmf_curve(samples, r_grid, sigma_loc_A=sigma_loc, r_lo=1.15, r_hi=2.15)
    assert np.all(np.isfinite(g_phys))
    assert np.all(np.isfinite(w_tilde))
    assert abs(r_min - r0_true) < 0.04
    k_est = k_tilde * kbt
    k_true = 2.0 * de_true * alpha_true ** 2
    assert 0.5 * k_true < k_est < 1.8 * k_true


def test_track_c_dynamometer_exact_mechanical_equilibrium():
    init_jax()
    a = GRAPHENE_CC_A
    a1 = np.array([np.sqrt(3.0) * a, 0.0, 0.0])
    a2 = np.array([0.5 * np.sqrt(3.0) * a, 1.5 * a, 0.0])
    pts = [ix * a1 + iy * a2 + np.array([0.0, b, 0.0]) for ix in range(7) for iy in range(7) for b in (0.0, a)]
    pos = np.array(pts, dtype=np.float64)
    pos -= pos.mean(axis=0)

    # Create planar Si-C4 divacancy at center so z=0 strictly (exact 2D equilibrium)
    c_a = int(np.argmin(np.linalg.norm(pos[:, :2], axis=1)))
    d_a = np.linalg.norm(pos[:, :2] - pos[c_a, :2], axis=1)
    c_b = int(np.where((d_a > 0.5) & (d_a < 1.6))[0][0])
    mid = 0.5 * (pos[c_a] + pos[c_b])
    pos[c_a] = mid
    sp = np.zeros(len(pos), dtype=np.int32)
    sp[c_a] = 1
    d_mid = np.linalg.norm(pos[:, :2] - mid[:2], axis=1)
    for nb in np.where((d_mid > 1.0) & (d_mid < 2.2))[0]:
        if nb not in (c_a, c_b):
            pos[nb, :2] = mid[:2] + 0.88 * (pos[nb, :2] - mid[:2])

    keep = np.ones(len(pos), dtype=bool)
    keep[c_b] = False
    pos = pos[keep]
    sp = sp[keep]
    is_pin = np.linalg.norm(pos[:, :2], axis=1) > 6.0

    params = DigitalTwinParams()
    nbr_idx, nbr_mask = build_candidate_neighbors(pos, r_skin=4.2)
    pos0_2d = jnp.asarray(pos[:, :2], dtype=jnp.float64)
    sp_j = jnp.asarray(sp)
    ni_j, nm_j = jnp.asarray(nbr_idx), jnp.asarray(nbr_mask)
    pin_j = jnp.asarray(is_pin[:, None], dtype=jnp.float64)

    def e_2d(xy):
        pos3 = jnp.concatenate([xy, jnp.zeros((xy.shape[0], 1))], axis=1)
        return compute_3d_energy_nbr(pos3, sp_j, ni_j, nm_j, params) + 0.5 * 5.0 * jnp.sum(pin_j * (xy - pos0_2d) ** 2)

    grad_fn = jax.jit(jax.grad(e_2d))
    xy_rel, _ = jax.lax.scan(lambda x, _: (x + jnp.clip(-0.008 * grad_fn(x), -0.05, 0.05), None), pos0_2d, None, length=400)
    xy_np = np.asarray(xy_rel)

    si_idx = int(np.where(sp == 1)[0][0])
    mids = np.zeros(len(sp), dtype=np.int32)
    mids[si_idx] = 11
    frame = {0: {"pos_A": xy_np, "species": sp, "si_quality_ok": np.ones(len(sp), dtype=bool), "motif_id": mids}}
    samp = extract_dynamometer_samples(frame, cc_params=params)
    assert len(samp["r_A"]) == 4

    # At relaxed equilibrium, dynamometer -F_Clat matches total Si interaction (pair + 3-body)
    # and agrees with the radial Morse pair force within the ~0.3 eV/A 3-body angular shift
    f_true = morse_f(samp["r_A"], params.sic_r0, params.sic_de, params.sic_alpha)
    assert np.max(np.abs(samp["f_eV_A"] - f_true)) < 0.35
    # Verify exact radial & transverse mechanical force balance when 3-body angles are zeroed
    params_2b_si = DigitalTwinParams(si_lambda=0.0, cc_lambda=0.0)
    def e_2d_2b(xy):
        pos3 = jnp.concatenate([xy, jnp.zeros((xy.shape[0], 1))], axis=1)
        return compute_3d_energy_nbr(pos3, sp_j, ni_j, nm_j, params_2b_si) + 0.5 * 5.0 * jnp.sum(pin_j * (xy - pos0_2d) ** 2)
    g2b = jax.jit(jax.grad(e_2d_2b))
    xy2, _ = jax.lax.scan(lambda x, _: (x + jnp.clip(-0.008 * g2b(x), -0.05, 0.05), None), pos0_2d, None, length=500)
    frame2 = {0: {"pos_A": np.asarray(xy2), "species": sp, "si_quality_ok": np.ones(len(sp), dtype=bool), "motif_id": mids}}
    samp2 = extract_dynamometer_samples(frame2, cc_params=params_2b_si)
    f_true2 = morse_f(samp2["r_A"], params_2b_si.sic_r0, params_2b_si.sic_de, params_2b_si.sic_alpha)
    assert np.max(np.abs(samp2["f_eV_A"] - f_true2)) < 0.03
    assert np.max(np.abs(samp2["f_perp_eV_A"])) < 0.03


def test_track_d_eshelby_dipole_recovers_analytic_strain():
    rng = np.random.default_rng(5)
    angles = rng.uniform(0, 2 * np.pi, size=80)
    radii = rng.uniform(1.5, 6.0, size=80)
    r_ideal = np.column_stack([radii * np.cos(angles), radii * np.sin(angles)])

    c_true = 0.14  # A^2
    u_hat = r_ideal / radii[:, None]
    u_disp = (c_true / radii[:, None]) * u_hat

    dip = estimate_eshelby_dipole_from_displacements(r_ideal, u_disp, mu_2d=9.107)
    assert np.isclose(dip["c_eshelby_A2"], c_true, rtol=1e-4)
    p_true = 2.0 * np.pi * 9.107 * c_true
    assert np.isclose(dip["p_iso_eV"], p_true, rtol=1e-4)


def test_track_e_equivariant_net_e2_invariance_and_equivariance():
    init_jax()
    net = EquivariantPairAngleNet(jax.random.PRNGKey(0))
    net = jax.tree_util.tree_map(lambda x: x.astype(jnp.float64) if hasattr(x, "dtype") and jnp.issubdtype(x.dtype, jnp.floating) else x, net)

    rel = jnp.array([[1.55, 0.1], [-0.8, 1.35], [-0.75, -1.4], [0.0, 0.0]], dtype=jnp.float64)
    nsp = jnp.array([0, 0, 0, 0], dtype=jnp.int32)
    msk = jnp.array([True, True, True, False], dtype=bool)
    csp = jnp.array(1, dtype=jnp.int32)
    delta0 = jnp.array([0.04, -0.03], dtype=jnp.float64)

    th = 0.93
    rot = jnp.array([[jnp.cos(th), -jnp.sin(th)], [jnp.sin(th), jnp.cos(th)]], dtype=jnp.float64)

    e0, g0 = jax.value_and_grad(lambda d: net(d, rel, nsp, msk, csp))(delta0)
    e1, g1 = jax.value_and_grad(lambda d: net(d, rel @ rot.T, nsp, msk, csp))(delta0 @ rot.T)

    assert np.isclose(float(e0), float(e1), atol=1e-10)
    assert np.allclose(np.asarray(g1), np.asarray(g0 @ rot.T), atol=1e-9)


def test_track_f_msm_reversibility_and_stochasticity():
    rng = np.random.default_rng(3)
    frames = {}
    for t in range(12):
        # 4 Si atoms hopping smoothly between motifs 10, 11, 12
        pos = np.array([[0.0, 0.0], [5.0, 0.0], [0.0, 5.0], [5.0, 5.0]]) + rng.normal(0, 0.05, size=(4, 2))
        sp = np.ones(4, dtype=np.int32)
        mids = rng.choice([10, 11, 12], size=4)
        frames[t] = {"pos_A": pos, "species": sp, "si_quality_ok": np.ones(4, dtype=bool), "motif_id": mids}

    msm = build_reversible_msm(frames, kbt_eff_eV=0.20)
    t_mat = np.array(msm["transition_matrix"])
    pi = np.array(msm["stationary_pi"])
    assert np.allclose(t_mat.sum(axis=1), 1.0, atol=1e-10)
    assert np.isclose(pi.sum(), 1.0, atol=1e-10)
    # Detailed balance check: pi_i T_ij == pi_j T_ji
    flux = pi[:, None] * t_mat
    assert np.allclose(flux, flux.T, atol=1e-10)


def test_track_g_latent3d_recovers_synthetic_buckling_and_r0():
    rng = np.random.default_rng(17)
    r0_true, de_true, alpha_true, kbt = 1.76, 3.20, 1.55, 0.18
    z_true = 0.58
    r_grid = np.linspace(1.3, 2.3, 201)
    p3 = r_grid * np.exp(-morse_u(r_grid, r0_true, de_true, alpha_true) / kbt)
    p3 /= np.sum(p3)

    frames = {}
    for f in range(40):
        # 2 Si-C3 sites per frame
        pts, sp, mids = [], [], []
        for si_k, off_x in enumerate([0.0, 10.0]):
            s_pos = np.array([off_x, 0.0])
            pts.append(s_pos)
            sp.append(1)
            mids.append(10)
            z_m = z_true + rng.normal(0.0, 0.04)
            r3_b = rng.choice(r_grid, size=3, p=p3)
            r2_b = np.sqrt(np.maximum(r3_b ** 2 - z_m ** 2, 1.1 ** 2))
            for k_ang, ang in enumerate([0.0, 2.094, 4.189]):
                pts.append(s_pos + r2_b[k_ang] * np.array([np.cos(ang), np.sin(ang)]))
                sp.append(0)
                mids.append(1)
        frames[f] = {
            "pos_A": np.array(pts, dtype=np.float64),
            "species": np.array(sp, dtype=np.int32),
            "si_quality_ok": np.ones(len(sp), dtype=bool),
            "motif_id": np.array(mids, dtype=np.int32),
        }

    res = run_track_g(frames, "synthetic_3d", kbt_eff_eV=kbt, sigma_loc_A=0.02)
    assert abs(res.r0_sic_A - r0_true) < 0.05
    assert abs((res.buckling_z_A or 0.0) - z_true) < 0.10
