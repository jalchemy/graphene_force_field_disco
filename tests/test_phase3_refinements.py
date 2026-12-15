"""Unit, invariance, and synthetic recovery tests for Phase 3 v2 refinements, consensus, and dashboard."""

from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from gffd.compute import GRAPHENE_CC_A, init_jax
from gffd.dashboard import build_interactive_dashboard
from gffd.digital_twin import DigitalTwinParams, build_candidate_neighbors, compute_3d_energy_nbr
from gffd.methods.base import (
    DEFAULT_R_GRID,
    TrackResult,
    compute_sic3_network_stiffness_factor,
    morse_f,
    morse_u,
)
from gffd.methods.consensus import build_consensus_force_field
from gffd.methods.elastic_dipole import calibrate_graphene_dipole_factor
from gffd.methods.force_balance import extract_dynamometer_samples_v2
from gffd.methods.langevin_msm import run_track_f_v2
from gffd.methods.latent3d_symbolic import run_track_g_v2
from gffd.methods.score_matching import PhysicsResidualDSMNet


def test_compute_sic3_network_stiffness_factor():
    init_jax()
    fac = compute_sic3_network_stiffness_factor()
    assert np.isfinite(fac)
    # Parallel graphene rings + 3-body angular terms stiffen an embedded Si-C bond above bare Morse
    assert 1.0 < fac < 2.2


def test_track_c_v2_3body_equilibrium_removes_angular_bias():
    init_jax()
    a = GRAPHENE_CC_A
    a1 = np.array([np.sqrt(3.0) * a, 0.0, 0.0])
    a2 = np.array([0.5 * np.sqrt(3.0) * a, 1.5 * a, 0.0])
    pts = [ix * a1 + iy * a2 + np.array([0.0, b, 0.0]) for ix in range(7) for iy in range(7) for b in (0.0, a)]
    pos = np.array(pts, dtype=np.float64)
    pos -= pos.mean(axis=0)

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
    xy_rel, _ = jax.lax.scan(
        lambda x, _: (x + jnp.clip(-0.008 * grad_fn(x), -0.05, 0.05), None),
        pos0_2d,
        None,
        length=500,
    )
    xy_np = np.asarray(xy_rel)
    si_idx = int(np.where(sp == 1)[0][0])
    mids = np.zeros(len(sp), dtype=np.int32)
    mids[si_idx] = 11
    frame = {0: {"pos_A": xy_np, "species": sp, "si_quality_ok": np.ones(len(sp), dtype=bool), "motif_id": mids}}

    samp = extract_dynamometer_samples_v2(frame, cc_params=params, z_buckling_A=0.0, interior_only=False)
    assert len(samp["r_A"]) == 4
    f_true = morse_f(samp["r_A"], params.sic_r0, params.sic_de, params.sic_alpha)
    # With C-C-Si angular terms included in v2, radial bias drops <0.15 eV/A and transverse bias drops >10x vs v1 (only ~0.16 eV/A C-Si-C bending remains)
    assert np.max(np.abs(samp["f_eV_A"] - f_true)) < 0.15
    assert np.max(np.abs(samp["f_perp_eV_A"])) < 0.25


def test_track_d_v2_lattice_greens_calibration():
    init_jax()
    cal = calibrate_graphene_dipole_factor()
    assert cal["e2d_twin_eV_A2"] > 10.0
    assert 20.0 < cal["k_lat_twin_eV_A2"] < 57.22
    assert 42.0 <= cal["k_lat_dft_eV_A2"] <= 68.0


def test_track_e_v2_physics_residual_e2_equivariance_and_tails():
    init_jax()
    net = PhysicsResidualDSMNet(jax.random.PRNGKey(4))
    net = jax.tree_util.tree_map(
        lambda x: x.astype(jnp.float64) if hasattr(x, "dtype") and jnp.issubdtype(x.dtype, jnp.floating) else x,
        net,
    )
    rel = jnp.array([[1.62, 0.05], [-0.82, 1.40], [-0.80, -1.42], [0.0, 0.0]], dtype=jnp.float64)
    nsp = jnp.array([0, 0, 0, 0], dtype=jnp.int32)
    msk = jnp.array([True, True, True, False], dtype=bool)
    csp = jnp.array(1, dtype=jnp.int32)
    delta0 = jnp.array([0.03, -0.02], dtype=jnp.float64)
    sigma = jnp.array(0.035, dtype=jnp.float64)

    th = 1.25
    rot = jnp.array([[jnp.cos(th), -jnp.sin(th)], [jnp.sin(th), jnp.cos(th)]], dtype=jnp.float64)
    e0, g0 = jax.value_and_grad(lambda d: net(d, rel, nsp, msk, csp, sigma))(delta0)
    e1, g1 = jax.value_and_grad(lambda d: net(d, rel @ rot.T, nsp, msk, csp, sigma))(delta0 @ rot.T)

    assert np.isclose(float(e0), float(e1), atol=1e-10)
    assert np.allclose(np.asarray(g1), np.asarray(g0 @ rot.T), atol=1e-9)

    # Check repulsive wall when compressed (delta0=+0.35 toward C at +1.65 => r=1.30 A)
    # and attractive pull when stretched (delta0=-0.45 away from C => r=2.10 A)
    rel_1 = jnp.array([[1.65, 0.0]], dtype=jnp.float64)
    msk_1 = jnp.array([True], dtype=bool)
    nsp_1 = jnp.array([0], dtype=jnp.int32)
    _, g_short = jax.value_and_grad(lambda d: net(d, rel_1, nsp_1, msk_1, csp, sigma))(
        jnp.array([0.35, 0.0], dtype=jnp.float64)
    )
    assert float(g_short[0]) > 0.0
    _, g_long = jax.value_and_grad(lambda d: net(d, rel_1, nsp_1, msk_1, csp, sigma))(
        jnp.array([-0.45, 0.0], dtype=jnp.float64)
    )
    assert float(g_long[0]) < 0.0


def test_track_f_v2_ou_cage_variance_recovers_stiffness_with_long_dt():
    rng = np.random.default_rng(21)
    kbt = 0.20
    k_bond = 12.0  # eV/A^2 -> effective 2D radial spring for Si-C3 network ~ 1.5 * k_bond
    z_eff = 1.5
    sigma_loc = 0.038
    k_cage = z_eff * k_bond
    # 2D isotropic OU equilibrium variance per coordinate: var_x = kBT / k_cage
    std_eq = np.sqrt(kbt / k_cage)

    frames = {}
    c_pos = np.array([[1.65, 0.0], [-0.825, 1.43], [-0.825, -1.43]], dtype=np.float64)
    for t in range(45):
        pts, sp, mids = [], [], []
        for s_k in range(6):
            off = np.array([s_k * 12.0, 0.0])
            si_disp = rng.normal(0.0, std_eq, size=2) + rng.normal(0.0, sigma_loc, size=2)
            pts.append(off + si_disp)
            sp.append(1)
            mids.append(10 if (t + s_k) % 7 != 0 else 11)
            for nb in c_pos:
                pts.append(off + nb + rng.normal(0.0, 0.02, size=2))
                sp.append(0)
                mids.append(1)
        frames[t] = {
            "pos_A": np.array(pts, dtype=np.float64),
            "species": np.array(sp, dtype=np.int32),
            "si_quality_ok": np.ones(len(sp), dtype=bool),
            "motif_id": np.array(mids, dtype=np.int32),
        }

    train_f = {k: frames[k] for k in range(36)}
    val_f = {k: frames[k] for k in range(36, 45)}
    res = run_track_f_v2(train_f, val_f, "synthetic_ou", kbt_eff_eV=kbt, sigma_loc_A=sigma_loc)
    assert np.isfinite(res.k_sic_eV_A2)
    assert 6.0 < res.k_sic_eV_A2 < 24.0
    assert res.k_sic_err_eV_A2 is not None and res.k_sic_err_eV_A2 > 0.0
    assert "kramers_mean_eV" in res.extras


def test_track_g_v2_outlier_mixture_robust_to_ten_percent_outliers():
    rng = np.random.default_rng(42)
    r0_true, de_true, alpha_true, kbt = 1.76, 3.30, 1.60, 0.19
    z_true = 0.56
    r_grid = np.linspace(1.3, 2.3, 201)
    p3 = r_grid * np.exp(-morse_u(r_grid, r0_true, de_true, alpha_true) / kbt)
    p3 /= np.sum(p3)

    frames = {}
    for f in range(50):
        pts, sp, mids = [], [], []
        for off_x in [0.0, 10.0]:
            s_pos = np.array([off_x, 0.0])
            pts.append(s_pos)
            sp.append(1)
            mids.append(10)
            z_m = z_true + rng.normal(0.0, 0.03)
            r3_b = rng.choice(r_grid, size=3, p=p3)
            # Inject 10% severe outliers at r=2.35-2.65 A
            mask_out = rng.random(size=3) < 0.10
            r2_b = np.where(
                mask_out,
                rng.uniform(2.35, 2.65, size=3),
                np.sqrt(np.maximum(r3_b ** 2 - z_m ** 2, 1.1 ** 2)),
            )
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

    res = run_track_g_v2(frames, "synthetic_outliers", kbt_eff_eV=kbt, sigma_loc_A=0.025)
    assert abs(res.r0_sic_A - r0_true) < 0.06
    assert abs((res.buckling_z_A or 0.0) - z_true) < 0.12
    assert res.de_sic_eV > 2.0  # Should not collapse to 1.50 eV under heavy tails


def test_consensus_and_dashboard_generation(tmp_path: Path):
    r_g = DEFAULT_R_GRID.copy()
    v2_list = []
    for tid, r0, de, alpha, is3d in [
        ("track_A", 1.65, 3.0, 1.6, False),
        ("track_B", 1.76, 3.4, 1.75, True),
        ("track_C", 1.78, 3.2, 1.65, True),
        ("track_D", 1.75, 3.8, 1.50, True),
        ("track_G", 1.77, 3.5, 1.70, True),
    ]:
        u = morse_u(r_g, r0, de, alpha)
        f = morse_f(r_g, r0, de, alpha)
        v2_list.append(
            TrackResult(
                track_id=tid,
                name=tid,
                dataset="real_stem",
                is_3d_deprojected=is3d,
                temperature_free=False,
                r_grid_A=r_g,
                u_sic_eV=u,
                f_sic_eV_A=f,
                u_cc_eV=morse_u(r_g, GRAPHENE_CC_A, 5.2, 2.2),
                f_cc_eV_A=morse_f(r_g, GRAPHENE_CC_A, 5.2, 2.2),
                r0_sic_A=r0,
                k_sic_eV_A2=2.0 * de * alpha ** 2,
                de_sic_eV=de,
                fmax_sic_eV_A=float(np.max(-f)),
                r0_cc_A=GRAPHENE_CC_A,
                k_cc_eV_A2=50.0,
                de_cc_eV=5.2,
                buckling_z_A=0.58 if is3d else None,
                heldout_w1_sic_A=0.025,
                runtime_s=1.5,
                variant="v2",
                extras={"heldout_ks_sic": 0.08, "heldout_nll_sic": -1.2},
            )
        )

    cons, summary = build_consensus_force_field(v2_list, "real_stem")
    assert cons.track_id == "consensus_3d"
    assert cons.variant == "consensus"
    assert 1.74 < cons.r0_sic_A < 1.79
    assert cons.r0_sic_err_A is not None and cons.r0_sic_err_A > 0.0
    assert "projected_2d" in summary

    curves = {}
    for res in v2_list + [cons]:
        prefix = f"{res.dataset}_{res.track_id}_{res.variant}"
        curves[f"{prefix}_r"] = res.r_grid_A
        curves[f"{prefix}_u_sic"] = res.u_sic_eV
        curves[f"{prefix}_f_sic"] = res.f_sic_eV_A
        curves[f"{prefix}_u_cc"] = res.u_cc_eV
        curves[f"{prefix}_f_cc"] = res.f_cc_eV_A

    truth_curves = {
        "r_grid_A": r_g,
        "u_sic_true_eV": morse_u(r_g, 1.76, 3.5, 1.7),
        "f_sic_true_eV_A": morse_f(r_g, 1.76, 3.5, 1.7),
    }
    html_out = tmp_path / "dash.html"
    build_interactive_dashboard(
        records=[r.to_summary_dict() for r in v2_list + [cons]],
        curves_dict=curves,
        consensus_summary={"real_stem": summary, "digital_twin": summary},
        truth_dict={"params": {}},
        truth_curves=truth_curves,
        output_html=html_out,
    )
    text = html_out.read_text(encoding="utf-8")
    assert "Graphene Force-Field Discovery" in text
    assert "https://" not in text and "http://" not in text  # 100% self-contained zero-CDN
    assert "consensus_3d" in text
