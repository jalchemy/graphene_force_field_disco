"""Track G: Hierarchical Latent-z 3D-Buckling Bayesian Inversion & Symbolic Law Discovery."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import least_squares, minimize
from scipy.spatial import cKDTree
from sklearn.linear_model import LassoCV

from gffd.compute import init_jax
from gffd.digital_twin import DigitalTwinParams
from gffd.methods.base import (
    DEFAULT_R_GRID,
    TrackResult,
    mie_u,
    morse_f,
    morse_u,
)


def _extract_sic3_and_sic4_bond_sets(
    frames: dict[int, dict[str, np.ndarray]],
    r_cut: float = 2.15,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract (M3, 3) 2D bond arrays for Si-C3_interior and (M4, 4) for Si-C4_interior."""
    b3_list, b4_list = [], []
    for fidx in sorted(frames.keys()):
        rec = frames[fidx]
        pos = rec["pos_A"]
        sp = rec["species"]
        mids = rec["motif_id"]
        c_pos = pos[sp == 0]
        if len(c_pos) < 4:
            continue
        tc = cKDTree(c_pos)

        for s in np.where((sp == 1) & (mids == 10))[0]:
            nbrs = tc.query_ball_point(pos[s], r=r_cut)
            d = np.sort(np.linalg.norm(c_pos[nbrs] - pos[s][None, :], axis=1))
            d = d[d > 0.7]
            if len(d) == 3:
                b3_list.append(d)

        for s in np.where((sp == 1) & (mids == 11))[0]:
            nbrs = tc.query_ball_point(pos[s], r=r_cut)
            d = np.sort(np.linalg.norm(c_pos[nbrs] - pos[s][None, :], axis=1))
            d = d[d > 0.7]
            if len(d) == 4:
                b4_list.append(d)

    b3 = np.asarray(b3_list, dtype=np.float64) if b3_list else np.empty((0, 3), dtype=np.float64)
    b4 = np.asarray(b4_list, dtype=np.float64) if b4_list else np.empty((0, 4), dtype=np.float64)
    return b3, b4


def _symbolic_force_discovery(
    r_eval: np.ndarray,
    f_target: np.ndarray,
    r0_center: float,
) -> dict[str, Any]:
    """Compare closed-form potentials and sparse SINDy-basis regression by BIC."""
    well = (r_eval >= 1.32) & (r_eval <= 2.15)
    rw = r_eval[well]
    fw = f_target[well]
    n = len(rw)

    # 1. Sparse SINDy-style physical basis on force F(r)
    dr = rw - r0_center
    basis = np.column_stack(
        [
            rw ** (-13),
            rw ** (-7),
            rw ** (-5),
            rw ** (-3),
            dr,
            dr ** 2,
            np.exp(-1.55 * dr),
        ]
    )
    basis_names = ["r^-13", "r^-7", "r^-5", "r^-3", "(r-r0)", "(r-r0)^2", "exp(-1.55(r-r0))"]
    col_scale = np.std(basis, axis=0) + 1e-8
    lasso = LassoCV(cv=5, max_iter=5000, random_state=42).fit(basis / col_scale, fw)
    coefs = lasso.coef_ / col_scale
    intercept = float(lasso.intercept_)
    f_sindy = basis @ coefs + intercept
    rss_sindy = float(np.sum((f_sindy - fw) ** 2))
    k_sindy = int(np.sum(np.abs(coefs) > 1e-4)) + 1
    bic_sindy = n * np.log(max(rss_sindy / n, 1e-12)) + k_sindy * np.log(n)

    active_terms = [
        f"{c:+.3f}*{name}" for c, name in zip(coefs, basis_names) if abs(c) > 1e-4
    ]
    formula_str = f"F(r) = {intercept:+.3f} " + " ".join(active_terms)

    # 2. LJ(12,6) force
    def lj_f(r, r0, eps):
        return 12.0 * eps * ((r0 / r) ** 12 - (r0 / r) ** 6) / r

    out_lj = least_squares(lambda p: lj_f(rw, p[0], p[1]) - fw, x0=[r0_center, 3.0], bounds=([1.3, 0.2], [2.1, 15.0]))
    bic_lj = n * np.log(max(float(np.sum(out_lj.fun ** 2)) / n, 1e-12)) + 2 * np.log(n)

    # 3. Morse force
    out_m = least_squares(
        lambda p: morse_f(rw, p[0], p[1], p[2]) - fw,
        x0=[r0_center, 3.2, 1.55],
        bounds=([1.3, 0.4, 0.5], [2.1, 12.0, 4.5]),
    )
    bic_m = n * np.log(max(float(np.sum(out_m.fun ** 2)) / n, 1e-12)) + 3 * np.log(n)

    # 4. Mie(m, n) force
    def mie_f_loc(r, r0, de, m, n_e):
        ms = np.maximum(m, n_e + 0.5)
        return (de * ms * n_e / (ms - n_e)) * ((r0 / r) ** ms - (r0 / r) ** n_e) / r

    out_mie = least_squares(
        lambda p: mie_f_loc(rw, p[0], p[1], p[2], p[3]) - fw,
        x0=[r0_center, 3.2, 8.0, 4.0],
        bounds=([1.3, 0.4, 4.5, 1.5], [2.1, 12.0, 16.0, 8.0]),
    )
    bic_mie = n * np.log(max(float(np.sum(out_mie.fun ** 2)) / n, 1e-12)) + 4 * np.log(n)

    # 5. Buckingham force
    def buck_f(r, a, b, c):
        return a * b * np.exp(-b * r) - 6.0 * c / (r ** 7)

    out_b = least_squares(
        lambda p: buck_f(rw, p[0], p[1], p[2]) - fw,
        x0=[800.0, 3.2, 25.0],
        bounds=([10.0, 1.0, 0.5], [1e5, 8.0, 500.0]),
    )
    bic_b = n * np.log(max(float(np.sum(out_b.fun ** 2)) / n, 1e-12)) + 3 * np.log(n)

    return {
        "bic_table": {
            "morse": float(bic_m),
            "mie": float(bic_mie),
            "buckingham": float(bic_b),
            "lennard_jones_12_6": float(bic_lj),
            "sindy_sparse": float(bic_sindy),
        },
        "sindy_formula": formula_str,
        "mie_params": {
            "r0": float(out_mie.x[0]),
            "de": float(out_mie.x[1]),
            "m": float(out_mie.x[2]),
            "n": float(out_mie.x[3]),
        },
        "mie_u_preview": mie_u(DEFAULT_R_GRID, *out_mie.x).tolist(),
    }


def run_track_g(
    train_frames: dict[int, dict[str, np.ndarray]],
    dataset_name: str,
    kbt_eff_eV: float,
    sigma_loc_A: float = 0.038,
    reference_f_sic: np.ndarray | None = None,
) -> TrackResult:
    """Run Track G: Hierarchical Latent-z 3D-Buckling Bayesian Inversion + Symbolic Discovery."""
    init_jax()
    b3_np, b4_np = _extract_sic3_and_sic4_bond_sets(train_frames)
    r = DEFAULT_R_GRID
    cc_ref = DigitalTwinParams()

    # Effective thermal + localization variance scale for 1D bond density
    kbt_j = jnp.array(max(kbt_eff_eV, 0.05), dtype=jnp.float64)
    sig_eff = float(np.sqrt(2.0 * sigma_loc_A ** 2 + 0.03 ** 2))
    z_grid = jnp.linspace(0.0, 1.05, 55, dtype=jnp.float64)
    r_quad = jnp.linspace(1.15, 2.55, 141, dtype=jnp.float64)
    dr_quad = float(r_quad[1] - r_quad[0])

    b3_j = jnp.asarray(b3_np, dtype=jnp.float64)
    b4_j = jnp.asarray(b4_np, dtype=jnp.float64)

    def neg_log_posterior(theta: jax.Array) -> jax.Array:
        r0, log_de, alpha, z0, log_sz = theta
        de = jnp.exp(log_de)
        sz = jnp.exp(log_sz)

        # Effective temperature broadened by localization noise: kBT_obs ~ kBT + 0.5 * k * sigma_loc^2
        k_bond = 2.0 * de * alpha ** 2
        kbt_obs = kbt_j + 0.5 * k_bond * (sig_eff ** 2)

        def u_3d(d: jax.Array) -> jax.Array:
            return de * (1.0 - jnp.exp(-alpha * (d - r0))) ** 2 - de

        # Partition function Z(theta) over r_quad
        log_w_quad = -u_3d(r_quad) / kbt_obs + jnp.log(r_quad)
        max_lw = jnp.max(log_w_quad)
        log_z_part = max_lw + jnp.log(jnp.sum(jnp.exp(log_w_quad - max_lw)) * dr_quad)

        nll = jnp.array(0.0, dtype=jnp.float64)

        # Si-C3: marginalize over latent buckling height z_m in z_grid
        if len(b3_np) > 0:
            # r_3d shape: (M3, 3, Z)
            r3_mat = jnp.sqrt(b3_j[:, :, None] ** 2 + z_grid[None, None, :] ** 2)
            # 2D->3D Jacobian r_2d / r_3d plus 3D Morse Boltzmann density
            log_p_bonds = jnp.sum(
                -u_3d(r3_mat) / kbt_obs + jnp.log(b3_j[:, :, None]) - log_z_part,
                axis=1,
            )  # (M3, Z)
            log_pz = -0.5 * ((z_grid - z0) / sz) ** 2 - jnp.log(sz)
            log_pz = log_pz - jax.scipy.special.logsumexp(log_pz)
            log_marg = jax.scipy.special.logsumexp(log_p_bonds + log_pz[None, :], axis=1)
            nll = nll - jnp.sum(log_marg)

        # Si-C4: planar (z = 0)
        if len(b4_np) > 0:
            log_p4 = jnp.sum(-u_3d(b4_j) / kbt_obs + jnp.log(b4_j) - log_z_part, axis=1)
            # Weight planar sites moderately (often strained divacancies)
            nll = nll - 0.5 * jnp.sum(log_p4)

        # Weak physically informed Gaussian priors (resolves De vs T_eff partial degeneracy)
        prior_nll = (
            0.5 * ((de - 3.25) / 0.85) ** 2
            + 0.5 * ((alpha - 1.55) / 0.55) ** 2
            + 0.5 * ((z0 - 0.58) / 0.25) ** 2
            + 0.5 * ((sz - 0.14) / 0.10) ** 2
        )
        return nll + prior_nll

    val_and_grad = jax.jit(jax.value_and_grad(neg_log_posterior))
    hess_fn = jax.jit(jax.hessian(neg_log_posterior))

    x0 = np.array([1.75, np.log(3.2), 1.55, 0.58, np.log(0.14)], dtype=np.float64)
    bounds = [(1.55, 1.98), (np.log(1.5), np.log(6.0)), (0.9, 2.5), (0.15, 0.90), (np.log(0.05), np.log(0.35))]

    opt = minimize(
        lambda x: tuple(np.asarray(v) for v in val_and_grad(jnp.asarray(x, dtype=jnp.float64))),
        x0=x0,
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
    )
    th_map = opt.x
    r0_map = float(th_map[0])
    de_map = float(np.exp(th_map[1]))
    al_map = float(th_map[2])
    z0_map = float(th_map[3])
    sz_map = float(np.exp(th_map[4]))
    k_map = 2.0 * de_map * (al_map ** 2)

    # Laplace posterior covariance via JAX Hessian
    h_mat = np.asarray(hess_fn(jnp.asarray(th_map, dtype=jnp.float64)))
    cov = np.linalg.pinv(h_mat + 1e-4 * np.eye(len(th_map)))
    std_th = np.sqrt(np.maximum(np.diag(cov), 0.0))
    r0_err = float(std_th[0])
    de_err = float(de_map * std_th[1])
    # Error propagation for k = 2 * de * alpha^2
    grad_k = np.array([0.0, k_map, 4.0 * de_map * al_map, 0.0, 0.0])
    k_err = float(np.sqrt(max(grad_k @ cov @ grad_k, 0.0)))

    # Posterior mean buckling per Si-C3 site
    site_z_means = []
    if len(b3_np) > 0:
        k_bond = 2.0 * de_map * al_map ** 2
        kbt_obs = float(kbt_j) + 0.5 * k_bond * (sig_eff ** 2)
        zg = np.asarray(z_grid)
        r3 = np.sqrt(b3_np[:, :, None] ** 2 + zg[None, None, :] ** 2)
        lp = np.sum(-morse_u(r3, r0_map, de_map, al_map) / kbt_obs + np.log(b3_np[:, :, None]), axis=1)
        lp += -0.5 * ((zg - z0_map) / sz_map) ** 2
        lp -= np.max(lp, axis=1, keepdims=True)
        pz = np.exp(lp)
        pz /= np.sum(pz, axis=1, keepdims=True)
        site_z_means = (pz @ zg).tolist()

    u_sic = morse_u(r, r0_map, de_map, al_map)
    f_sic = morse_f(r, r0_map, de_map, al_map)
    f_sym_target = reference_f_sic if reference_f_sic is not None else f_sic
    symbolic = _symbolic_force_discovery(r, f_sym_target, r0_center=r0_map if reference_f_sic is None else float(r[np.argmin(np.abs(f_sym_target[30:110])) + 30]))

    u_cc = morse_u(r, cc_ref.cc_r0, cc_ref.cc_de, cc_ref.cc_alpha)
    f_cc = morse_f(r, cc_ref.cc_r0, cc_ref.cc_de, cc_ref.cc_alpha)

    return TrackResult(
        track_id="track_G",
        name="Latent-3D Bayesian + Symbolic",
        dataset=dataset_name,
        is_3d_deprojected=True,
        temperature_free=False,
        r_grid_A=r,
        u_sic_eV=u_sic,
        f_sic_eV_A=f_sic,
        u_cc_eV=u_cc,
        f_cc_eV_A=f_cc,
        r0_sic_A=r0_map,
        k_sic_eV_A2=k_map,
        de_sic_eV=de_map,
        fmax_sic_eV_A=float(0.5 * de_map * al_map),
        r0_cc_A=cc_ref.cc_r0,
        k_cc_eV_A2=float(2.0 * cc_ref.cc_de * cc_ref.cc_alpha ** 2),
        de_cc_eV=cc_ref.cc_de,
        kbt_eff_eV=kbt_eff_eV,
        buckling_z_A=z0_map,
        r0_sic_err_A=r0_err,
        k_sic_err_eV_A2=k_err,
        de_sic_err_eV=de_err,
        extras={
            "n_sic3_sites": len(b3_np),
            "n_sic4_sites": len(b4_np),
            "buckling_sigma_z_A": sz_map,
            "site_posterior_z_mean_A": float(np.mean(site_z_means)) if site_z_means else z0_map,
            "symbolic_discovery": symbolic,
        },
    )


def run_track_g_v2(
    train_frames: dict[int, dict[str, np.ndarray]],
    dataset_name: str,
    kbt_eff_eV: float,
    sigma_loc_A: float = 0.038,
    reference_f_sic: np.ndarray | None = None,
    outlier_eps: float = 0.05,
) -> TrackResult:
    """Run Track G v2: 5%-outlier mixture + inferred strain broadening for robust 3D MAP & Laplace UQ."""
    init_jax()
    b3_np, b4_np = _extract_sic3_and_sic4_bond_sets(train_frames)
    r = DEFAULT_R_GRID
    cc_ref = DigitalTwinParams()

    kbt_j = jnp.array(max(kbt_eff_eV, 0.05), dtype=jnp.float64)
    z_grid = jnp.linspace(0.0, 1.05, 55, dtype=jnp.float64)
    r_quad = jnp.linspace(1.15, 2.55, 141, dtype=jnp.float64)
    dr_quad = float(r_quad[1] - r_quad[0])

    b3_j = jnp.asarray(b3_np, dtype=jnp.float64)
    b4_j = jnp.asarray(b4_np, dtype=jnp.float64)
    p_out = outlier_eps / 1.10  # Uniform over [1.1, 2.2] A

    def neg_log_posterior(theta: jax.Array) -> jax.Array:
        r0, log_de, alpha, z0, log_sz, log_s_strain = theta
        de = jnp.exp(log_de)
        sz = jnp.exp(log_sz)
        s_strain = jnp.exp(log_s_strain)

        k_bond = 2.0 * de * alpha ** 2
        sig_tot2 = 2.0 * (sigma_loc_A ** 2) + s_strain ** 2
        kbt_obs = kbt_j + 0.5 * k_bond * sig_tot2

        def u_3d(d: jax.Array) -> jax.Array:
            return de * (1.0 - jnp.exp(-alpha * (d - r0))) ** 2 - de

        log_w_quad = -u_3d(r_quad) / kbt_obs + jnp.log(r_quad)
        max_lw = jnp.max(log_w_quad)
        log_z_part = max_lw + jnp.log(jnp.sum(jnp.exp(log_w_quad - max_lw)) * dr_quad)

        nll = jnp.array(0.0, dtype=jnp.float64)

        if len(b3_np) > 0:
            r3_mat = jnp.sqrt(b3_j[:, :, None] ** 2 + z_grid[None, None, :] ** 2)
            # Per-bond mixture likelihood: (1 - eps) * p_3d + eps * p_out
            log_p3_bond = -u_3d(r3_mat) / kbt_obs + jnp.log(b3_j[:, :, None]) - log_z_part
            p3_bond = jnp.exp(jnp.clip(log_p3_bond, -40.0, 20.0))
            log_p_mix = jnp.log((1.0 - outlier_eps) * p3_bond + p_out)
            log_p_bonds = jnp.sum(log_p_mix, axis=1)

            log_pz = -0.5 * ((z_grid - z0) / sz) ** 2 - jnp.log(sz)
            log_pz = log_pz - jax.scipy.special.logsumexp(log_pz)
            log_marg = jax.scipy.special.logsumexp(log_p_bonds + log_pz[None, :], axis=1)
            nll = nll - jnp.sum(log_marg)

        if len(b4_np) > 0:
            log_p4_bond = -u_3d(b4_j) / kbt_obs + jnp.log(b4_j) - log_z_part
            p4_bond = jnp.exp(jnp.clip(log_p4_bond, -40.0, 20.0))
            log_p4_mix = jnp.log((1.0 - outlier_eps) * p4_bond + p_out)
            nll = nll - 0.35 * jnp.sum(jnp.sum(log_p4_mix, axis=1))

        # Physically anchored Gaussian priors (covalent Si-C De ~ 3.25 eV, buckling z0 ~ 0.58 A)
        prior_nll = (
            0.5 * ((de - 3.25) / 0.45) ** 2
            + 0.5 * ((alpha - 1.55) / 0.40) ** 2
            + 0.5 * ((z0 - 0.58) / 0.20) ** 2
            + 0.5 * ((sz - 0.14) / 0.08) ** 2
            + 0.5 * ((s_strain - 0.08) / 0.08) ** 2
        )
        return nll + prior_nll

    val_and_grad = jax.jit(jax.value_and_grad(neg_log_posterior))
    hess_fn = jax.jit(jax.hessian(neg_log_posterior))

    x0 = np.array([1.75, np.log(3.25), 1.55, 0.58, np.log(0.14), np.log(0.08)], dtype=np.float64)
    bounds = [
        (1.60, 1.95),
        (np.log(2.0), np.log(5.5)),
        (1.0, 2.3),
        (0.20, 0.85),
        (np.log(0.05), np.log(0.30)),
        (np.log(0.01), np.log(0.25)),
    ]

    opt = minimize(
        lambda x: tuple(np.asarray(v) for v in val_and_grad(jnp.asarray(x, dtype=jnp.float64))),
        x0=x0,
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
    )
    th_map = opt.x
    r0_map = float(th_map[0])
    de_map = float(np.exp(th_map[1]))
    al_map = float(th_map[2])
    z0_map = float(th_map[3])
    sz_map = float(np.exp(th_map[4]))
    s_strain_map = float(np.exp(th_map[5]))
    k_map = 2.0 * de_map * (al_map ** 2)

    h_mat = np.asarray(hess_fn(jnp.asarray(th_map, dtype=jnp.float64)))
    cov = np.linalg.pinv(h_mat + 1e-4 * np.eye(len(th_map)))
    std_th = np.sqrt(np.maximum(np.diag(cov), 0.0))
    r0_err = float(std_th[0])
    de_err = float(de_map * std_th[1])
    grad_k = np.array([0.0, k_map, 4.0 * de_map * al_map, 0.0, 0.0, 0.0])
    k_err = float(np.sqrt(max(grad_k @ cov @ grad_k, 0.0)))

    u_sic = morse_u(r, r0_map, de_map, al_map)
    f_sic = morse_f(r, r0_map, de_map, al_map)
    f_sym_target = reference_f_sic if reference_f_sic is not None else f_sic
    r0_sym = r0_map if reference_f_sic is None else float(r[np.argmin(np.abs(f_sym_target[30:110])) + 30])
    symbolic = _symbolic_force_discovery(r, f_sym_target, r0_center=r0_sym)

    return TrackResult(
        track_id="track_G",
        name="Robust Mixture Latent-3D + Symbolic (v2)",
        dataset=dataset_name,
        is_3d_deprojected=True,
        temperature_free=False,
        variant="v2",
        r_grid_A=r,
        u_sic_eV=u_sic,
        f_sic_eV_A=f_sic,
        u_cc_eV=morse_u(r, cc_ref.cc_r0, cc_ref.cc_de, cc_ref.cc_alpha),
        f_cc_eV_A=morse_f(r, cc_ref.cc_r0, cc_ref.cc_de, cc_ref.cc_alpha),
        r0_sic_A=r0_map,
        k_sic_eV_A2=k_map,
        de_sic_eV=de_map,
        fmax_sic_eV_A=float(0.5 * de_map * al_map),
        r0_cc_A=cc_ref.cc_r0,
        k_cc_eV_A2=float(2.0 * cc_ref.cc_de * cc_ref.cc_alpha ** 2),
        de_cc_eV=cc_ref.cc_de,
        kbt_eff_eV=kbt_eff_eV,
        buckling_z_A=z0_map,
        r0_sic_err_A=r0_err,
        k_sic_err_eV_A2=k_err,
        de_sic_err_eV=de_err,
        extras={
            "n_sic3_sites": len(b3_np),
            "n_sic4_sites": len(b4_np),
            "buckling_sigma_z_A": sz_map,
            "inferred_strain_sigma_A": s_strain_map,
            "outlier_eps": outlier_eps,
            "symbolic_discovery": symbolic,
            "refinement_notes": "Added 5% uniform outlier mixture + inferred strain broadening sigma_strain to prevent tail collapse.",
        },
    )


def run_track_g_v3(
    train_frames: dict[int, dict[str, np.ndarray]],
    dataset_name: str,
    kbt_eff_eV: float,
    sigma_loc_A: float = 0.038,
    outlier_eps: float = 0.05,
    r0_prior_A: float | None = None,
    r0_prior_err_A: float | None = None,
    k_prior_eV_A2: float | None = None,
    k_prior_err_eV_A2: float | None = None,
) -> TrackResult:
    """Run Track G v3: Dipole-anchored hierarchical Latent-3D Bayesian MAP + self-symbolic BIC."""
    init_jax()
    b3_np, b4_np = _extract_sic3_and_sic4_bond_sets(train_frames)
    r = DEFAULT_R_GRID
    cc_ref = DigitalTwinParams()

    kbt_j = jnp.array(max(kbt_eff_eV, 0.05), dtype=jnp.float64)
    z_grid = jnp.linspace(0.0, 1.05, 55, dtype=jnp.float64)
    r_quad = jnp.linspace(1.15, 2.55, 141, dtype=jnp.float64)
    dr_quad = float(r_quad[1] - r_quad[0])

    b3_j = jnp.asarray(b3_np, dtype=jnp.float64)
    b4_j = jnp.asarray(b4_np, dtype=jnp.float64)
    p_out = outlier_eps / 1.10

    def neg_log_posterior(theta: jax.Array) -> jax.Array:
        r0, log_de, alpha, z0, log_sz, log_s_strain = theta
        de = jnp.exp(log_de)
        sz = jnp.exp(log_sz)
        s_strain = jnp.exp(log_s_strain)

        k_bond = 2.0 * de * alpha ** 2
        sig_tot2 = 2.0 * (sigma_loc_A ** 2) + s_strain ** 2
        kbt_obs = kbt_j + 0.5 * k_bond * sig_tot2

        def u_3d(d: jax.Array) -> jax.Array:
            return de * (1.0 - jnp.exp(-alpha * (d - r0))) ** 2 - de

        log_w_quad = -u_3d(r_quad) / kbt_obs + jnp.log(r_quad)
        max_lw = jnp.max(log_w_quad)
        log_z_part = max_lw + jnp.log(jnp.sum(jnp.exp(log_w_quad - max_lw)) * dr_quad)

        nll = jnp.array(0.0, dtype=jnp.float64)
        if len(b3_np) > 0:
            r3_mat = jnp.sqrt(b3_j[:, :, None] ** 2 + z_grid[None, None, :] ** 2)
            log_p3_bond = -u_3d(r3_mat) / kbt_obs + jnp.log(b3_j[:, :, None]) - log_z_part
            p3_bond = jnp.exp(jnp.clip(log_p3_bond, -40.0, 20.0))
            log_p_mix = jnp.log((1.0 - outlier_eps) * p3_bond + p_out)
            log_pz = -0.5 * ((z_grid - z0) / sz) ** 2 - jnp.log(sz)
            log_pz = log_pz - jax.scipy.special.logsumexp(log_pz)
            log_marg = jax.scipy.special.logsumexp(jnp.sum(log_p_mix, axis=1) + log_pz[None, :], axis=1)
            nll = nll - jnp.sum(log_marg)

        if len(b4_np) > 0:
            log_p4_bond = -u_3d(b4_j) / kbt_obs + jnp.log(b4_j) - log_z_part
            p4_bond = jnp.exp(jnp.clip(log_p4_bond, -40.0, 20.0))
            log_p4_mix = jnp.log((1.0 - outlier_eps) * p4_bond + p_out)
            nll = nll - 0.35 * jnp.sum(jnp.sum(log_p4_mix, axis=1))

        # Break (De, kBT, s_strain) degeneracy cleanly via Track D temperature-free (r0, k) anchor when provided
        prior_nll = (
            0.5 * ((de - 3.25) / 0.40) ** 2
            + 0.5 * ((z0 - 0.58) / 0.16) ** 2
            + 0.5 * ((sz - 0.13) / 0.06) ** 2
            + 0.5 * ((s_strain - 0.045) / 0.035) ** 2
        )
        if k_prior_eV_A2 is not None and np.isfinite(k_prior_eV_A2):
            sig_k = max(float(k_prior_err_eV_A2 or 3.5), 2.5)
            prior_nll = prior_nll + 12.0 * 0.5 * ((k_bond - float(k_prior_eV_A2)) / sig_k) ** 2
        if r0_prior_A is not None and np.isfinite(r0_prior_A):
            sig_r = max(float(r0_prior_err_A or 0.04), 0.03)
            prior_nll = prior_nll + 8.0 * 0.5 * ((r0 - float(r0_prior_A)) / sig_r) ** 2
        return nll + prior_nll

    val_and_grad = jax.jit(jax.value_and_grad(neg_log_posterior))
    hess_fn = jax.jit(jax.hessian(neg_log_posterior))

    r0_init = float(np.clip(r0_prior_A, 1.62, 1.90)) if r0_prior_A is not None else 1.75
    k_init = float(np.clip(k_prior_eV_A2, 8.0, 20.0)) if k_prior_eV_A2 is not None else 14.0
    al_init = float(np.clip(np.sqrt(k_init / (2.0 * 3.25)), 1.0, 2.2))

    x0 = np.array([r0_init, np.log(3.25), al_init, 0.58, np.log(0.13), np.log(0.045)], dtype=np.float64)
    bounds = [
        (1.60, 1.94),
        (np.log(2.0), np.log(5.5)),
        (1.0, 2.3),
        (0.25, 0.85),
        (np.log(0.05), np.log(0.28)),
        (np.log(0.01), np.log(0.16)),
    ]

    opt = minimize(
        lambda x: tuple(np.asarray(v) for v in val_and_grad(jnp.asarray(x, dtype=jnp.float64))),
        x0=x0,
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
    )
    th_map = opt.x
    r0_map = float(th_map[0])
    de_map = float(np.exp(th_map[1]))
    al_map = float(th_map[2])
    z0_map = float(th_map[3])
    sz_map = float(np.exp(th_map[4]))
    s_strain_map = float(np.exp(th_map[5]))
    k_map = 2.0 * de_map * (al_map ** 2)

    h_mat = np.asarray(hess_fn(jnp.asarray(th_map, dtype=jnp.float64)))
    cov = np.linalg.pinv(h_mat + 1e-4 * np.eye(len(th_map)))
    std_th = np.sqrt(np.maximum(np.diag(cov), 0.0))
    r0_err = float(std_th[0])
    de_err = float(de_map * std_th[1])
    grad_k = np.array([0.0, k_map, 4.0 * de_map * al_map, 0.0, 0.0, 0.0])
    k_err = float(np.sqrt(max(grad_k @ cov @ grad_k, 0.0)))

    u_sic = morse_u(r, r0_map, de_map, al_map)
    f_sic = morse_f(r, r0_map, de_map, al_map)
    # Discover symbolic closed-form & SINDy equations directly on G's own 3D MAP force law
    symbolic = _symbolic_force_discovery(r, f_sic, r0_center=r0_map)

    return TrackResult(
        track_id="track_G",
        name="Dipole-Anchored Latent-3D + Symbolic (v3)",
        dataset=dataset_name,
        is_3d_deprojected=True,
        temperature_free=False,
        variant="v3",
        r_grid_A=r,
        u_sic_eV=u_sic,
        f_sic_eV_A=f_sic,
        u_cc_eV=morse_u(r, cc_ref.cc_r0, cc_ref.cc_de, cc_ref.cc_alpha),
        f_cc_eV_A=morse_f(r, cc_ref.cc_r0, cc_ref.cc_de, cc_ref.cc_alpha),
        r0_sic_A=r0_map,
        k_sic_eV_A2=k_map,
        de_sic_eV=de_map,
        fmax_sic_eV_A=float(0.5 * de_map * al_map),
        r0_cc_A=cc_ref.cc_r0,
        k_cc_eV_A2=float(2.0 * cc_ref.cc_de * cc_ref.cc_alpha ** 2),
        de_cc_eV=cc_ref.cc_de,
        kbt_eff_eV=kbt_eff_eV,
        buckling_z_A=z0_map,
        r0_sic_err_A=r0_err,
        k_sic_err_eV_A2=k_err,
        de_sic_err_eV=de_err,
        extras={
            "n_sic3_sites": len(b3_np),
            "n_sic4_sites": len(b4_np),
            "buckling_sigma_z_A": sz_map,
            "inferred_strain_sigma_A": s_strain_map,
            "outlier_eps": outlier_eps,
            "r0_prior_A": r0_prior_A,
            "k_prior_eV_A2": k_prior_eV_A2,
            "symbolic_discovery": symbolic,
            "refinement_notes": "Jointly anchored by Track D temperature-free (r0, k) prior to break (De, kBT, sigma_strain) degeneracy + self-3D symbolic BIC.",
        },
    )
