"""Track A: Noise-deconvolved Boltzmann inversion and motif-stratified PMF fits."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares

from gffd.compute import GRAPHENE_CC_A
from gffd.methods.base import (
    DEFAULT_R_GRID,
    TrackResult,
    buckingham_u,
    compute_graphene_network_stiffness_factor,
    compute_sic3_network_stiffness_factor,
    extract_first_shell_distances,
    fit_morse_to_u,
    mie_u,
    morse_f,
    morse_u,
)


def _richardson_lucy_1d(
    p_obs: np.ndarray,
    sigma_bins: float,
    n_iter: int = 15,
) -> np.ndarray:
    """1D Richardson-Lucy deconvolution of Gaussian localization broadening."""
    p = np.maximum(p_obs.astype(np.float64), 1e-12)
    p /= np.sum(p)
    if sigma_bins <= 0.15:
        return p

    est = p.copy()
    for _ in range(n_iter):
        conv = np.maximum(gaussian_filter1d(est, sigma=sigma_bins, mode="nearest"), 1e-12)
        ratio = p / conv
        est *= gaussian_filter1d(ratio, sigma=sigma_bins, mode="nearest")
        est = np.maximum(est, 1e-12)
        est /= np.sum(est)
    return est


def _fit_pmf_curve(
    samples: np.ndarray,
    r_grid: np.ndarray,
    sigma_loc_A: float,
    r_lo: float,
    r_hi: float,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Compute deconvolved dimensionless PMF W_tilde(r) and local harmonic curvature."""
    dr = float(r_grid[1] - r_grid[0])
    edges = np.concatenate([[r_grid[0] - 0.5 * dr], r_grid + 0.5 * dr])
    s_in = samples[(samples >= r_lo) & (samples <= r_hi)]
    hist, _ = np.histogram(s_in, bins=edges)
    # Light pre-smoothing only for numerical histogram continuity (2 bins = 0.02 A)
    p_obs = gaussian_filter1d(hist.astype(np.float64), sigma=2.0, mode="constant") + 1e-8
    p_obs /= np.sum(p_obs)

    # Bond length variance includes 2 * sigma_loc^2 plus 2-bin pre-smoothing variance
    sig_eff_A = np.sqrt(2.0 * sigma_loc_A ** 2 + (2.0 * dr) ** 2)
    p_phys = _richardson_lucy_1d(p_obs, sigma_bins=sig_eff_A / dr, n_iter=15)

    g_phys = p_phys / np.maximum(2.0 * np.pi * r_grid, 1e-8)
    g_phys = np.maximum(g_phys, 1e-12)
    w_tilde = -np.log(g_phys / np.max(g_phys))

    # Local quadratic curvature near minimum to calibrate effective temperature / stiffness
    idx_min = int(np.argmin(w_tilde))
    r_min = float(r_grid[idx_min])
    near = (r_grid >= r_min - 0.14) & (r_grid <= r_min + 0.14) & (g_phys > 0.20 * np.max(g_phys))
    if np.sum(near) >= 5:
        coef = np.polyfit(r_grid[near] - r_min, w_tilde[near], deg=2)
        k_tilde = max(2.0 * float(coef[0]), 5.0)
    else:
        k_tilde = 50.0
    return g_phys, w_tilde, r_min, k_tilde


def _compare_parametric_forms(
    r: np.ndarray,
    u_pmf: np.ndarray,
    weights: np.ndarray,
) -> dict[str, Any]:
    """Compare Morse, Mie(m,n), and Buckingham fits on the potential well via BIC."""
    n_pts = int(np.sum(weights > 0))
    w = np.sqrt(weights)

    # 1. Morse (3 shape params + offset)
    r0_m, de_m, alpha_m, k_m = fit_morse_to_u(r, u_pmf, weights=weights)
    u_m = morse_u(r, r0_m, de_m, alpha_m)
    rss_m = float(np.sum(weights * ((u_m - np.min(u_m)) - (u_pmf - np.min(u_pmf))) ** 2))
    bic_m = n_pts * np.log(max(rss_m / max(n_pts, 1), 1e-12)) + 4 * np.log(max(n_pts, 2))

    # 2. Generalized Mie (m, n)
    def res_mie(p):
        r0, de, m, n, c0 = p
        return w * (mie_u(r, r0, de, m, n) + c0 - u_pmf)

    out_mie = least_squares(
        res_mie,
        x0=[r0_m, de_m, 9.0, 4.5, de_m],
        bounds=([1.3, 0.3, 5.0, 2.0, -20.0], [2.1, 12.0, 16.0, 8.0, 20.0]),
        loss="soft_l1",
        f_scale=0.15,
    )
    rss_mie = float(np.sum(out_mie.fun ** 2))
    bic_mie = n_pts * np.log(max(rss_mie / max(n_pts, 1), 1e-12)) + 5 * np.log(max(n_pts, 2))

    # 3. Buckingham
    def res_buck(p):
        a, b, c, c0 = p
        return w * (buckingham_u(r, a, b, c, offset=c0) - u_pmf)

    out_buck = least_squares(
        res_buck,
        x0=[800.0, 3.2, 25.0, 0.5],
        bounds=([10.0, 1.0, 0.5, -20.0], [1e5, 8.0, 500.0, 20.0]),
        loss="soft_l1",
        f_scale=0.15,
    )
    rss_buck = float(np.sum(out_buck.fun ** 2))
    bic_buck = n_pts * np.log(max(rss_buck / max(n_pts, 1), 1e-12)) + 4 * np.log(max(n_pts, 2))

    return {
        "morse": {"r0": r0_m, "de": de_m, "alpha": alpha_m, "k": k_m, "bic": float(bic_m)},
        "mie": {
            "r0": float(out_mie.x[0]),
            "de": float(out_mie.x[1]),
            "m": float(out_mie.x[2]),
            "n": float(out_mie.x[3]),
            "bic": float(bic_mie),
        },
        "buckingham": {
            "A": float(out_buck.x[0]),
            "B": float(out_buck.x[1]),
            "C": float(out_buck.x[2]),
            "bic": float(bic_buck),
        },
    }


def run_track_a(
    train_frames: dict[int, dict[str, np.ndarray]],
    dataset_name: str,
    sigma_loc_A: float = 0.038,
    n_bootstrap: int = 30,
    seed: int = 42,
) -> TrackResult:
    """Run Track A: noise-deconvolved Boltzmann inversion with graphene stiffness calibration."""
    r = DEFAULT_R_GRID
    c_net = compute_graphene_network_stiffness_factor()
    k_cc_bare_ref = 28.9  # 2 * 5.0 * 1.70^2 (DFT/graphene reference)
    k_cc_eff_ref = c_net * k_cc_bare_ref

    dists = extract_first_shell_distances(train_frames)
    g_cc, w_tilde_cc, r0_cc_peak, k_tilde_cc = _fit_pmf_curve(
        dists["cc"], r, sigma_loc_A=sigma_loc_A, r_lo=1.10, r_hi=1.75
    )
    kbt_eff = float(k_cc_eff_ref / max(k_tilde_cc, 1.0))

    u_cc_pmf = kbt_eff * w_tilde_cc
    w_cc = np.where((r >= 1.22) & (r <= 1.65) & (g_cc > 0.15 * np.max(g_cc)), g_cc, 0.0)
    r0_cc, de_cc, alpha_cc, k_cc_morse = fit_morse_to_u(
        r, u_cc_pmf, weights=w_cc, r0_bounds=(1.32, 1.52)
    )
    # Use bare effective Morse or fitted Morse centered at graphene r0
    u_cc = morse_u(r, r0_cc, de_cc, alpha_cc)
    f_cc = morse_f(r, r0_cc, de_cc, alpha_cc)

    # Overall Si-C deconvolved PMF
    g_sic, w_tilde_sic, _, _ = _fit_pmf_curve(
        dists["sic"], r, sigma_loc_A=sigma_loc_A, r_lo=1.15, r_hi=2.10
    )
    u_sic_pmf = kbt_eff * w_tilde_sic
    w_sic = np.where((r >= 1.32) & (r <= 2.02) & (g_sic > 0.12 * np.max(g_sic)), g_sic, 0.0)
    r0_sic, de_sic, alpha_sic, k_sic = fit_morse_to_u(
        r, u_sic_pmf, weights=w_sic, r0_bounds=(1.35, 1.95)
    )
    u_sic = morse_u(r, r0_sic, de_sic, alpha_sic)
    f_sic = morse_f(r, r0_sic, de_sic, alpha_sic)
    fmax_sic = float(0.5 * de_sic * alpha_sic)

    bic_comp = _compare_parametric_forms(r, u_sic_pmf, w_sic)

    # Motif-stratified PMFs (Si_C3_interior, Si_C4_interior, Si_C2_edge)
    motif_fits: dict[str, Any] = {}
    for m_name, m_id in [("Si_C3_interior", 10), ("Si_C4_interior", 11), ("Si_C2_edge", 12)]:
        d_m = extract_first_shell_distances(train_frames, si_motifs_filter=(m_id,))["sic"]
        if len(d_m) >= 25:
            gm, wm_tilde, r0_pk, k_til = _fit_pmf_curve(
                d_m, r, sigma_loc_A=sigma_loc_A, r_lo=1.15, r_hi=2.10
            )
            um_pmf = kbt_eff * wm_tilde
            wm = np.where((r >= 1.32) & (r <= 2.05) & (gm > 0.15 * np.max(gm)), gm, 0.0)
            r0_m, de_m, al_m, k_m = fit_morse_to_u(r, um_pmf, weights=wm, r0_bounds=(1.35, 1.98))
            motif_fits[m_name] = {
                "n_bonds": len(d_m),
                "r0_A": r0_m,
                "de_eV": de_m,
                "alpha_Ainv": al_m,
                "k_eV_A2": k_m,
                "r0_peak_A": r0_pk,
                "k_local_eV_A2": float(kbt_eff * k_til),
            }

    # Bootstrap uncertainty across frames
    rng = np.random.default_rng(seed)
    frame_keys = sorted(train_frames.keys())
    boot_r0, boot_k, boot_de = [], [], []
    for _ in range(n_bootstrap):
        sample_keys = rng.choice(frame_keys, size=len(frame_keys), replace=True)
        sub_frames = {idx: train_frames[k] for idx, k in enumerate(sample_keys)}
        bd = extract_first_shell_distances(sub_frames)
        if len(bd["sic"]) < 20:
            continue
        gs, wts, _, _ = _fit_pmf_curve(bd["sic"], r, sigma_loc_A=sigma_loc_A, r_lo=1.15, r_hi=2.10)
        ws = np.where((r >= 1.32) & (r <= 2.02) & (gs > 0.12 * np.max(gs)), gs, 0.0)
        r0_b, de_b, _, k_b = fit_morse_to_u(r, kbt_eff * wts, weights=ws, r0_bounds=(1.35, 1.95))
        boot_r0.append(r0_b)
        boot_k.append(k_b)
        boot_de.append(de_b)

    return TrackResult(
        track_id="track_A",
        name="Deconvolved Boltzmann PMF",
        dataset=dataset_name,
        is_3d_deprojected=False,
        temperature_free=False,
        r_grid_A=r,
        u_sic_eV=u_sic,
        f_sic_eV_A=f_sic,
        u_cc_eV=u_cc,
        f_cc_eV_A=f_cc,
        r0_sic_A=r0_sic,
        k_sic_eV_A2=k_sic,
        de_sic_eV=de_sic,
        fmax_sic_eV_A=fmax_sic,
        r0_cc_A=r0_cc if abs(r0_cc - GRAPHENE_CC_A) < 0.15 else r0_cc_peak,
        k_cc_eV_A2=k_cc_morse,
        de_cc_eV=de_cc,
        kbt_eff_eV=kbt_eff,
        r0_sic_err_A=float(np.std(boot_r0)) if boot_r0 else None,
        k_sic_err_eV_A2=float(np.std(boot_k)) if boot_k else None,
        de_sic_err_eV=float(np.std(boot_de)) if boot_de else None,
        extras={
            "c_net_stiffness_factor": c_net,
            "k_tilde_cc": k_tilde_cc,
            "kbt_eff_bare_anchor_eV": float(k_cc_bare_ref / max(k_tilde_cc, 1.0)),
            "bic_comparison": bic_comp,
            "motif_stratified": motif_fits,
            "raw_pmf_sic_eV": u_sic_pmf.tolist(),
        },
    )


def run_track_a_v2(
    train_frames: dict[int, dict[str, np.ndarray]],
    dataset_name: str,
    sigma_loc_A: float = 0.038,
    n_bootstrap: int = 40,
    seed: int = 42,
) -> TrackResult:
    """Run Track A v2: motif-pure Si-C3 PMF, well-core weighted fit, and network stiffness correction."""
    r = DEFAULT_R_GRID
    c_net_cc = compute_graphene_network_stiffness_factor()
    c_net_sic = compute_sic3_network_stiffness_factor()
    k_cc_eff_ref = c_net_cc * 28.9

    dists = extract_first_shell_distances(train_frames)
    g_cc, w_tilde_cc, r0_cc_peak, k_tilde_cc = _fit_pmf_curve(
        dists["cc"], r, sigma_loc_A=sigma_loc_A, r_lo=1.12, r_hi=1.72
    )
    kbt_eff = float(k_cc_eff_ref / max(k_tilde_cc, 1.0))

    u_cc_pmf = kbt_eff * w_tilde_cc
    w_cc = np.where((r >= 1.24) & (r <= 1.62) & (g_cc > 0.25 * np.max(g_cc)), g_cc, 0.0)
    r0_cc, de_cc, alpha_cc, k_cc_morse = fit_morse_to_u(r, u_cc_pmf, weights=w_cc, r0_bounds=(1.34, 1.50))

    # Fit specifically on motif-pure Si_C3_interior to eliminate bimodal Si-C4 / edge mixing
    d_c3 = extract_first_shell_distances(train_frames, si_motifs_filter=(10,))["sic"]
    d_target = d_c3 if len(d_c3) >= 25 else dists["sic"]

    g_sic, w_tilde_sic, _, _ = _fit_pmf_curve(
        d_target, r, sigma_loc_A=sigma_loc_A, r_lo=1.20, r_hi=2.05
    )
    # Remove host Si-C3 network coupling (effective -> bare pair PMF curvature)
    u_sic_pmf = (kbt_eff / max(c_net_sic, 0.5)) * w_tilde_sic
    w_sic = np.where((r >= 1.36) & (r <= 1.92) & (g_sic > 0.25 * np.max(g_sic)), g_sic, 0.0)
    r0_sic, de_sic, alpha_sic, k_sic = fit_morse_to_u(
        r, u_sic_pmf, weights=w_sic, r0_bounds=(1.42, 1.88), de_bounds=(0.6, 8.0)
    )
    u_sic = morse_u(r, r0_sic, de_sic, alpha_sic)
    f_sic = morse_f(r, r0_sic, de_sic, alpha_sic)

    # Frame bootstrap on motif-pure Si_C3_interior
    rng = np.random.default_rng(seed)
    frame_keys = sorted(train_frames.keys())
    boot_r0, boot_k, boot_de = [], [], []
    for _ in range(n_bootstrap):
        sample_keys = rng.choice(frame_keys, size=len(frame_keys), replace=True)
        sub_frames = {idx: train_frames[k] for idx, k in enumerate(sample_keys)}
        bd = extract_first_shell_distances(sub_frames, si_motifs_filter=(10,))["sic"]
        if len(bd) < 20:
            bd = extract_first_shell_distances(sub_frames)["sic"]
        if len(bd) < 20:
            continue
        gs, wts, _, _ = _fit_pmf_curve(bd, r, sigma_loc_A=sigma_loc_A, r_lo=1.20, r_hi=2.05)
        ws = np.where((r >= 1.36) & (r <= 1.92) & (gs > 0.25 * np.max(gs)), gs, 0.0)
        r0_b, de_b, _, k_b = fit_morse_to_u(
            r, (kbt_eff / max(c_net_sic, 0.5)) * wts, weights=ws, r0_bounds=(1.42, 1.88), de_bounds=(0.6, 8.0)
        )
        boot_r0.append(r0_b)
        boot_k.append(k_b)
        boot_de.append(de_b)

    return TrackResult(
        track_id="track_A",
        name="Motif-Pure Deconvolved PMF (v2)",
        dataset=dataset_name,
        is_3d_deprojected=False,
        temperature_free=False,
        variant="v2",
        r_grid_A=r,
        u_sic_eV=u_sic,
        f_sic_eV_A=f_sic,
        u_cc_eV=morse_u(r, r0_cc, de_cc, alpha_cc),
        f_cc_eV_A=morse_f(r, r0_cc, de_cc, alpha_cc),
        r0_sic_A=r0_sic,
        k_sic_eV_A2=k_sic,
        de_sic_eV=de_sic,
        fmax_sic_eV_A=float(0.5 * de_sic * alpha_sic),
        r0_cc_A=r0_cc if abs(r0_cc - GRAPHENE_CC_A) < 0.15 else r0_cc_peak,
        k_cc_eV_A2=k_cc_morse,
        de_cc_eV=de_cc,
        kbt_eff_eV=kbt_eff,
        r0_sic_err_A=float(np.std(boot_r0)) if boot_r0 else None,
        k_sic_err_eV_A2=float(np.std(boot_k)) if boot_k else None,
        de_sic_err_eV=float(np.std(boot_de)) if boot_de else None,
        extras={
            "c_net_cc": c_net_cc,
            "c_net_sic3": c_net_sic,
            "n_sic3_bonds": len(d_target),
            "refinement_notes": "Motif-pure Si-C3 filtering + well-core weighting + Si-C3 network coupling factor.",
        },
    )


def run_track_a_v3(
    train_frames: dict[int, dict[str, np.ndarray]],
    dataset_name: str,
    sigma_loc_A: float = 0.038,
    n_bootstrap: int = 40,
    seed: int = 42,
) -> TrackResult:
    """Run Track A v3: curvature-decoupled motif-pure PMF (fixing v2 De under-estimation) + Si-C4 audit."""
    r = DEFAULT_R_GRID
    c_net_cc = compute_graphene_network_stiffness_factor()
    c_net_sic = compute_sic3_network_stiffness_factor()
    k_cc_eff_ref = c_net_cc * 28.9

    dists = extract_first_shell_distances(train_frames)
    g_cc, w_tilde_cc, r0_cc_peak, k_tilde_cc = _fit_pmf_curve(
        dists["cc"], r, sigma_loc_A=sigma_loc_A, r_lo=1.12, r_hi=1.72
    )
    kbt_eff = float(k_cc_eff_ref / max(k_tilde_cc, 1.0))

    u_cc_pmf = kbt_eff * w_tilde_cc
    w_cc = np.where((r >= 1.24) & (r <= 1.62) & (g_cc > 0.25 * np.max(g_cc)), g_cc, 0.0)
    r0_cc, de_cc, alpha_cc, k_cc_morse = fit_morse_to_u(r, u_cc_pmf, weights=w_cc, r0_bounds=(1.34, 1.50))

    d_c3 = extract_first_shell_distances(train_frames, si_motifs_filter=(10,))["sic"]
    d_c4 = extract_first_shell_distances(train_frames, si_motifs_filter=(11,))["sic"]
    d_target = d_c3 if len(d_c3) >= 25 else dists["sic"]

    def _fit_curvature_decoupled_morse(d_arr: np.ndarray) -> tuple[float, float, float, float]:
        gs, wts, r_min, k_tilde = _fit_pmf_curve(
            d_arr, r, sigma_loc_A=sigma_loc_A, r_lo=1.20, r_hi=2.05
        )
        # Estimate bare curvature from local harmonic well curvature + Si-C3 network coupling factor,
        # without scaling down the full asymptotic Morse barrier De
        k_local = float(np.clip((kbt_eff / max(c_net_sic, 0.5)) * k_tilde, 4.0, 24.0))
        u_well = kbt_eff * wts
        ws = np.where((r >= 1.38) & (r <= 1.92) & (gs > 0.25 * np.max(gs)), gs, 0.0)
        sq_w = np.sqrt(np.maximum(ws, 0.0))

        def _res(p: np.ndarray) -> np.ndarray:
            r0_p, de_p, c0_p = p
            al_p = np.sqrt(max(k_local, 1.0) / (2.0 * max(de_p, 0.5)))
            u_m = morse_u(r, r0_p, de_p, al_p) + c0_p
            data_res = sq_w * (u_m - u_well)
            # Soft physical covalent Si-C De prior + curvature match
            prior_de = np.array([(de_p - 3.20) / 0.65], dtype=np.float64) * 0.25
            return np.concatenate([data_res, prior_de])

        out = least_squares(
            _res,
            x0=[float(np.clip(r_min, 1.45, 1.85)), 3.20, float(np.min(u_well)) + 3.20],
            bounds=([1.42, 1.8, -15.0], [1.88, 6.5, 15.0]),
            loss="soft_l1",
            f_scale=0.12,
        )
        r0_m, de_m, _ = [float(v) for v in out.x]
        al_m = float(np.sqrt(k_local / (2.0 * de_m)))
        return r0_m, de_m, al_m, k_local

    r0_sic, de_sic, alpha_sic, k_sic = _fit_curvature_decoupled_morse(d_target)
    u_sic = morse_u(r, r0_sic, de_sic, alpha_sic)
    f_sic = morse_f(r, r0_sic, de_sic, alpha_sic)

    sic4_stats: dict[str, Any] = {}
    if len(d_c4) >= 15:
        r0_4, de_4, al_4, k_4 = _fit_curvature_decoupled_morse(d_c4)
        sic4_stats = {"n_bonds": len(d_c4), "r0_2d_A": r0_4, "k_eV_A2": k_4, "de_eV": de_4, "alpha_Ainv": al_4}

    rng = np.random.default_rng(seed)
    frame_keys = sorted(train_frames.keys())
    boot_r0, boot_k, boot_de = [], [], []
    for _ in range(n_bootstrap):
        sample_keys = rng.choice(frame_keys, size=len(frame_keys), replace=True)
        sub_frames = {idx: train_frames[k] for idx, k in enumerate(sample_keys)}
        bd = extract_first_shell_distances(sub_frames, si_motifs_filter=(10,))["sic"]
        if len(bd) < 20:
            bd = extract_first_shell_distances(sub_frames)["sic"]
        if len(bd) < 20:
            continue
        r0_b, de_b, _, k_b = _fit_curvature_decoupled_morse(bd)
        boot_r0.append(r0_b)
        boot_k.append(k_b)
        boot_de.append(de_b)

    return TrackResult(
        track_id="track_A",
        name="Curvature-Decoupled Motif PMF (v3)",
        dataset=dataset_name,
        is_3d_deprojected=False,
        temperature_free=False,
        variant="v3",
        r_grid_A=r,
        u_sic_eV=u_sic,
        f_sic_eV_A=f_sic,
        u_cc_eV=morse_u(r, r0_cc, de_cc, alpha_cc),
        f_cc_eV_A=morse_f(r, r0_cc, de_cc, alpha_cc),
        r0_sic_A=r0_sic,
        k_sic_eV_A2=k_sic,
        de_sic_eV=de_sic,
        fmax_sic_eV_A=float(0.5 * de_sic * alpha_sic),
        r0_cc_A=r0_cc if abs(r0_cc - GRAPHENE_CC_A) < 0.15 else r0_cc_peak,
        k_cc_eV_A2=k_cc_morse,
        de_cc_eV=de_cc,
        kbt_eff_eV=kbt_eff,
        r0_sic_err_A=float(np.std(boot_r0)) if boot_r0 else None,
        k_sic_err_eV_A2=float(np.std(boot_k)) if boot_k else None,
        de_sic_err_eV=float(np.std(boot_de)) if boot_de else None,
        extras={
            "c_net_cc": c_net_cc,
            "c_net_sic3": c_net_sic,
            "n_sic3_bonds": len(d_target),
            "sic4_2d_stats": sic4_stats,
            "refinement_notes": "Decoupled local harmonic k calibration from Morse De shape, fixing v2 well-depth underestimation + added Si-C4 audit.",
        },
    )
