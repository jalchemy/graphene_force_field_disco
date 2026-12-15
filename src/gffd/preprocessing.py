"""Raw-STEM drift registration, JAX-accelerated 2D Gaussian refinement, calibration, and noise audit."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

from gffd.compute import GRAPHENE_CC_A, init_jax


def _parabolic_subpixel_peak(corr: np.ndarray, peak_r: int, peak_c: int) -> tuple[float, float]:
    """Refine an integer cross-correlation peak using local 3x3 quadratic interpolation."""
    h, w = corr.shape
    rm1, rp1 = (peak_r - 1) % h, (peak_r + 1) % h
    cm1, cp1 = (peak_c - 1) % w, (peak_c + 1) % w

    denom_r = 2.0 * (corr[rm1, peak_c] - 2.0 * corr[peak_r, peak_c] + corr[rp1, peak_c])
    dr = (corr[rm1, peak_c] - corr[rp1, peak_c]) / denom_r if abs(denom_r) > 1e-12 else 0.0
    dr = float(np.clip(dr, -0.5, 0.5))

    denom_c = 2.0 * (corr[peak_r, cm1] - 2.0 * corr[peak_r, peak_c] + corr[peak_r, cp1])
    dc = (corr[peak_r, cm1] - corr[peak_r, cp1]) / denom_c if abs(denom_c) > 1e-12 else 0.0
    dc = float(np.clip(dc, -0.5, 0.5))

    sr = peak_r + dr
    sc = peak_c + dc
    if sr > h / 2:
        sr -= h
    if sc > w / 2:
        sc -= w
    return float(sr), float(sc)


def register_frame_drift(stem_stack: np.ndarray) -> dict[str, Any]:
    """Estimate frame-to-frame and cumulative sub-pixel stage drift via windowed FFT correlation.

    Sign convention:
        `step_shifts_px[t] = (drow, dcol)` is the displacement of image features from frame `t`
        to frame `t + 1`. Subtracting `cumulative_shifts_px[t]` from coordinates in frame `t`
        places all frames in Frame 0's registered coordinate system.
    """
    n_frames, h, w = stem_stack.shape
    win = np.outer(np.hanning(h), np.hanning(w))

    step_shifts = np.zeros((n_frames - 1, 2), dtype=np.float64)
    for t in range(n_frames - 1):
        im0 = (stem_stack[t] - stem_stack[t].mean()) * win
        im1 = (stem_stack[t + 1] - stem_stack[t + 1].mean()) * win
        f0 = np.fft.rfft2(im0)
        f1 = np.fft.rfft2(im1)
        # Cross-correlation peaking at shift (frame t+1 relative to frame t)
        cross_power = f1 * np.conj(f0)
        corr = np.fft.irfft2(cross_power, s=(h, w))
        pr, pc = np.unravel_index(np.argmax(corr), corr.shape)
        sr, sc = _parabolic_subpixel_peak(corr, int(pr), int(pc))
        step_shifts[t] = [sr, sc]

    cumulative = np.zeros((n_frames, 2), dtype=np.float64)
    cumulative[1:] = np.cumsum(step_shifts, axis=0)
    return {
        "step_shifts_px": step_shifts,
        "cumulative_shifts_px": cumulative,
        "max_step_px": float(np.max(np.linalg.norm(step_shifts, axis=1))) if len(step_shifts) else 0.0,
        "total_drift_px": cumulative[-1].tolist(),
    }


def _make_batched_gaussian_fitter(patch_radius: int, max_shift_px: float, n_iters: int = 12):
    """Build a JIT-compiled JAX Levenberg-Marquardt 2D isotropic Gaussian patch fitter."""
    size = 2 * patch_radius + 1
    offs = jnp.arange(-patch_radius, patch_radius + 1, dtype=jnp.float64)
    yy, xx = jnp.meshgrid(offs, offs, indexing="ij")
    yy_flat = yy.ravel()
    xx_flat = xx.ravel()

    def fit_single(patch: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        y = patch.ravel()
        b0 = jnp.quantile(y, 0.1)
        a0 = jnp.maximum(jnp.max(y) - b0, 1e-4)
        # Initial CoM within central 3x3 or full patch
        weights = jnp.maximum(y - b0, 0.0)
        wsum = jnp.maximum(jnp.sum(weights), 1e-8)
        dy0 = jnp.clip(jnp.sum(weights * yy_flat) / wsum, -0.8, 0.8)
        dx0 = jnp.clip(jnp.sum(weights * xx_flat) / wsum, -0.8, 0.8)
        log_w0 = jnp.log(1.6)
        theta0 = jnp.array([b0, a0, dy0, dx0, log_w0], dtype=jnp.float64)

        def residual(th: jnp.ndarray) -> jnp.ndarray:
            b, a, dy, dx, log_w = th
            w_sig = jnp.exp(jnp.clip(log_w, jnp.log(0.6), jnp.log(3.5)))
            r2 = (yy_flat - dy) ** 2 + (xx_flat - dx) ** 2
            pred = b + a * jnp.exp(-0.5 * r2 / (w_sig ** 2))
            return pred - y

        jac_fn = jax.jacfwd(residual)

        def step(carry, _):
            th, lam = carry
            res = residual(th)
            jac = jac_fn(th)
            jtj = jac.T @ jac
            diag = jnp.diag(jnp.maximum(jnp.diag(jtj), 1e-6))
            delta = jnp.linalg.solve(jtj + lam * diag, -(jac.T @ res))
            th_cand = th + delta
            # Enforce physical bounds
            th_cand = th_cand.at[0].set(jnp.clip(th_cand[0], -0.2, 1.0))
            th_cand = th_cand.at[1].set(jnp.clip(th_cand[1], 1e-4, 2.0))
            th_cand = th_cand.at[2].set(jnp.clip(th_cand[2], -max_shift_px, max_shift_px))
            th_cand = th_cand.at[3].set(jnp.clip(th_cand[3], -max_shift_px, max_shift_px))
            th_cand = th_cand.at[4].set(jnp.clip(th_cand[4], jnp.log(0.6), jnp.log(3.5)))

            loss_old = jnp.sum(res ** 2)
            loss_new = jnp.sum(residual(th_cand) ** 2)
            accept = loss_new <= loss_old
            th_next = jnp.where(accept, th_cand, th)
            lam_next = jnp.where(accept, jnp.maximum(lam * 0.5, 1e-6), jnp.minimum(lam * 4.0, 1e4))
            return (th_next, lam_next), None

        (th_opt, _), _ = jax.lax.scan(step, (theta0, jnp.array(1e-2)), None, length=n_iters)
        res_final = residual(th_opt)
        ss_res = jnp.sum(res_final ** 2)
        ss_tot = jnp.maximum(jnp.sum((y - jnp.mean(y)) ** 2), 1e-10)
        r2_score = 1.0 - ss_res / ss_tot

        # Approximate positional Cramér-Rao std (in px) from Jacobian covariance
        jac_f = jac_fn(th_opt)
        dof = jnp.maximum(size * size - 5.0, 1.0)
        sigma2_noise = ss_res / dof
        cov = jnp.linalg.pinv(jac_f.T @ jac_f + 1e-8 * jnp.eye(5)) * sigma2_noise
        crlb_pos = jnp.sqrt(jnp.maximum(0.5 * (cov[2, 2] + cov[3, 3]), 0.0))
        return th_opt, r2_score, crlb_pos

    return jax.jit(jax.vmap(fit_single))


_FITTER_CACHE: dict[tuple[int, float], Any] = {}


def _get_fitter(patch_radius: int, max_shift_px: float):
    key = (patch_radius, max_shift_px)
    if key not in _FITTER_CACHE:
        init_jax()
        _FITTER_CACHE[key] = _make_batched_gaussian_fitter(patch_radius, max_shift_px)
    return _FITTER_CACHE[key]


def refine_atoms_gaussian(
    img: np.ndarray,
    coords: np.ndarray,
    patch_radius_c: int = 3,
    patch_radius_si: int = 4,
    max_shift_px: float = 1.5,
) -> dict[str, np.ndarray]:
    """Refine atomic coordinates via batched JAX 2D isotropic Gaussian fitting on raw STEM.

    Args:
        img: 2D float image of shape (H, W).
        coords: Array (N, 3) with [row, col, species (0=C, 1=Si)].
        patch_radius_c: Half-width of square fitting window for C (default 3 -> 7x7).
        patch_radius_si: Half-width of square fitting window for Si (default 4 -> 9x9).
        max_shift_px: Maximum allowed sub-pixel shift from initial coordinate.

    Returns:
        Dict with `coords_refined` (N, 3), `shift_px` (N,), `amp` (N,), `bg` (N,),
        `width_px` (N,), `r2` (N,), `crlb_px` (N,), `fit_ok` (N,) bool.
    """
    h, w = img.shape
    n = len(coords)
    coords_ref = coords.copy().astype(np.float64)
    shift_px = np.zeros(n, dtype=np.float64)
    amp = np.zeros(n, dtype=np.float64)
    bg = np.zeros(n, dtype=np.float64)
    width_px = np.full(n, 1.5, dtype=np.float64)
    r2 = np.zeros(n, dtype=np.float64)
    crlb_px = np.full(n, np.nan, dtype=np.float64)
    fit_ok = np.zeros(n, dtype=bool)

    for sp_val, rad in [(0, patch_radius_c), (1, patch_radius_si)]:
        mask = (
            (coords[:, 2] == sp_val)
            & (coords[:, 0] >= rad + 1)
            & (coords[:, 0] < h - rad - 1)
            & (coords[:, 1] >= rad + 1)
            & (coords[:, 1] < w - rad - 1)
        )
        idxs = np.where(mask)[0]
        if len(idxs) == 0:
            continue

        patches = np.empty((len(idxs), 2 * rad + 1, 2 * rad + 1), dtype=np.float64)
        centers_rc = np.rint(coords[idxs, :2]).astype(int)
        for k, (ri, ci) in enumerate(centers_rc):
            patches[k] = img[ri - rad : ri + rad + 1, ci - rad : ci + rad + 1]

        fitter = _get_fitter(rad, max_shift_px)
        # Pad into fixed chunk sizes to avoid per-frame XLA recompilation when N varies
        chunk_sz = 512 if sp_val == 0 else 32
        n_items = len(patches)
        n_pad = ((n_items + chunk_sz - 1) // chunk_sz) * chunk_sz
        if n_pad > n_items:
            pad_blk = np.repeat(patches[-1:], n_pad - n_items, axis=0)
            patches_pad = np.concatenate([patches, pad_blk], axis=0)
        else:
            patches_pad = patches

        th_parts, r2_parts, crlb_parts = [], [], []
        for s0 in range(0, n_pad, chunk_sz):
            th_c, r2_c, crlb_c = fitter(jnp.asarray(patches_pad[s0 : s0 + chunk_sz]))
            th_parts.append(np.asarray(th_c))
            r2_parts.append(np.asarray(r2_c))
            crlb_parts.append(np.asarray(crlb_c))
        th_np = np.concatenate(th_parts, axis=0)[:n_items]
        r2_np = np.concatenate(r2_parts, axis=0)[:n_items]
        crlb_np = np.concatenate(crlb_parts, axis=0)[:n_items]

        r_new = centers_rc[:, 0] + th_np[:, 2]
        c_new = centers_rc[:, 1] + th_np[:, 3]
        dr = np.hypot(r_new - coords[idxs, 0], c_new - coords[idxs, 1])
        ok = (
            np.isfinite(r_new)
            & np.isfinite(c_new)
            & (r2_np > 0.25)
            & (dr <= max_shift_px + 0.51)
            & (th_np[:, 1] > 0.01)
        )

        # Keep original coordinates when fit quality is poor
        coords_ref[idxs[ok], 0] = r_new[ok]
        coords_ref[idxs[ok], 1] = c_new[ok]
        shift_px[idxs] = np.where(ok, dr, 0.0)
        bg[idxs] = th_np[:, 0]
        amp[idxs] = th_np[:, 1]
        width_px[idxs] = np.exp(th_np[:, 4])
        r2[idxs] = r2_np
        crlb_px[idxs] = crlb_np
        fit_ok[idxs] = ok

    return {
        "coords_refined": coords_ref,
        "shift_px": shift_px,
        "amp": amp,
        "bg": bg,
        "width_px": width_px,
        "r2": r2,
        "crlb_px": crlb_px,
        "fit_ok": fit_ok,
    }


def detect_masked_c_around_si(
    img: np.ndarray,
    coords_ref: np.ndarray,
    amps: np.ndarray,
    widths: np.ndarray,
    bgs: np.ndarray,
    c_int_thresh: float | None = None,
    ring_min_px: float = 7.0,
    ring_max_px: float = 13.5,
) -> dict[str, Any]:
    """Check smoothed, Si-PSF-subtracted residual intensity rings around undercoordinated Si sites
    to quantify C atoms potentially masked by bright Si PSF halos.
    """
    h, w = img.shape
    img_smooth = gaussian_filter(img.astype(np.float64), sigma=1.2)
    si_idx = np.where(coords_ref[:, 2] == 1)[0]
    c_pos = coords_ref[coords_ref[:, 2] == 0, :2]
    if c_int_thresh is None:
        ri_c = np.clip(np.rint(c_pos[:, 0]).astype(int), 0, h - 1)
        ci_c = np.clip(np.rint(c_pos[:, 1]).astype(int), 0, w - 1)
        c_int_thresh = float(np.median(img_smooth[ri_c, ci_c])) if len(c_pos) else 0.10

    yy, xx = np.mgrid[0:h, 0:w]
    n_undercoord = 0
    n_with_residual_candidate = 0

    for s in si_idx:
        sr, sc = coords_ref[s, 0], coords_ref[s, 1]
        if sr < 15 or sr >= h - 15 or sc < 15 or sc >= w - 15:
            continue
        d_c = np.hypot(c_pos[:, 0] - sr, c_pos[:, 1] - sc)
        cn = int(np.sum((d_c > 4.0) & (d_c < ring_max_px)))
        if cn >= 3:
            continue
        n_undercoord += 1

        r0, r1 = int(sr) - 15, int(sr) + 16
        c0, c1 = int(sc) - 15, int(sc) + 16
        patch = img[r0:r1, c0:c1].astype(np.float64)
        py, px = yy[r0:r1, c0:c1], xx[r0:r1, c0:c1]
        si_model = bgs[s] + amps[s] * np.exp(-0.5 * ((py - sr) ** 2 + (px - sc) ** 2) / (widths[s] ** 2))
        resid_smooth = gaussian_filter(patch - si_model, sigma=1.2) + bgs[s]

        dist_p = np.hypot(py - sr, px - sc)
        ring_mask = (dist_p >= ring_min_px) & (dist_p <= ring_max_px)
        existing = c_pos[d_c < 20.0]
        for cr, cc in existing:
            ring_mask &= ((py - cr) ** 2 + (px - cc) ** 2) > 4.5 ** 2

        if np.any(ring_mask) and np.max(resid_smooth[ring_mask]) > c_int_thresh:
            n_with_residual_candidate += 1

    return {
        "n_undercoordinated_si_checked": n_undercoord,
        "n_si_with_halo_masked_c_candidate": n_with_residual_candidate,
        "residual_thresh_amp": float(c_int_thresh),
    }


def _collect_cc_bond_vectors(
    coords_by_frame: dict[int, np.ndarray],
    d_min_px: float = 6.5,
    d_max_px: float = 11.5,
    step: int = 1,
) -> np.ndarray:
    """Collect directed 1st-NN C-C bond vectors across sampled frames."""
    vecs = []
    for fidx in sorted(coords_by_frame.keys())[::step]:
        arr = coords_by_frame[fidx]
        c_pos = arr[arr[:, 2] == 0, :2]
        if len(c_pos) < 10:
            continue
        tree = cKDTree(c_pos)
        pairs = tree.query_pairs(r=d_max_px, output_type="ndarray")
        if len(pairs) == 0:
            continue
        diff = c_pos[pairs[:, 1]] - c_pos[pairs[:, 0]]
        dist = np.linalg.norm(diff, axis=1)
        keep = dist >= d_min_px
        if np.any(keep):
            vecs.append(diff[keep])
    return np.concatenate(vecs, axis=0) if vecs else np.empty((0, 2), dtype=np.float64)


def estimate_lattice_calibration_and_unwarp(
    coords_by_frame: dict[int, np.ndarray],
    d_min_px: float = 6.5,
    d_max_px: float = 11.5,
    target_cc_a: float = GRAPHENE_CC_A,
) -> dict[str, Any]:
    """Estimate isotropic pixel scale and 2x2 affine unwarping matrix from pristine C-C 1st-NN bonds.

    Solves for a symmetric-stretch-plus-rotation-preserving 2x2 linear matrix `M` (`A/px`)
    mapping the 3 empirical hexagonal bond directions (folded mod 180 deg) onto ideal
    equilateral 60-degree-separated vectors of length `target_cc_a` (1.42 A).
    """
    vecs = _collect_cc_bond_vectors(coords_by_frame, d_min_px=d_min_px, d_max_px=d_max_px, step=1)
    if len(vecs) < 30:
        raise ValueError(f"Insufficient C-C bond vectors ({len(vecs)}) for lattice calibration.")

    # Fold vectors into upper half-plane [0, 180) deg so opposite directions map to same bond axis
    flip = (vecs[:, 0] < 0) | ((vecs[:, 0] == 0) & (vecs[:, 1] < 0))
    v_fold = np.where(flip[:, None], -vecs, vecs)
    angles = np.mod(np.degrees(np.arctan2(v_fold[:, 0], v_fold[:, 1])), 180.0)
    dists = np.linalg.norm(v_fold, axis=1)

    # Find dominant global lattice orientation modulo 60 deg via 3-fold angular phasor
    phasor = np.mean(np.exp(1j * 6.0 * np.radians(angles)))
    theta0 = (np.degrees(np.angle(phasor)) / 6.0) % 60.0
    sector_centers = np.array([theta0, theta0 + 60.0, theta0 + 120.0])

    # Assign vectors within +-18 deg of each of the 3 hexagonal bond axes
    obs_axes = []
    sector_medians_px = []
    for sc in sector_centers:
        diff_ang = (angles - sc + 90.0) % 180.0 - 90.0
        mask = np.abs(diff_ang) < 18.0
        u_sc = np.array([np.sin(np.radians(sc)), np.cos(np.radians(sc))])
        v_k = v_fold[mask]
        # Align consistently along sector direction u_sc before averaging
        v_al = np.where((v_k @ u_sc)[:, None] < 0, -v_k, v_k)
        med_d = float(np.median(np.linalg.norm(v_al, axis=1)))
        med_u = np.median(v_al, axis=0)
        med_u = med_u / np.linalg.norm(med_u)
        sector_medians_px.append(med_d)
        obs_axes.append(med_d * med_u)

    # Solve exact 2D metric tensor G = M^T M from 3 equations v_k^T G v_k = target_cc_a^2
    obs_mat = np.stack(obs_axes, axis=0)  # (3, 2)
    a_sys = np.column_stack(
        [obs_mat[:, 0] ** 2, 2.0 * obs_mat[:, 0] * obs_mat[:, 1], obs_mat[:, 1] ** 2]
    )
    b_sys = np.full(3, target_cc_a ** 2, dtype=np.float64)
    g11, g12, g22 = np.linalg.solve(a_sys, b_sys)
    g_mat = np.array([[g11, g12], [g12, g22]], dtype=np.float64)
    evals, evecs = np.linalg.eigh(g_mat)
    evals = np.maximum(evals, 1e-12)
    m_unwarp = evecs @ np.diag(np.sqrt(evals)) @ evecs.T

    # Verify post-unwarping lengths & anisotropy
    v_unwarped = v_fold @ m_unwarp.T
    d_unwarped = np.linalg.norm(v_unwarped, axis=1)
    sector_medians_a_after = []
    for sc in sector_centers:
        diff_ang = (angles - sc + 90.0) % 180.0 - 90.0
        mask = np.abs(diff_ang) < 18.0
        sector_medians_a_after.append(float(np.median(d_unwarped[mask])))

    iso_scale_a_per_px = float(target_cc_a / np.median(dists))
    aniso_before = float((max(sector_medians_px) - min(sector_medians_px)) / np.mean(sector_medians_px))
    aniso_after = float(
        (max(sector_medians_a_after) - min(sector_medians_a_after)) / np.mean(sector_medians_a_after)
    )

    return {
        "A_per_px": iso_scale_a_per_px,
        "fov_nm": float(512.0 * iso_scale_a_per_px / 10.0),
        "unwarp_matrix_A_per_px": m_unwarp.tolist(),
        "sector_angles_deg": sector_centers.tolist(),
        "sector_medians_px_before": sector_medians_px,
        "sector_medians_A_after": sector_medians_a_after,
        "anisotropy_before": aniso_before,
        "anisotropy_after": aniso_after,
        "cc_1nn_px_median": float(np.median(dists)),
        "cc_1nn_px_std": float(np.std(dists)),
        "cc_1nn_A_unwarped_median": float(np.median(d_unwarped)),
        "cc_1nn_A_unwarped_mean": float(np.mean(d_unwarped)),
        "cc_1nn_A_unwarped_std": float(np.std(d_unwarped)),
        "n_cc_bonds_used": len(dists),
    }


def apply_unwarp_and_drift(
    coords_px: np.ndarray,
    drift_shift_px: np.ndarray,
    unwarp_matrix: np.ndarray,
) -> np.ndarray:
    """Convert raw/refined pixel coordinates to drift-registered, unwarped Angstrom positions."""
    registered_px = coords_px[:, :2] - drift_shift_px[None, :]
    return registered_px @ unwarp_matrix.T


def estimate_localization_noise(
    raw_frames_A: dict[int, np.ndarray],
    ref_frames_A: dict[int, np.ndarray],
    fit_stats_by_frame: dict[int, dict[str, np.ndarray]],
    a_per_px: float,
) -> dict[str, float]:
    """Estimate sub-pixel localization uncertainty sigma_loc (in Angstroms) via three diagnostics."""
    # 1. CRLB from Gaussian patch residuals
    crlb_c = []
    crlb_si = []
    for fidx, st in fit_stats_by_frame.items():
        sp = ref_frames_A[fidx][:, 2] if ref_frames_A[fidx].shape[1] > 2 else st["species"]
        ok = st["fit_ok"] & np.isfinite(st["crlb_px"])
        crlb_c.append(st["crlb_px"][ok & (sp == 0)] * a_per_px)
        crlb_si.append(st["crlb_px"][ok & (sp == 1)] * a_per_px)
    crlb_c_arr = np.concatenate(crlb_c) if crlb_c else np.array([np.nan])
    crlb_si_arr = np.concatenate(crlb_si) if crlb_si else np.array([np.nan])

    # 2. Tight C-C bond length std before vs after Gaussian refinement
    def _cc_bond_std(frames_dict: dict[int, np.ndarray]) -> tuple[float, float]:
        dists = []
        for fidx in sorted(frames_dict.keys())[::2]:
            arr = frames_dict[fidx]
            c_pos = arr[arr[:, 2] == 0, :2]
            tree = cKDTree(c_pos)
            pairs = tree.query_pairs(r=1.70, output_type="ndarray")
            if len(pairs):
                d = np.linalg.norm(c_pos[pairs[:, 1]] - c_pos[pairs[:, 0]], axis=1)
                dists.append(d[d > 1.10])
        all_d = np.concatenate(dists)
        return float(np.std(all_d)), float(np.median(all_d))

    std_raw, med_raw = _cc_bond_std(raw_frames_A)
    std_ref, med_ref = _cc_bond_std(ref_frames_A)

    # 3. Frame-to-frame temporal jitter of nearest-matched bulk C atoms (consecutive frames)
    step_jitters = []
    keys = sorted(ref_frames_A.keys())
    for t in range(0, len(keys) - 1, 5):
        p0 = ref_frames_A[keys[t]]
        p1 = ref_frames_A[keys[t + 1]]
        c0 = p0[p0[:, 2] == 0, :2]
        c1 = p1[p1[:, 2] == 0, :2]
        tree = cKDTree(c1)
        d, _ = tree.query(c0, k=1)
        stationary = d[d < 0.45]
        if len(stationary):
            step_jitters.append(stationary)
    jit = np.concatenate(step_jitters) if step_jitters else np.array([np.nan])
    # For 2D isotropic Gaussian jitter delta_r ~ Rayleigh(sqrt(2)*sigma): E[r^2] = 4*sigma^2
    sigma_temporal_upper = float(np.sqrt(np.mean(jit ** 2) / 4.0)) if np.all(np.isfinite(jit)) else float("nan")

    return {
        "crlb_c_median_A": float(np.nanmedian(crlb_c_arr)),
        "crlb_si_median_A": float(np.nanmedian(crlb_si_arr)),
        "cc_bond_std_dcnn_A": std_raw,
        "cc_bond_std_gauss_A": std_ref,
        "cc_bond_median_dcnn_A": med_raw,
        "cc_bond_median_gauss_A": med_ref,
        "gauss_sharpened": bool(std_ref < std_raw),
        "temporal_jitter_upper_sigma_A": sigma_temporal_upper,
    }


def preprocess_all_frames(
    stem_stack: np.ndarray,
    coords_by_frame: dict[int, np.ndarray],
) -> tuple[dict[int, dict[str, np.ndarray]], dict[str, Any]]:
    """Run full Phase 1 preprocessing: drift registration, metric-tensor unwarping,
    raw-STEM Gaussian audit, and unbiased 100%-coverage HAADF Z-contrast checks.
    """
    drift_info = register_frame_drift(stem_stack)
    cum_drift = drift_info["cumulative_shifts_px"]

    fit_stats_by_frame: dict[int, dict[str, np.ndarray]] = {}
    haadf_int_by_frame: dict[int, np.ndarray] = {}
    gauss_px_by_frame: dict[int, np.ndarray] = {}

    h, w = stem_stack.shape[1], stem_stack.shape[2]
    for fidx, raw_arr in sorted(coords_by_frame.items()):
        fit_out = refine_atoms_gaussian(stem_stack[fidx], raw_arr)
        fit_out["species"] = raw_arr[:, 2].astype(np.int32)
        fit_stats_by_frame[fidx] = fit_out
        gauss_px_by_frame[fidx] = fit_out["coords_refined"]

        # Unbiased 100%-coverage smoothed HAADF intensity at every DCNN coordinate
        im_s = gaussian_filter(stem_stack[fidx].astype(np.float64), sigma=1.2)
        ri = np.clip(np.rint(raw_arr[:, 0]).astype(int), 0, h - 1)
        ci = np.clip(np.rint(raw_arr[:, 1]).astype(int), 0, w - 1)
        haadf_int_by_frame[fidx] = im_s[ri, ci]

    # Calibrate pixel scale & affine metric-tensor unwarping on contextual DCNN coordinates
    cal_dcnn = estimate_lattice_calibration_and_unwarp(coords_by_frame)
    cal_gauss = estimate_lattice_calibration_and_unwarp(gauss_px_by_frame)
    m_unwarp = np.array(cal_dcnn["unwarp_matrix_A_per_px"], dtype=np.float64)

    # Unbiased HAADF Z-contrast audit across all 100% of atoms
    all_c_int = np.concatenate(
        [
            haadf_int_by_frame[f][fit_stats_by_frame[f]["species"] == 0]
            for f in sorted(coords_by_frame.keys())
        ]
    )
    all_si_int = np.concatenate(
        [
            haadf_int_by_frame[f][fit_stats_by_frame[f]["species"] == 1]
            for f in sorted(coords_by_frame.keys())
        ]
    )
    int_c_med = float(np.median(all_c_int))
    int_c_p95 = float(np.quantile(all_c_int, 0.95))
    int_si_med = float(np.median(all_si_int))
    si_int_floor = 1.5 * int_c_med

    dcnn_frames_A: dict[int, np.ndarray] = {}
    gauss_frames_A: dict[int, np.ndarray] = {}
    frame_records: dict[int, dict[str, np.ndarray]] = {}
    masked_c_total_checked = 0
    masked_c_total_flagged = 0

    for fidx, raw_arr in sorted(coords_by_frame.items()):
        st = fit_stats_by_frame[fidx]
        pos_dcnn_A = apply_unwarp_and_drift(raw_arr, cum_drift[fidx], m_unwarp)
        pos_gauss_A = apply_unwarp_and_drift(st["coords_refined"], cum_drift[fidx], m_unwarp)
        sp = raw_arr[:, 2].astype(np.int32)
        h_int = haadf_int_by_frame[fidx]

        dcnn_frames_A[fidx] = np.column_stack([pos_dcnn_A, sp])
        gauss_frames_A[fidx] = np.column_stack([pos_gauss_A, sp])

        si_quality_ok = np.ones(len(sp), dtype=bool)
        is_si = sp == 1
        si_quality_ok[is_si] = h_int[is_si] >= si_int_floor

        mc = detect_masked_c_around_si(
            stem_stack[fidx],
            raw_arr,
            st["amp"],
            st["width_px"],
            st["bg"],
            c_int_thresh=int_c_med,
        )
        masked_c_total_checked += mc["n_undercoordinated_si_checked"]
        masked_c_total_flagged += mc["n_si_with_halo_masked_c_candidate"]

        # Retain sharper unwarped contextual DCNN coords as primary pos_A; store gauss_A for diagnostics
        frame_records[fidx] = {
            "raw_px": raw_arr[:, :2],
            "refined_px": raw_arr[:, :2],
            "gauss_px": st["coords_refined"][:, :2],
            "pos_A": pos_dcnn_A,
            "gauss_A": pos_gauss_A,
            "species": sp,
            "haadf_int": h_int,
            "amp": st["amp"],
            "bg": st["bg"],
            "width_px": st["width_px"],
            "r2": st["r2"],
            "crlb_A": st["crlb_px"] * cal_dcnn["A_per_px"],
            "shift_px": st["shift_px"],
            "fit_ok": st["fit_ok"],
            "si_quality_ok": si_quality_ok,
        }

    noise_info = estimate_localization_noise(
        dcnn_frames_A, gauss_frames_A, fit_stats_by_frame, cal_dcnn["A_per_px"]
    )
    # Note: primary_pos_source tells downstream phases which coordinate set is stored in pos_A
    noise_info["primary_pos_source"] = "dcnn_unwarped"

    all_shifts = np.concatenate([frame_records[f]["shift_px"] for f in sorted(frame_records)])
    all_fit_ok = np.concatenate([frame_records[f]["fit_ok"] for f in sorted(frame_records)])
    all_si_ok = np.concatenate(
        [frame_records[f]["si_quality_ok"][frame_records[f]["species"] == 1] for f in sorted(frame_records)]
    )

    summary = {
        "n_frames": len(frame_records),
        "drift": {
            "max_step_px": drift_info["max_step_px"],
            "total_drift_px": drift_info["total_drift_px"],
            "cumulative_shifts_px": cum_drift.tolist(),
        },
        "calibration_dcnn": cal_dcnn,
        "calibration_gauss": cal_gauss,
        "haadf_and_gaussian_audit": {
            "c_haadf_int_median": int_c_med,
            "c_haadf_int_p95": int_c_p95,
            "si_haadf_int_median": int_si_med,
            "si_to_c_haadf_ratio": float(int_si_med / max(int_c_med, 1e-8)),
            "si_int_floor": float(si_int_floor),
            "si_high_z_fraction": float(np.mean(all_si_ok)),
            "gauss_fit_r2_gt_025_rate": float(np.mean(all_fit_ok)),
            "gauss_median_shift_px": float(np.median(all_shifts[all_fit_ok])) if np.any(all_fit_ok) else float("nan"),
            "undercoord_si_checked_for_halo_c": masked_c_total_checked,
            "undercoord_si_with_halo_c_candidate": masked_c_total_flagged,
        },
        "localization_noise": noise_info,
    }
    return frame_records, summary
