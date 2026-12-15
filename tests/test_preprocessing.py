"""Tests for drift registration, Gaussian sub-pixel refinement, and affine lattice unwarping."""

import numpy as np

from gffd.preprocessing import (
    estimate_lattice_calibration_and_unwarp,
    refine_atoms_gaussian,
    register_frame_drift,
)


def test_register_frame_drift_synthetic():
    h, w = 128, 128
    yy, xx = np.mgrid[0:h, 0:w]
    rng = np.random.default_rng(0)
    pts = rng.uniform(20, 108, size=(35, 2))

    def _render(shift_rc):
        img = np.zeros((h, w), dtype=np.float32)
        for r0, c0 in pts:
            r = r0 + shift_rc[0]
            c = c0 + shift_rc[1]
            img += np.exp(-0.5 * ((yy - r) ** 2 + (xx - c) ** 2) / (1.8 ** 2))
        return img

    shifts_true = np.array([[0.0, 0.0], [1.35, -0.75], [2.10, 1.40]])
    stack = np.stack([_render(s) for s in shifts_true], axis=0)
    res = register_frame_drift(stack)
    est = np.array(res["cumulative_shifts_px"])
    assert np.allclose(est, shifts_true, atol=0.12)


def test_refine_atoms_gaussian_recovers_subpixel_peaks():
    h, w = 64, 64
    yy, xx = np.mgrid[0:h, 0:w]
    true_rc = np.array([[20.34, 24.71, 0.0], [40.82, 35.19, 1.0]])
    img = (
        0.05
        + 0.25 * np.exp(-0.5 * ((yy - 20.34) ** 2 + (xx - 24.71) ** 2) / (1.5 ** 2))
        + 0.70 * np.exp(-0.5 * ((yy - 40.82) ** 2 + (xx - 35.19) ** 2) / (1.7 ** 2))
    ).astype(np.float32)

    perturbed = true_rc.copy()
    perturbed[:, :2] += np.array([[-0.45, 0.35], [0.40, -0.50]])
    out = refine_atoms_gaussian(img, perturbed)
    assert np.all(out["fit_ok"])
    assert np.allclose(out["coords_refined"][:, :2], true_rc[:, :2], atol=0.03)
    assert out["amp"][1] > 2.0 * out["amp"][0]


def test_affine_unwarping_removes_synthetic_anisotropy():
    a = 1.42
    a1 = np.array([np.sqrt(3.0) * a, 0.0])
    a2 = np.array([0.5 * np.sqrt(3.0) * a, 1.5 * a])
    pts = []
    for ix in range(8):
        for iy in range(8):
            pts.append(ix * a1 + iy * a2)
            pts.append(ix * a1 + iy * a2 + np.array([0.0, a]))
    pts_A = np.array(pts)

    # Convert to pixels at 0.16 A/px and apply 3% anisotropic distortion + shear
    px_per_A = 1.0 / 0.16
    distort = np.array([[1.025, 0.015], [0.0, 0.985]])
    pts_px = (pts_A * px_per_A) @ distort.T
    coords = np.column_stack([pts_px, np.zeros(len(pts_px))])

    cal = estimate_lattice_calibration_and_unwarp({0: coords}, d_min_px=6.5, d_max_px=11.5)
    assert cal["anisotropy_before"] > 0.02
    assert cal["anisotropy_after"] < 0.002
    assert abs(cal["cc_1nn_A_unwarped_median"] - 1.42) < 0.005
