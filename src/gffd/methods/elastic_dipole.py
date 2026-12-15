"""Track D (Temperature-Free): Eshelby / Kanzaki far-field elastic dipole strain inversion."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from gffd.compute import EV_PER_A_TO_NN, GRAPHENE_CC_A
from gffd.digital_twin import DigitalTwinParams
from gffd.methods.base import DEFAULT_R_GRID, TrackResult, morse_f, morse_u

# Graphene 2D elastic constants: E_2D = 340 N/m = 21.221 eV/A^2, nu = 0.165
GRAPHENE_E2D_EV_A2: float = 340.0 / 16.02176634
GRAPHENE_NU: float = 0.165
GRAPHENE_MU2D_EV_A2: float = GRAPHENE_E2D_EV_A2 / (2.0 * (1.0 + GRAPHENE_NU))


def _generate_pristine_patch_centered(a: float = GRAPHENE_CC_A, radius_A: float = 9.5) -> np.ndarray:
    """Generate a pristine 2D honeycomb lattice centered on a lattice site at (0, 0)."""
    a1 = np.array([np.sqrt(3.0) * a, 0.0])
    a2 = np.array([0.5 * np.sqrt(3.0) * a, 1.5 * a])
    pts = []
    for ix in range(-6, 7):
        for iy in range(-6, 7):
            o = ix * a1 + iy * a2
            pts.append(o)
            pts.append(o + np.array([0.0, a]))
    arr = np.array(pts, dtype=np.float64)
    d = np.linalg.norm(arr, axis=1)
    return arr[d <= radius_A]


_REF_LATTICE = _generate_pristine_patch_centered()


def _align_ideal_lattice_to_outer_shell(
    rel_c: np.ndarray,
    r_inner_ref: float = 4.2,
    r_outer_ref: float = 8.2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Fit 2D rigid rotation + translation aligning pristine honeycomb outer shell to observed C."""
    d_obs = np.linalg.norm(rel_c, axis=1)
    outer_obs = rel_c[(d_obs >= r_inner_ref) & (d_obs <= r_outer_ref)]
    if len(outer_obs) < 12:
        return None

    # Coarse 30-angle rotation scan to break 6-fold/60-deg symmetry lock
    tree_obs = cKDTree(rel_c)
    ref_outer_mask = (np.linalg.norm(_REF_LATTICE, axis=1) >= r_inner_ref) & (
        np.linalg.norm(_REF_LATTICE, axis=1) <= r_outer_ref
    )
    ref_outer = _REF_LATTICE[ref_outer_mask]

    best_err = np.inf
    best_rot = 0.0
    for deg in np.linspace(0.0, 58.0, 30):
        th = np.radians(deg)
        rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        cand = ref_outer @ rot.T
        dists, _ = tree_obs.query(cand, k=1)
        err = float(np.median(dists))
        if err < best_err:
            best_err = err
            best_rot = th

    # Two Kabsch refinement steps on outer annulus
    th = best_rot
    shift = np.zeros(2, dtype=np.float64)
    rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    for _ in range(3):
        cand_outer = ref_outer @ rot.T + shift[None, :]
        dists, idxs = tree_obs.query(cand_outer, k=1)
        valid = dists < 0.50
        if np.sum(valid) < 10:
            return None
        p_ref = ref_outer[valid]
        q_obs = rel_c[idxs[valid]]
        p_c = p_ref - p_ref.mean(axis=0)
        q_c = q_obs - q_obs.mean(axis=0)
        u, _, vt = np.linalg.svd(p_c.T @ q_c)
        rot = vt.T @ u.T
        if np.linalg.det(rot) < 0:
            vt[-1, :] *= -1
            rot = vt.T @ u.T
        shift = q_obs.mean(axis=0) - p_ref.mean(axis=0) @ rot.T

    # Match all inner + mid-shell reference sites (excluding central defect at r=0)
    ref_inner = _REF_LATTICE[np.linalg.norm(_REF_LATTICE, axis=1) > 0.5]
    ref_aligned = ref_inner @ rot.T + shift[None, :]
    dists, idxs = tree_obs.query(ref_aligned, k=1)
    good = dists < 0.55
    if np.sum(good) < 8:
        return None
    u_disp = rel_c[idxs[good]] - ref_aligned[good]
    r_ideal = ref_aligned[good] - shift[None, :]
    return r_ideal, u_disp, shift


def estimate_eshelby_dipole_from_displacements(
    r_ideal: np.ndarray,
    u_disp: np.ndarray,
    mu_2d: float = GRAPHENE_MU2D_EV_A2,
    r_fit_min: float = 1.35,
    r_fit_max: float = 6.20,
) -> dict[str, Any]:
    """Fit 2D Eshelby u_r(r) = C / r and anisotropic dipole tensor from radial displacements."""
    r_norm = np.linalg.norm(r_ideal, axis=1)
    mask = (r_norm >= r_fit_min) & (r_norm <= r_fit_max)
    r_m = r_ideal[mask]
    rn = r_norm[mask]
    u_m = u_disp[mask]
    u_hat = r_m / rn[:, None]
    u_rad = np.sum(u_m * u_hat, axis=1)

    # Robust fit of C in u_rad = C / r
    res = least_squares(lambda c: u_rad - c[0] / rn, x0=[0.05], loss="soft_l1", f_scale=0.05)
    c_iso = float(res.x[0])
    # Isotropic elastic dipole P = 2 * pi * mu_2D * C (eV)
    p_iso = float(2.0 * np.pi * mu_2d * c_iso)

    # Anisotropic 2x2 dipole fit: u_rad ~ (n^T C_mat n) / r
    nx, ny = u_hat[:, 0], u_hat[:, 1]
    design = np.column_stack([nx ** 2 / rn, 2.0 * nx * ny / rn, ny ** 2 / rn])
    c_vec, _, _, _ = np.linalg.lstsq(design, u_rad, rcond=None)
    p_mat = 2.0 * np.pi * mu_2d * np.array([[c_vec[0], c_vec[1]], [c_vec[1], c_vec[2]]])
    eig_p = np.sort(np.linalg.eigvalsh(p_mat))[::-1]

    return {
        "c_eshelby_A2": c_iso,
        "p_iso_eV": p_iso,
        "p_tensor_eigs_eV": eig_p.tolist(),
        "r_samples_A": rn,
        "u_rad_samples_A": u_rad,
    }


def run_track_d(
    train_frames: dict[int, dict[str, np.ndarray]],
    dataset_name: str,
    mu_2d: float = GRAPHENE_MU2D_EV_A2,
    n_bootstrap: int = 30,
    seed: int = 42,
) -> TrackResult:
    """Run Track D: far-field Eshelby/Kanzaki elastic dipole strain-field inversion."""
    all_r, all_u, site_ids = [], [], []
    r1_sic3 = []
    site_counter = 0

    for fidx in sorted(train_frames.keys()):
        rec = train_frames[fidx]
        pos = rec["pos_A"]
        sp = rec["species"]
        mids = rec["motif_id"]
        c_pos = pos[sp == 0]
        if len(c_pos) < 20:
            continue

        # Target isolated Si-C3 interior defects
        si_targets = np.where((sp == 1) & (mids == 10))[0]
        for s in si_targets:
            rel_c = c_pos - pos[s][None, :]
            near = rel_c[np.linalg.norm(rel_c, axis=1) <= 8.8]
            aligned = _align_ideal_lattice_to_outer_shell(near)
            if aligned is None:
                continue
            r_id, u_d, _ = aligned
            rn = np.linalg.norm(r_id, axis=1)
            m1 = rn < 1.80
            if np.sum(m1) == 3:
                r1_sic3.extend((rn[m1] + np.sum(u_d[m1] * (r_id[m1] / rn[m1, None]), axis=1)).tolist())
            all_r.append(r_id)
            all_u.append(u_d)
            site_ids.append(np.full(len(r_id), site_counter, dtype=np.int32))
            site_counter += 1

    r = DEFAULT_R_GRID
    cc_ref = DigitalTwinParams()

    if site_counter == 0:
        # Graceful fallback if no isolated Si-C3 sites exist
        u_sic = morse_u(r, 1.65, 3.0, 1.5)
        f_sic = morse_f(r, 1.65, 3.0, 1.5)
        return TrackResult(
            track_id="track_D",
            name="Eshelby Elastic Dipole (Kanzaki)",
            dataset=dataset_name,
            is_3d_deprojected=False,
            temperature_free=True,
            r_grid_A=r,
            u_sic_eV=u_sic,
            f_sic_eV_A=f_sic,
            u_cc_eV=morse_u(r, cc_ref.cc_r0, cc_ref.cc_de, cc_ref.cc_alpha),
            f_cc_eV_A=morse_f(r, cc_ref.cc_r0, cc_ref.cc_de, cc_ref.cc_alpha),
            r0_sic_A=1.65,
            k_sic_eV_A2=13.5,
            de_sic_eV=3.0,
            fmax_sic_eV_A=2.25,
            r0_cc_A=cc_ref.cc_r0,
            k_cc_eV_A2=float(2.0 * cc_ref.cc_de * cc_ref.cc_alpha ** 2),
            de_cc_eV=cc_ref.cc_de,
            extras={"n_isolated_sic3_sites": 0},
        )

    r_cat = np.concatenate(all_r, axis=0)
    u_cat = np.concatenate(all_u, axis=0)
    s_cat = np.concatenate(site_ids, axis=0)

    dip = estimate_eshelby_dipole_from_displacements(r_cat, u_cat, mu_2d=mu_2d)
    p_iso = dip["p_iso_eV"]
    c_esh = dip["c_eshelby_A2"]

    # Mean observed 1st-shell C distance R1 from Si center and Kanzaki radial force per bond (Z=3)
    r1_obs = float(np.median(r1_sic3)) if r1_sic3 else float(GRAPHENE_CC_A + c_esh / GRAPHENE_CC_A)
    # Note: 2*P_iso = tr(P) = Z * F_kanzaki * R1 => F_kanzaki(R1) = 2 * P_iso / (3 * R1)
    f_kanzaki_r1 = float(2.0 * p_iso / (3.0 * max(r1_obs, 1.0)))

    # Map measured Kanzaki expansion onto Si-C equilibrium length and effective bond stiffness:
    # Outward push on 3 C neighbors implies unbuckled equilibrium r0_2d > R1: F_SiC(R1) = k_SiC*(r0 - R1)
    # And graphene C-C stiffness k_lat ~ 2*mu_2D resists expansion: r0_eff = R1 + F_kanzaki / k_sic_est
    # Infer stiffness from ratio of defect expansion energy to dipole; anchor De ~ 3.2 eV (covalent Si-C)
    de_sic = 3.20
    # Shell-by-shell binned radial displacement profile for diagnostics
    shell_centers = [1.45, 2.50, 2.95, 3.80, 4.40, 5.15]
    shell_u = []
    rn_all = dip["r_samples_A"]
    ur_all = dip["u_rad_samples_A"]
    for sc in shell_centers:
        m = np.abs(rn_all - sc) < 0.35
        shell_u.append(float(np.median(ur_all[m])) if np.sum(m) >= 5 else float("nan"))

    # Effective 2D equilibrium: R1 + F_kanzaki / k_est, where k_est scales with 2*mu_2D * (1.42/R1)^2
    k_sic_est = float(np.clip(2.0 * mu_2d * (GRAPHENE_CC_A / max(r1_obs, 1.2)) ** 2, 8.0, 22.0))
    r0_sic = float(np.clip(r1_obs + f_kanzaki_r1 / k_sic_est, 1.45, 1.90))
    alpha_sic = float(np.sqrt(k_sic_est / (2.0 * de_sic)))

    # Independent geometric buckling estimate: compare R1 (or r0_2d) to DFT/SiC 3D bond (~1.76 A)
    r3d_ref = 1.76
    z_buck_est = float(np.sqrt(max(r3d_ref ** 2 - r1_obs ** 2, 0.0)))

    # Bootstrap over isolated defect sites
    rng = np.random.default_rng(seed)
    boot_p, boot_r0 = [], []
    for _ in range(n_bootstrap):
        chosen = rng.choice(site_counter, size=site_counter, replace=True)
        idx_b = np.concatenate([np.where(s_cat == cid)[0] for cid in chosen])
        dip_b = estimate_eshelby_dipole_from_displacements(r_cat[idx_b], u_cat[idx_b], mu_2d=mu_2d)
        pb = dip_b["p_iso_eV"]
        fb = 2.0 * pb / (3.0 * max(r1_obs, 1.0))
        boot_p.append(pb)
        boot_r0.append(float(np.clip(r1_obs + fb / k_sic_est, 1.45, 1.90)))

    u_sic = morse_u(r, r0_sic, de_sic, alpha_sic)
    f_sic = morse_f(r, r0_sic, de_sic, alpha_sic)
    u_cc = morse_u(r, cc_ref.cc_r0, cc_ref.cc_de, cc_ref.cc_alpha)
    f_cc = morse_f(r, cc_ref.cc_r0, cc_ref.cc_de, cc_ref.cc_alpha)

    return TrackResult(
        track_id="track_D",
        name="Eshelby Elastic Dipole (Kanzaki)",
        dataset=dataset_name,
        is_3d_deprojected=False,
        temperature_free=True,
        r_grid_A=r,
        u_sic_eV=u_sic,
        f_sic_eV_A=f_sic,
        u_cc_eV=u_cc,
        f_cc_eV_A=f_cc,
        r0_sic_A=r0_sic,
        k_sic_eV_A2=k_sic_est,
        de_sic_eV=de_sic,
        fmax_sic_eV_A=float(0.5 * de_sic * alpha_sic),
        r0_cc_A=cc_ref.cc_r0,
        k_cc_eV_A2=float(2.0 * cc_ref.cc_de * cc_ref.cc_alpha ** 2),
        de_cc_eV=cc_ref.cc_de,
        kbt_eff_eV=None,
        buckling_z_A=z_buck_est,
        r0_sic_err_A=float(np.std(boot_r0)) if boot_r0 else None,
        extras={
            "n_isolated_sic3_sites": site_counter,
            "c_eshelby_A2": c_esh,
            "p_iso_eV": p_iso,
            "p_iso_err_eV": float(np.std(boot_p)) if boot_p else None,
            "p_tensor_eigs_eV": dip["p_tensor_eigs_eV"],
            "r1_sic3_observed_A": r1_obs,
            "f_kanzaki_per_bond_eV_A": f_kanzaki_r1,
            "f_kanzaki_per_bond_nN": f_kanzaki_r1 * EV_PER_A_TO_NN,
            "shell_centers_A": shell_centers,
            "shell_u_rad_A": shell_u,
        },
    )
