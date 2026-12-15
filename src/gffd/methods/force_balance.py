"""Track C (Temperature-Free): Athermal 'Graphene-as-Dynamometer' force balance & YBG inversion."""

from __future__ import annotations

import itertools
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

from gffd.compute import init_jax
from gffd.digital_twin import DigitalTwinParams, build_candidate_neighbors
from gffd.methods.base import (
    DEFAULT_R_GRID,
    TrackResult,
    extract_first_shell_distances,
    fit_morse_to_f,
    morse_f,
    morse_u,
)

_C_FORCE_JIT_CACHE: dict[tuple[int, int, float, float], Any] = {}


def _get_c_force_jit(n_pad: int, k_pad: int, cc_params: DigitalTwinParams):
    key = (n_pad, k_pad, cc_params.cc_de, cc_params.cc_lambda)
    if key in _C_FORCE_JIT_CACHE:
        return _C_FORCE_JIT_CACHE[key]

    @jax.jit
    def grad_fn(xy: jax.Array, nbr_idx: jax.Array, nbr_mask: jax.Array) -> jax.Array:
        def e_c_only(pos_xy: jax.Array) -> jax.Array:
            diff = pos_xy[:, None, :] - pos_xy[nbr_idx]
            r2 = jnp.sum(diff ** 2, axis=-1)
            r = jnp.sqrt(jnp.where(nbr_mask, r2, 1.0))

            u_cut = jnp.clip((r - cc_params.cc_r_on) / (cc_params.cc_r_off - cc_params.cc_r_on), 0.0, 1.0)
            fc = jnp.where(nbr_mask, 0.5 * (1.0 + jnp.cos(jnp.pi * u_cut)), 0.0)
            e_morse = (
                cc_params.cc_de * (1.0 - jnp.exp(-cc_params.cc_alpha * (r - cc_params.cc_r0))) ** 2
                - cc_params.cc_de
            )
            e_pair = 0.5 * jnp.sum(fc * e_morse)

            u_vec = jnp.where(nbr_mask[:, :, None], diff / jnp.maximum(r[:, :, None], 1e-12), 0.0)
            cos_ijk = jnp.einsum("ijd,ikd->ijk", u_vec, u_vec)
            mask_jk = nbr_mask[:, :, None] & nbr_mask[:, None, :] & (~jnp.eye(k_pad, dtype=bool)[None, :, :])
            e_3b = 0.5 * jnp.sum(
                jnp.where(
                    mask_jk,
                    cc_params.cc_lambda * fc[:, :, None] * fc[:, None, :] * (cos_ijk - cc_params.cc_cos0) ** 2,
                    0.0,
                )
            )
            return e_pair + e_3b

        return -jax.grad(e_c_only)(xy)

    _C_FORCE_JIT_CACHE[key] = grad_fn
    return grad_fn


def _c_only_lattice_forces_jax(
    pos_2d: np.ndarray,
    species: np.ndarray,
    cc_params: DigitalTwinParams | None = None,
) -> np.ndarray:
    """Compute exact 2D C-only graphene lattice force F_i^{C-lat} (eV/A) on every C atom."""
    init_jax()
    if cc_params is None:
        cc_params = DigitalTwinParams()
    n = len(pos_2d)
    pos3 = np.column_stack([pos_2d, np.zeros(n, dtype=np.float64)])
    nbr_idx_np, nbr_mask_np = build_candidate_neighbors(pos3, r_skin=2.5)
    is_c = species == 0
    nbr_mask_np = nbr_mask_np & is_c[:, None] & is_c[nbr_idx_np]

    n_pad = 128 if n <= 128 else ((n + 255) // 256) * 256
    k_cur = nbr_idx_np.shape[1]
    k_pad = max(8, k_cur)

    xy_pad = np.zeros((n_pad, 2), dtype=np.float64)
    xy_pad[:n] = pos_2d
    ni_pad = np.zeros((n_pad, k_pad), dtype=np.int32)
    ni_pad[:n, :k_cur] = nbr_idx_np
    nm_pad = np.zeros((n_pad, k_pad), dtype=bool)
    nm_pad[:n, :k_cur] = nbr_mask_np

    grad_fn = _get_c_force_jit(n_pad, k_pad, cc_params)
    forces = grad_fn(jnp.asarray(xy_pad), jnp.asarray(ni_pad), jnp.asarray(nm_pad))
    return np.asarray(forces, dtype=np.float64)[:n].copy()


def extract_dynamometer_samples(
    frames: dict[int, dict[str, np.ndarray]],
    cc_params: DigitalTwinParams | None = None,
    r_cc_min: float = 1.05,
    r_cc_max: float = 1.80,
    r_sic_min: float = 1.15,
    r_sic_max: float = 2.15,
) -> dict[str, np.ndarray]:
    """Measure F_SiC(r) directly at every symmetry-broken C_near_Si site from C-lattice force balance."""
    if cc_params is None:
        cc_params = DigitalTwinParams()
    r_obs: list[float] = []
    f_obs: list[float] = []
    f_perp: list[float] = []
    si_motifs: list[int] = []
    frame_ids: list[int] = []

    for fidx in sorted(frames.keys()):
        rec = frames[fidx]
        pos = rec["pos_A"]
        sp = rec["species"]
        mids = rec["motif_id"]
        si_ok = rec["si_quality_ok"]

        f_clat = _c_only_lattice_forces_jax(pos, sp, cc_params=cc_params)
        tree = cKDTree(pos)
        # Inspect C atoms bonded to Si (motif == 1 or any C near quality-verified Si)
        c_indices = np.where(sp == 0)[0]
        for ci in c_indices:
            nbrs = tree.query_ball_point(pos[ci], r=r_sic_max)
            c_nbrs = [
                j
                for j in nbrs
                if j != ci and sp[j] == 0 and r_cc_min <= np.linalg.norm(pos[j] - pos[ci]) <= r_cc_max
            ]
            si_nbrs = [
                j
                for j in nbrs
                if sp[j] == 1 and si_ok[j] and r_sic_min <= np.linalg.norm(pos[j] - pos[ci]) <= r_sic_max
            ]
            # Clean force-balance sites: C coordinated to exactly 2 C and 1 Si
            if len(c_nbrs) != 2 or len(si_nbrs) != 1:
                continue

            si = si_nbrs[0]
            vec_si = pos[ci] - pos[si]  # points Si -> C
            dist = float(np.linalg.norm(vec_si))
            u_hat = vec_si / dist
            u_perp = np.array([-u_hat[1], u_hat[0]])

            # Force balance: F_SiC + F_Clat = 0 => F_SiC . u_hat = -F_Clat . u_hat
            f_rad = float(-np.dot(f_clat[ci], u_hat))
            f_p = float(np.dot(f_clat[ci], u_perp))

            r_obs.append(dist)
            f_obs.append(f_rad)
            f_perp.append(f_p)
            si_motifs.append(int(mids[si]))
            frame_ids.append(int(fidx))

    return {
        "r_A": np.asarray(r_obs, dtype=np.float64),
        "f_eV_A": np.asarray(f_obs, dtype=np.float64),
        "f_perp_eV_A": np.asarray(f_perp, dtype=np.float64),
        "si_motif": np.asarray(si_motifs, dtype=np.int32),
        "frame_id": np.asarray(frame_ids, dtype=np.int32),
    }


def _compute_ybg_triplet_force(
    frames: dict[int, dict[str, np.ndarray]],
    r_grid: np.ndarray,
    kbt_eff_eV: float,
    samp: dict[str, np.ndarray],
) -> np.ndarray:
    """Compute Yvon-Born-Green (YBG) 2D pair force using PMF derivative + C-neighbor pull average."""
    d_sic = extract_first_shell_distances(frames)["sic"]
    dr = float(r_grid[1] - r_grid[0])
    edges = np.concatenate([[r_grid[0] - 0.5 * dr], r_grid + 0.5 * dr])
    h, _ = np.histogram(d_sic[(d_sic >= r_grid[0]) & (d_sic <= r_grid[-1])], bins=edges)
    g = gaussian_filter1d(h.astype(np.float64), sigma=3.0, mode="nearest") / np.maximum(2.0 * np.pi * r_grid, 1e-6)
    g = np.maximum(g, 1e-10)
    # Direct PMF force: F_pmf(r) = kBT * d/dr ln g(r)
    f_pmf = kbt_eff_eV * np.gradient(np.log(g), dr)

    # Estimate indirect C-lattice pull < -F_Clat . u_hat > binned by r_SiC
    f_indirect = np.zeros_like(r_grid)
    if len(samp["r_A"]) >= 20:
        for k, rk in enumerate(r_grid):
            m = np.abs(samp["r_A"] - rk) <= 0.12
            if np.sum(m) >= 5:
                f_indirect[k] = float(np.median(samp["f_eV_A"][m]))
    # Blend: YBG balances direct force with indirect lattice pull
    return 0.5 * (f_pmf + f_indirect)


def run_track_c(
    train_frames: dict[int, dict[str, np.ndarray]],
    dataset_name: str,
    kbt_ref_eV: float | None = None,
    n_bootstrap: int = 30,
    seed: int = 42,
) -> TrackResult:
    """Run Track C: temperature-free Graphene-as-Dynamometer force balance & YBG inversion."""
    r = DEFAULT_R_GRID
    cc_ref = DigitalTwinParams()
    samples = extract_dynamometer_samples(train_frames, cc_params=cc_ref)
    r_s = samples["r_A"]
    f_s = samples["f_eV_A"]
    motifs_s = samples["si_motif"]
    fids_s = samples["frame_id"]

    # Trim extreme >35 eV/A outliers (crowded/amorphous edge artifacts)
    clean = np.abs(f_s) < 35.0
    r_c, f_c = r_s[clean], f_s[clean]

    # Fit robust Morse force directly to (r_i, F_obs)
    r0_sic, de_sic, alpha_sic, k_sic = fit_morse_to_f(
        r_c, f_c, r0_bounds=(1.35, 1.95), de_bounds=(0.8, 8.0), alpha_bounds=(0.7, 3.2)
    )
    u_sic = morse_u(r, r0_sic, de_sic, alpha_sic)
    f_sic = morse_f(r, r0_sic, de_sic, alpha_sic)

    # Also compute binned nonparametric force medians
    bin_edges = np.linspace(1.25, 2.05, 17)
    bin_r, bin_f, bin_err = [], [], []
    for lo, hi in itertools.pairwise(bin_edges):
        m = (r_c >= lo) & (r_c < hi)
        if np.sum(m) >= 8:
            bin_r.append(0.5 * (lo + hi))
            bin_f.append(float(np.median(f_c[m])))
            bin_err.append(float(np.std(f_c[m]) / np.sqrt(np.sum(m))))

    # Check planar Si-C4 subset vs buckled Si-C3 subset + geometric 3D deprojection (z ~ 0.60 A)
    si_c4_mask = clean & (motifs_s == 11)
    si_c4_fit = None
    if np.sum(si_c4_mask) >= 12:
        r0_4, de_4, _al_4, k_4 = fit_morse_to_f(r_s[si_c4_mask], f_s[si_c4_mask], r0_bounds=(1.45, 2.00))
        si_c4_fit = {"n": int(np.sum(si_c4_mask)), "r0_A": r0_4, "de_eV": de_4, "k_eV_A2": k_4}

    z_buck = 0.60
    r_3d = np.where(motifs_s[clean] == 10, np.sqrt(r_c ** 2 + z_buck ** 2), r_c)
    cos_phi = np.where(motifs_s[clean] == 10, r_c / np.maximum(r_3d, 1e-6), 1.0)
    f_3d = f_c / np.maximum(cos_phi, 0.4)
    r0_3d, de_3d, al_3d, k_3d = fit_morse_to_f(r_3d, f_3d, r0_bounds=(1.45, 2.00))

    # YBG curve if reference kBT provided
    ybg_curve = (
        _compute_ybg_triplet_force(train_frames, r, kbt_ref_eV, samples).tolist()
        if kbt_ref_eV is not None
        else []
    )

    # Frame bootstrap for uncertainty
    rng = np.random.default_rng(seed)
    u_frames = np.unique(fids_s[clean])
    boot_r0, boot_k, boot_de = [], [], []
    if len(u_frames) >= 5:
        for _ in range(n_bootstrap):
            chosen = rng.choice(u_frames, size=len(u_frames), replace=True)
            idx_list = [np.where(fids_s[clean] == fid)[0] for fid in chosen]
            idx_b = np.concatenate(idx_list)
            if len(idx_b) < 20:
                continue
            r0_b, de_b, _, k_b = fit_morse_to_f(
                r_c[idx_b], f_c[idx_b], r0_bounds=(1.35, 1.95), de_bounds=(0.8, 8.0)
            )
            boot_r0.append(r0_b)
            boot_k.append(k_b)
            boot_de.append(de_b)

    u_cc = morse_u(r, cc_ref.cc_r0, cc_ref.cc_de, cc_ref.cc_alpha)
    f_cc = morse_f(r, cc_ref.cc_r0, cc_ref.cc_de, cc_ref.cc_alpha)

    return TrackResult(
        track_id="track_C",
        name="Athermal Force Balance (Dynamometer)",
        dataset=dataset_name,
        is_3d_deprojected=False,
        temperature_free=True,
        r_grid_A=r,
        u_sic_eV=u_sic,
        f_sic_eV_A=f_sic,
        u_cc_eV=u_cc,
        f_cc_eV_A=f_cc,
        r0_sic_A=r0_sic,
        k_sic_eV_A2=k_sic,
        de_sic_eV=de_sic,
        fmax_sic_eV_A=float(0.5 * de_sic * alpha_sic),
        r0_cc_A=cc_ref.cc_r0,
        k_cc_eV_A2=float(2.0 * cc_ref.cc_de * cc_ref.cc_alpha ** 2),
        de_cc_eV=cc_ref.cc_de,
        kbt_eff_eV=None,
        r0_sic_err_A=float(np.std(boot_r0)) if boot_r0 else None,
        k_sic_err_eV_A2=float(np.std(boot_k)) if boot_k else None,
        de_sic_err_eV=float(np.std(boot_de)) if boot_de else None,
        extras={
            "n_dynamometer_sites": int(np.sum(clean)),
            "f_perp_median_eV_A": float(np.median(samples["f_perp_eV_A"][clean])) if np.any(clean) else float("nan"),
            "f_perp_iqr_eV_A": float(np.quantile(samples["f_perp_eV_A"][clean], 0.75) - np.quantile(samples["f_perp_eV_A"][clean], 0.25)) if np.any(clean) else float("nan"),
            "binned_r_A": bin_r,
            "binned_f_eV_A": bin_f,
            "binned_f_sem_eV_A": bin_err,
            "si_c4_planar_subset": si_c4_fit,
            "deprojected_3d_estimate": {"r0_3d_A": r0_3d, "de_3d_eV": de_3d, "alpha_3d_Ainv": al_3d, "k_3d_eV_A2": k_3d},
            "ybg_f_sic_eV_A": ybg_curve,
        },
    )
