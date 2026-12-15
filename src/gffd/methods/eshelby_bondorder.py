"""Track D v4: Fast multi-motif 3D coordination bond-order Eshelby & hybrid MAP engine."""

from __future__ import annotations

import itertools
import time
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree

from gffd.compute import EV_PER_A_TO_NN, GRAPHENE_CC_A, init_jax
from gffd.digital_twin import DigitalTwinParams
from gffd.methods.base import DEFAULT_R_GRID, TrackResult
from gffd.methods.elastic_dipole import (
    _REF_LATTICE,
    calibrate_graphene_dipole_factor,
    estimate_eshelby_multipole_v3,
)


def _generate_divacancy_patch(a: float = GRAPHENE_CC_A) -> np.ndarray:
    """Shift monovacancy lattice to bond midpoint (0, 0) and remove both dimer atoms."""
    shifted = _REF_LATTICE - np.array([0.0, 0.5 * a], dtype=np.float64)
    d = np.linalg.norm(shifted, axis=1)
    return shifted[(d > 0.85) & (d <= 9.2)]


_REF_DIVACANCY = _generate_divacancy_patch()


def morse_bo_u(
    r: np.ndarray | float,
    r0: float,
    de: float,
    alpha: float,
    gamma_bo: float = 0.0,
    z_coord: float = 3.0,
) -> np.ndarray:
    """Abell/Tersoff-Morse pair potential U(r; Z) reducing to Morse at Z=3."""
    r_arr = np.asarray(r, dtype=np.float64)
    b = float(np.exp(-gamma_bo * (z_coord - 3.0)))
    exp_t = np.exp(-alpha * (r_arr - r0))
    return de * (exp_t ** 2 - 2.0 * b * exp_t)


def morse_bo_f(
    r: np.ndarray | float,
    r0: float,
    de: float,
    alpha: float,
    gamma_bo: float = 0.0,
    z_coord: float = 3.0,
) -> np.ndarray:
    """Restoring pair force F(r; Z) = -dU/dr; positive outward for r < r_eq(Z)."""
    r_arr = np.asarray(r, dtype=np.float64)
    b = float(np.exp(-gamma_bo * (z_coord - 3.0)))
    exp_t = np.exp(-alpha * (r_arr - r0))
    return 2.0 * alpha * de * (exp_t ** 2 - b * exp_t)


def effective_bond_props(
    r0: float,
    de: float,
    alpha: float,
    gamma_bo: float,
    z_coord: float,
) -> tuple[float, float, float]:
    """Return exact (r_eq, De_eff, k_eff) at effective coordination z_coord."""
    b = float(np.exp(-gamma_bo * (z_coord - 3.0)))
    r_eq = float(r0 + gamma_bo * (z_coord - 3.0) / max(alpha, 1e-6))
    de_eff = float(de * (b ** 2))
    k_eff = float(2.0 * de_eff * (alpha ** 2))
    return r_eq, de_eff, k_eff


def _align_ideal_lattice_fast(
    rel_c: np.ndarray,
    ref_lattice: np.ndarray = _REF_LATTICE,
    r_inner_ref: float = 3.8,
    r_outer_ref: float = 8.4,
    r_excl_center: float = 0.85,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Fast 6-fold Fourier-seeded Kabsch alignment (~6x faster than 30-angle brute scan)."""
    d_obs = np.linalg.norm(rel_c, axis=1)
    outer_obs = rel_c[(d_obs >= r_inner_ref - 0.5) & (d_obs <= r_outer_ref + 0.6)]
    if len(outer_obs) < 12:
        return None

    ref_d = np.linalg.norm(ref_lattice, axis=1)
    ref_outer = ref_lattice[(ref_d >= r_inner_ref) & (ref_d <= r_outer_ref)]
    if len(ref_outer) < 12:
        return None

    pairs = cKDTree(outer_obs).query_pairs(r=1.78, output_type="ndarray")
    if len(pairs) >= 6:
        dv = outer_obs[pairs[:, 1]] - outer_obs[pairs[:, 0]]
        dl = np.linalg.norm(dv, axis=1)
        keep = (dl >= 1.05) & (dl <= 1.78)
        if np.sum(keep) >= 6:
            ang = np.arctan2(dv[keep, 1], dv[keep, 0])
            phi6 = np.arctan2(np.sum(np.sin(6.0 * ang)), np.sum(np.cos(6.0 * ang))) / 6.0
            cand_angles = [phi6 - 0.5 * np.pi, phi6 - np.pi / 3.0, phi6, phi6 + np.pi / 6.0]
        else:
            cand_angles = np.linspace(0.0, 50.0, 6) * (np.pi / 180.0)
    else:
        cand_angles = np.linspace(0.0, 50.0, 6) * (np.pi / 180.0)

    tree_obs = cKDTree(rel_c)
    best_err = np.inf
    best_rot = 0.0
    for th in cand_angles:
        c, s = float(np.cos(th)), float(np.sin(th))
        rot = np.array([[c, -s], [s, c]], dtype=np.float64)
        dists, _ = tree_obs.query(ref_outer @ rot.T, k=1)
        err = float(np.median(dists))
        if err < best_err:
            best_err = err
            best_rot = float(th)

    shift = np.zeros(2, dtype=np.float64)
    rot = np.array([[np.cos(best_rot), -np.sin(best_rot)], [np.sin(best_rot), np.cos(best_rot)]])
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

    ref_inner = ref_lattice[ref_d > r_excl_center]
    ref_aligned = ref_inner @ rot.T + shift[None, :]
    dists, idxs = tree_obs.query(ref_aligned, k=1)
    good = dists < 0.55
    if np.sum(good) < 8:
        return None
    u_disp = rel_c[idxs[good]] - ref_aligned[good]
    r_ideal = ref_aligned[good] - shift[None, :]
    return r_ideal, u_disp, shift


def _csc_angles_deg(center: np.ndarray, nbr_pts: np.ndarray) -> list[float]:
    """Compute all pairwise 2D C-Si-C angles (degrees) around a Si center."""
    vecs = nbr_pts - center[None, :]
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    u = vecs / np.maximum(norms, 1e-8)
    out = []
    m = len(u)
    for i in range(m):
        for j in range(i + 1, m):
            out.append(float(np.degrees(np.arccos(np.clip(np.dot(u[i], u[j]), -1.0, 1.0)))))
    return out


_PATCH_FORCE_VMAP_CACHE: Any = None


def _get_patch_c_forces_vmap():
    """Fixed-shape (M, 48, 2) vmapped JAX C-lattice force evaluator (0 recompiles across datasets)."""
    global _PATCH_FORCE_VMAP_CACHE
    if _PATCH_FORCE_VMAP_CACHE is not None:
        return _PATCH_FORCE_VMAP_CACHE

    init_jax()
    cc = DigitalTwinParams()
    n_p = 48
    eye = jnp.eye(n_p, dtype=bool)
    mask_jk_base = ~eye[:, :, None] & ~eye[:, None, :] & ~eye[None, :, :]

    def _one_patch_forces(xy: jax.Array, active_c: jax.Array) -> jax.Array:
        def _e_patch(pos_xy: jax.Array) -> jax.Array:
            diff = pos_xy[:, None, :] - pos_xy[None, :, :]
            r2 = jnp.sum(diff ** 2, axis=-1)
            pair_ok = (~eye) & active_c[:, None] & active_c[None, :]
            r = jnp.sqrt(jnp.where(pair_ok, r2, 1.0))
            u_cut = jnp.clip((r - cc.cc_r_on) / (cc.cc_r_off - cc.cc_r_on), 0.0, 1.0)
            fc = jnp.where(pair_ok, 0.5 * (1.0 + jnp.cos(jnp.pi * u_cut)), 0.0)
            e_morse = cc.cc_de * (1.0 - jnp.exp(-cc.cc_alpha * (r - cc.cc_r0))) ** 2 - cc.cc_de
            e_pair = 0.5 * jnp.sum(fc * e_morse)

            u_vec = jnp.where(pair_ok[:, :, None], diff / jnp.maximum(r[:, :, None], 1e-12), 0.0)
            cos_ijk = jnp.einsum("ijd,ikd->ijk", u_vec, u_vec)
            e_3b = 0.5 * jnp.sum(
                jnp.where(
                    mask_jk_base,
                    cc.cc_lambda * fc[:, :, None] * fc[:, None, :] * (cos_ijk - cc.cc_cos0) ** 2,
                    0.0,
                )
            )
            return e_pair + e_3b

        return -jax.grad(_e_patch)(xy)

    _PATCH_FORCE_VMAP_CACHE = jax.jit(jax.vmap(_one_patch_forces, in_axes=(0, 0)))
    return _PATCH_FORCE_VMAP_CACHE


def _extract_local_patch_dynamometer(
    patch_specs: list[tuple[np.ndarray, np.ndarray, int, int]],
) -> dict[str, np.ndarray]:
    """Compute C-lattice dynamometer forces on local 48-atom patches via one vmapped JAX call."""
    if not patch_specs:
        return {
            "r_A": np.empty(0, dtype=np.float64),
            "f_eV_A": np.empty(0, dtype=np.float64),
            "si_motif": np.empty(0, dtype=np.int32),
            "frame_id": np.empty(0, dtype=np.int32),
        }

    m = len(patch_specs)
    n_p = 48
    xy_batch = np.zeros((m, n_p, 2), dtype=np.float64)
    act_batch = np.zeros((m, n_p), dtype=bool)
    c1_indices: list[np.ndarray] = []

    for idx, (c_rel, si_nbr_mask, _, _) in enumerate(patch_specs):
        k = min(len(c_rel), n_p)
        xy_batch[idx, :k] = c_rel[:k]
        act_batch[idx, :k] = True
        c1_indices.append(np.where(si_nbr_mask[:k])[0])

    fn = _get_patch_c_forces_vmap()
    forces_batch = np.asarray(fn(jnp.asarray(xy_batch), jnp.asarray(act_batch)), dtype=np.float64)

    r_out, f_out, m_out, fid_out = [], [], [], []
    for idx, (_, _, mid, fidx) in enumerate(patch_specs):
        c_rel = xy_batch[idx]
        act = act_batch[idx]
        active_coords = c_rel[act]
        for ci in c1_indices[idx]:
            # Only use clean C_near_Si atoms bonded to exactly 2 interior C atoms (matches Track C/v1 rule)
            dc_neighbors = np.linalg.norm(active_coords - c_rel[ci][None, :], axis=1)
            n_c_nbrs = int(np.sum((dc_neighbors >= 1.05) & (dc_neighbors <= 1.80)))
            if n_c_nbrs != 2:
                continue
            dist = float(np.linalg.norm(c_rel[ci]))
            if not (1.15 <= dist <= 2.15):
                continue
            u_hat = c_rel[ci] / dist
            f_rad = float(-np.dot(forces_batch[idx, ci], u_hat))
            r_out.append(dist)
            f_out.append(f_rad)
            m_out.append(mid)
            fid_out.append(fidx)

    return {
        "r_A": np.asarray(r_out, dtype=np.float64),
        "f_eV_A": np.asarray(f_out, dtype=np.float64),
        "si_motif": np.asarray(m_out, dtype=np.int32),
        "frame_id": np.asarray(fid_out, dtype=np.int32),
    }


def extract_multimotif_eshelby_data(
    train_frames: dict[int, dict[str, np.ndarray]],
    use_dynamometer: bool = True,
) -> dict[str, Any]:
    """Extract multi-motif Eshelby strain fields, 2D bond geometry, and local C-lattice forces."""
    all_r3, all_u3, site3_ids, site3_fids = [], [], [], []
    r1_c3_list = []
    b3_list, b3_fids, ang3_list = [], [], []

    all_r4, all_u4, site4_ids, site4_fids = [], [], [], []
    b4_list, b4_fids, r1_c4_list = [], [], []

    b2_list, b2_fids = [], []
    sisi_list, sisi_fids = [], []
    patch_specs: list[tuple[np.ndarray, np.ndarray, int, int]] = []

    per_frame_sites: dict[int, list[dict[str, Any]]] = {}
    s3_cnt = 0
    s4_cnt = 0

    for fidx in sorted(train_frames.keys()):
        rec = train_frames[fidx]
        pos = rec["pos_A"]
        sp = rec["species"]
        mids = rec["motif_id"]
        c_pos = pos[sp == 0]
        si_pos = pos[sp == 1]
        per_frame_sites[fidx] = []
        if len(c_pos) < 20:
            continue

        tc = cKDTree(c_pos)

        # Si-C3 interior sites (mids == 10)
        for s in np.where((sp == 1) & (mids == 10))[0]:
            rel_c = c_pos - pos[s][None, :]
            dc = np.linalg.norm(rel_c, axis=1)
            in_nbr = (dc > 0.70) & (dc <= 2.15)
            d_ok = dc[in_nbr]
            if len(d_ok) == 3:
                b3_list.append(np.sort(d_ok))
                b3_fids.append(int(fidx))
                ang3_list.append(_csc_angles_deg(pos[s], c_pos[in_nbr]))

            if use_dynamometer:
                in_patch = dc <= 5.4
                c_p = rel_c[in_patch]
                dp = dc[in_patch]
                order = np.argsort(dp)[:48]
                c_p = c_p[order]
                dp = dp[order]
                patch_specs.append((c_p, (dp > 0.70) & (dp <= 2.15), 10, int(fidx)))

            near = rel_c[dc <= 9.0]
            aligned = _align_ideal_lattice_fast(near, _REF_LATTICE, r_excl_center=0.50)
            if aligned is None:
                continue
            r_id, u_d, _ = aligned
            rn = np.linalg.norm(r_id, axis=1)
            m1 = rn < 1.80
            if np.sum(m1) == 3:
                r1_vals = rn[m1] + np.sum(u_d[m1] * (r_id[m1] / rn[m1, None]), axis=1)
                r1_c3_list.extend(r1_vals.tolist())
            all_r3.append(r_id)
            all_u3.append(u_d)
            site3_ids.append(np.full(len(r_id), s3_cnt, dtype=np.int32))
            site3_fids.append(int(fidx))
            per_frame_sites[fidx].append(
                {
                    "motif": "Si_C3",
                    "si_pos_A": pos[s].copy(),
                    "r_ideal": r_id,
                    "u_disp": u_d,
                }
            )
            s3_cnt += 1

        # Si-C4 planar divacancies (mids == 11)
        for s in np.where((sp == 1) & (mids == 11))[0]:
            rel_c = c_pos - pos[s][None, :]
            dc = np.linalg.norm(rel_c, axis=1)
            d_ok = np.sort(dc[(dc > 0.70) & (dc <= 2.20)])
            if len(d_ok) == 4:
                b4_list.append(d_ok)
                b4_fids.append(int(fidx))

            if use_dynamometer:
                in_patch = dc <= 5.4
                c_p = rel_c[in_patch]
                dp = dc[in_patch]
                order = np.argsort(dp)[:48]
                c_p = c_p[order]
                dp = dp[order]
                patch_specs.append((c_p, (dp > 0.70) & (dp <= 2.20), 11, int(fidx)))

            near = rel_c[dc <= 9.0]
            aligned = _align_ideal_lattice_fast(near, _REF_DIVACANCY, r_excl_center=0.85)
            if aligned is not None:
                r_id, u_d, _ = aligned
                rn = np.linalg.norm(r_id, axis=1)
                m1 = rn < 2.05
                if np.sum(m1) == 4:
                    r1_vals = rn[m1] + np.sum(u_d[m1] * (r_id[m1] / rn[m1, None]), axis=1)
                    r1_c4_list.extend(r1_vals.tolist())
                all_r4.append(r_id)
                all_u4.append(u_d)
                site4_ids.append(np.full(len(r_id), s4_cnt, dtype=np.int32))
                site4_fids.append(int(fidx))
                per_frame_sites[fidx].append(
                    {
                        "motif": "Si_C4",
                        "si_pos_A": pos[s].copy(),
                        "r_ideal": r_id,
                        "u_disp": u_d,
                    }
                )
                s4_cnt += 1

        # Si-C2 edge sites (mids == 12)
        for s in np.where((sp == 1) & (mids == 12))[0]:
            nbrs = tc.query_ball_point(pos[s], r=2.20)
            d_vec = np.linalg.norm(c_pos[nbrs] - pos[s][None, :], axis=1)
            d_ok = np.sort(d_vec[d_vec > 0.70])
            if len(d_ok) == 2:
                b2_list.append(d_ok)
                b2_fids.append(int(fidx))

        # Si-Si dimer distances (mids == 14)
        if len(si_pos) >= 2:
            tsi = cKDTree(si_pos)
            for s in np.where((sp == 1) & (mids == 14))[0]:
                nbrs = tsi.query_ball_point(pos[s], r=2.90)
                ds = np.linalg.norm(si_pos[nbrs] - pos[s][None, :], axis=1)
                ds = ds[ds > 1.40]
                if len(ds):
                    sisi_list.append(float(np.min(ds)))
                    sisi_fids.append(int(fidx))

    dyn = _extract_local_patch_dynamometer(patch_specs) if use_dynamometer else _extract_local_patch_dynamometer([])

    return {
        "n_c3_sites": s3_cnt,
        "n_c4_sites": s4_cnt,
        "all_r3": all_r3,
        "all_u3": all_u3,
        "site3_ids": site3_ids,
        "site3_fids": np.asarray(site3_fids, dtype=np.int32),
        "r1_c3_A": np.asarray(r1_c3_list, dtype=np.float64),
        "b3": np.asarray(b3_list, dtype=np.float64) if b3_list else np.empty((0, 3), dtype=np.float64),
        "b3_fids": np.asarray(b3_fids, dtype=np.int32),
        "ang3_deg": np.asarray(ang3_list, dtype=np.float64) if ang3_list else np.empty((0, 3), dtype=np.float64),
        "all_r4": all_r4,
        "all_u4": all_u4,
        "site4_ids": site4_ids,
        "site4_fids": np.asarray(site4_fids, dtype=np.int32),
        "r1_c4_A": np.asarray(r1_c4_list, dtype=np.float64),
        "b4": np.asarray(b4_list, dtype=np.float64) if b4_list else np.empty((0, 4), dtype=np.float64),
        "b4_fids": np.asarray(b4_fids, dtype=np.int32),
        "b2": np.asarray(b2_list, dtype=np.float64) if b2_list else np.empty((0, 2), dtype=np.float64),
        "b2_fids": np.asarray(b2_fids, dtype=np.int32),
        "b_sisi": np.asarray(sisi_list, dtype=np.float64),
        "b_sisi_fids": np.asarray(sisi_fids, dtype=np.int32),
        "dyn": dyn,
        "per_frame_sites": per_frame_sites,
    }


def _slice_extracted_by_frame(mm: dict[str, Any], max_frame: int) -> dict[str, Any]:
    """Slice pre-extracted multi-motif data up to `frame_id <= max_frame` in O(1)."""
    sel3_idx = np.where(mm["site3_fids"] <= max_frame)[0]
    sel4_idx = np.where(mm["site4_fids"] <= max_frame)[0]
    m_b3 = mm["b3_fids"] <= max_frame
    m_b4 = mm["b4_fids"] <= max_frame
    m_b2 = mm["b2_fids"] <= max_frame
    m_sisi = mm["b_sisi_fids"] <= max_frame
    m_dyn = mm["dyn"]["frame_id"] <= max_frame

    return {
        "n_c3_sites": len(sel3_idx),
        "n_c4_sites": len(sel4_idx),
        "all_r3": [mm["all_r3"][i] for i in sel3_idx],
        "all_u3": [mm["all_u3"][i] for i in sel3_idx],
        "site3_ids": [np.full(len(mm["all_r3"][i]), k, dtype=np.int32) for k, i in enumerate(sel3_idx)],
        "r1_c3_A": mm["b3"][m_b3].ravel() if np.any(m_b3) else mm["r1_c3_A"],
        "b3": mm["b3"][m_b3],
        "ang3_deg": mm["ang3_deg"][m_b3],
        "all_r4": [mm["all_r4"][i] for i in sel4_idx],
        "all_u4": [mm["all_u4"][i] for i in sel4_idx],
        "site4_ids": [np.full(len(mm["all_r4"][i]), k, dtype=np.int32) for k, i in enumerate(sel4_idx)],
        "r1_c4_A": mm["b4"][m_b4].ravel() if np.any(m_b4) else mm["r1_c4_A"],
        "b4": mm["b4"][m_b4],
        "b2": mm["b2"][m_b2],
        "b_sisi": mm["b_sisi"][m_sisi],
        "dyn": {k: v[m_dyn] for k, v in mm["dyn"].items()},
    }


def _compute_4atom_pyramidal_forces_jax(
    r1_in: jax.Array,
    z_h: jax.Array,
    r0: jax.Array,
    de: jax.Array,
    alpha: jax.Array,
    si_lambda: jax.Array,
    si_cos0: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Exact 3D Si-C3 pyramidal radial force F_r (per bond), vertical force F_z, and angle (deg)."""

    def _e_pyr(r1: jax.Array, z: jax.Array) -> jax.Array:
        r3 = jnp.sqrt(r1 ** 2 + z ** 2 + 1e-12)
        u_cut = jnp.clip((r3 - (r0 + 0.35)) / 0.37, 0.0, 1.0)
        fc = 0.5 * (1.0 + jnp.cos(jnp.pi * u_cut))
        exp_t = jnp.exp(-alpha * (r3 - r0))
        u_pair = de * (exp_t ** 2 - 2.0 * exp_t)
        cos_th = (z ** 2 - 0.5 * (r1 ** 2)) / (r3 ** 2)
        return 3.0 * fc * u_pair + 3.0 * (fc ** 2) * si_lambda * ((cos_th - si_cos0) ** 2)

    de_dr1, de_dz = jax.grad(_e_pyr, argnums=(0, 1))(r1_in, z_h)
    f_rad_per_bond = -de_dr1 / 3.0
    f_vert = -de_dz

    r3 = jnp.sqrt(r1_in ** 2 + z_h ** 2 + 1e-12)
    cos_3d = (z_h ** 2 - 0.5 * (r1_in ** 2)) / (r3 ** 2)
    th3_deg = jnp.degrees(jnp.arccos(jnp.clip(cos_3d, -0.99, 0.99)))
    return f_rad_per_bond, f_vert, th3_deg, r3


def _estimate_dyn_c4_stiffness(
    dyn: dict[str, np.ndarray],
    sigma_loc_A: float = 0.038,
) -> tuple[float | None, float | None, np.ndarray, np.ndarray]:
    """Extract noise-deattenuated temperature-free planar Si-C4 C-lattice force-vs-r slope."""
    if len(dyn["r_A"]) < 10:
        return None, None, np.empty(0), np.empty(0)
    m4 = (
        (dyn["si_motif"] == 11)
        & (dyn["r_A"] >= 1.42)
        & (dyn["r_A"] <= 1.96)
        & (np.abs(dyn["f_eV_A"]) < 30.0)
    )
    if np.sum(m4) < 15:
        return None, None, np.empty(0), np.empty(0)
    r4 = dyn["r_A"][m4]
    f4 = dyn["f_eV_A"][m4]

    qs = np.linspace(0.05, 0.95, 7)
    edges = np.quantile(r4, qs)
    br, bf = [], []
    for lo, hi in itertools.pairwise(edges):
        msk = (r4 >= lo) & (r4 <= hi + 1e-9)
        if np.sum(msk) >= 3:
            br.append(float(np.median(r4[msk])))
            bf.append(float(np.median(f4[msk])))
    if len(br) >= 3:
        br_arr, bf_arr = np.asarray(br), np.asarray(bf)
        slope_raw = float(-np.polyfit(br_arr, bf_arr, 1)[0])
        # Errors-in-variables attenuation reversal for sigma_loc localization noise
        var_r = float(np.var(r4))
        att = max(1.0 - 2.0 * (sigma_loc_A ** 2) / max(var_r, 3.0 * sigma_loc_A ** 2), 0.60)
        slope = slope_raw / att
        if 5.0 <= slope <= 35.0:
            r0_dyn = float(np.median(r4))
            return slope, r0_dyn, br_arr, bf_arr
    return None, None, np.empty(0), np.empty(0)


_OPT_CACHE: dict[bool, tuple[Any, Any]] = {}


def _build_jax_objectives(temperature_free: bool) -> tuple[Any, Any]:
    """Compile dataset-agnostic JAX value_and_grad and hessian for Track D v4."""
    if temperature_free in _OPT_CACHE:
        return _OPT_CACHE[temperature_free]

    init_jax()
    r_quad = jnp.linspace(1.15, 2.55, 113, dtype=jnp.float64)
    dr_quad = float(r_quad[1] - r_quad[0])
    z_grid = jnp.linspace(0.0, 1.05, 45, dtype=jnp.float64)

    def _objective(theta: jax.Array, data: dict[str, jax.Array]) -> jax.Array:
        r0 = theta[0]
        log_de = theta[1]
        alpha = theta[2]
        gamma_bo = theta[3]
        log_lam = theta[4]
        si_cos0 = theta[5]
        z0 = theta[6]
        log_sz = theta[7] if not temperature_free else jnp.log(0.11)
        log_s_strain = theta[8] if not temperature_free else jnp.log(0.06)

        de = jnp.exp(log_de)
        si_lam = jnp.exp(log_lam)
        sz = jnp.exp(log_sz)
        s_strain = jnp.exp(log_s_strain)
        k3 = 2.0 * de * (alpha ** 2)

        # 1. Temperature-free 3D Eshelby Kanzaki balance + exact vertical buckling equilibrium
        r1_c3 = data["r1_c3"]
        f_k3 = data["f_k3"]
        sig_fk3 = data["sig_fk3"]
        f_r_pred, f_z_pred, th3_deg, _ = _compute_4atom_pyramidal_forces_jax(
            r1_c3, z0, r0, de, alpha, si_lam, si_cos0
        )
        loss_esh3 = 6.0 * 0.5 * ((f_r_pred - f_k3) / sig_fk3) ** 2
        loss_vert = 8.0 * 0.5 * (f_z_pred / 0.10) ** 2

        # 2. Temperature-free planar Si-C4 equilibrium (dipole + geometry + dynamometer slope)
        b4_val = jnp.exp(-gamma_bo * 1.0)
        r0_c4_pred = r0 + gamma_bo / jnp.maximum(alpha, 0.5)
        r0_c2_pred = r0 - gamma_bo / jnp.maximum(alpha, 0.5)
        de_c4_pred = de * (b4_val ** 2)
        k4_pred = 2.0 * de_c4_pred * (alpha ** 2)

        r1_c4 = data["r1_c4"]
        f_k4 = data["f_k4"]
        sig_fk4 = data["sig_fk4"]
        exp_c4 = jnp.exp(-alpha * (r1_c4 - r0))
        f_c4_pred = 2.0 * alpha * de * (exp_c4 ** 2 - b4_val * exp_c4)
        loss_esh4 = data["has_c4_dip"] * 0.4 * 0.5 * ((f_c4_pred - f_k4) / sig_fk4) ** 2

        # Local C-lattice dynamometer stiffness on planar Si-C4 (using bin-slope uncertainty ~4.8 eV/A^2)
        loss_dyn = data["has_dyn_k4"] * 3.0 * 0.5 * ((k4_pred - data["k4_dyn"]) / 4.8) ** 2
        loss_r4_geom = data["has_b4"] * 8.0 * 0.5 * ((r0_c4_pred - data["r4_med"]) / 0.035) ** 2
        loss_r2_geom = data["has_b2"] * 2.5 * 0.5 * ((r0_c2_pred - data["r2_med"]) / 0.065) ** 2
        # Soft pyramidal 3D angle sanity check (sp3-like C-Si-C 106-114 deg)
        loss_ang = 1.5 * 0.5 * ((th3_deg - 109.5) / 4.5) ** 2

        if temperature_free:
            # Strictly ZERO kBT: pure mechanics + multi-motif geometry + dynamometer curvature
            loss_data = loss_esh3 + loss_vert + loss_esh4 + loss_dyn + loss_r4_geom + loss_r2_geom + loss_ang
            prior = (
                0.5 * ((de - 3.45) / 0.75) ** 2
                + 0.5 * ((k3 - 17.5) / 4.2) ** 2
                + 0.5 * (gamma_bo / 0.25) ** 2
                + 0.5 * ((si_lam - 0.95) / 0.45) ** 2
                + 0.5 * ((si_cos0 + 0.37) / 0.05) ** 2
                + 0.5 * ((z0 - 0.62) / 0.14) ** 2
            )
            return loss_data + prior

        # Hybrid mode: fuse temperature-free mechanics above with CRLB + lattice-strain latent-z NLL
        kbt_eff = data["kbt_eff"]
        sig_tot2 = 2.0 * (data["sigma_loc"] ** 2) + s_strain ** 2
        kbt_obs = kbt_eff + 0.5 * k3 * sig_tot2

        def _u3(d: jax.Array) -> jax.Array:
            et = jnp.exp(-alpha * (d - r0))
            return de * (et ** 2 - 2.0 * et)

        log_w_q = -_u3(r_quad) / kbt_obs + jnp.log(r_quad)
        mlw = jnp.max(log_w_q)
        log_z_q = mlw + jnp.log(jnp.sum(jnp.exp(log_w_q - mlw)) * dr_quad)

        b3 = data["b3"]
        b3_mask = data["b3_mask"]
        r3_mat = jnp.sqrt(b3[:, :, None] ** 2 + z_grid[None, None, :] ** 2)
        lp3 = -_u3(r3_mat) / kbt_obs + jnp.log(jnp.maximum(b3[:, :, None], 0.5)) - log_z_q
        p3 = jnp.exp(jnp.clip(lp3, -35.0, 15.0))
        lpm = jnp.log(0.95 * p3 + 0.05 / 1.10)
        lpz = -0.5 * ((z_grid - z0) / sz) ** 2 - jnp.log(sz)
        lpz = lpz - jax.scipy.special.logsumexp(lpz)
        marg3 = jax.scipy.special.logsumexp(jnp.sum(lpm, axis=1) + lpz[None, :], axis=1)
        # Balanced weight so thermal bond spread refines (De, z0, r0) while dynamometer + Eshelby anchor k
        nll_3 = -0.05 * jnp.sum(jnp.where(b3_mask, marg3, 0.0))

        b4 = data["b4"]
        b4_mask = data["b4_mask"]
        et4 = jnp.exp(-alpha * (b4 - r0))
        u4_val = de * (et4 ** 2 - 2.0 * b4_val * et4) + de_c4_pred
        log_w4_q = (
            -(de * (jnp.exp(-alpha * (r_quad - r0)) ** 2 - 2.0 * b4_val * jnp.exp(-alpha * (r_quad - r0))) + de_c4_pred)
            / kbt_obs
            + jnp.log(r_quad)
        )
        m4w = jnp.max(log_w4_q)
        log_z4_q = m4w + jnp.log(jnp.sum(jnp.exp(log_w4_q - m4w)) * dr_quad)
        lp4 = -u4_val / kbt_obs + jnp.log(jnp.maximum(b4, 0.5)) - log_z4_q
        p4 = jnp.exp(jnp.clip(lp4, -35.0, 15.0))
        nll_4 = -0.05 * jnp.sum(jnp.where(b4_mask, jnp.sum(jnp.log(0.95 * p4 + 0.05 / 1.10), axis=1), 0.0))

        prior = (
            0.5 * ((de - 3.45) / 0.55) ** 2
            + 0.5 * ((k3 - 17.5) / 4.2) ** 2
            + 0.5 * (gamma_bo / 0.25) ** 2
            + 0.5 * ((si_lam - 0.95) / 0.45) ** 2
            + 0.5 * ((si_cos0 + 0.37) / 0.05) ** 2
            + 0.5 * ((z0 - 0.62) / 0.12) ** 2
            + 0.5 * ((sz - 0.12) / 0.05) ** 2
            + 0.5 * ((s_strain - 0.07) / 0.03) ** 2
        )
        return (
            loss_esh3
            + loss_vert
            + loss_esh4
            + loss_dyn
            + loss_r4_geom
            + loss_r2_geom
            + loss_ang
            + nll_3
            + nll_4
            + prior
        )

    vg = jax.jit(jax.value_and_grad(_objective, argnums=0))
    hes = jax.jit(jax.hessian(_objective, argnums=0))
    _OPT_CACHE[temperature_free] = (vg, hes)
    return vg, hes


def _pad_bonds(arr: np.ndarray, m_target: int, cols: int) -> tuple[jnp.ndarray, jnp.ndarray]:
    out = np.ones((m_target, cols), dtype=np.float64) * 1.65
    msk = np.zeros(m_target, dtype=bool)
    n = min(len(arr), m_target)
    if n > 0:
        out[:n] = arr[:n]
        msk[:n] = True
    return jnp.asarray(out, dtype=jnp.float64), jnp.asarray(msk, dtype=bool)


def _solve_subset_v4(
    sub: dict[str, Any],
    mu_eff: float,
    kbt_eff_eV: float,
    sigma_loc_A: float,
    temperature_free: bool,
    x0_init: np.ndarray | None = None,
    compute_hessian_uq: bool = True,
) -> dict[str, Any]:
    """Run one fast JIT L-BFGS-B solve on extracted subset (used for full fit & streaming)."""
    n_c3 = sub["n_c3_sites"]
    if n_c3 > 0 and len(sub["all_r3"]) > 0:
        r_cat3 = np.concatenate(sub["all_r3"], axis=0)
        u_cat3 = np.concatenate(sub["all_u3"], axis=0)
        dip3 = estimate_eshelby_multipole_v3(r_cat3, u_cat3, mu_2d=mu_eff)
        p_iso3 = dip3["p_iso_eV"]
        r1_c3 = float(np.median(sub["b3"])) if len(sub["b3"]) else (
            float(np.median(sub["r1_c3_A"])) if len(sub["r1_c3_A"]) else 1.59
        )
        f_k3 = float(2.0 * p_iso3 / (3.0 * max(r1_c3, 1.0)))
    else:
        p_iso3 = 6.0
        r1_c3 = float(np.median(sub["b3"])) if len(sub["b3"]) else 1.59
        f_k3 = 1.8

    sig_fk3 = max(0.35, 1.4 / np.sqrt(max(n_c3, 1)))

    has_c4_dip = 0.0
    r1_c4 = float(np.median(sub["b4"])) if len(sub["b4"]) else 1.72
    f_k4 = 0.0
    sig_fk4 = 0.65
    if sub["n_c4_sites"] >= 3 and len(sub["all_r4"]) >= 3:
        r_cat4 = np.concatenate(sub["all_r4"], axis=0)
        u_cat4 = np.concatenate(sub["all_u4"], axis=0)
        dip4 = estimate_eshelby_multipole_v3(r_cat4, u_cat4, mu_2d=mu_eff)
        p_iso4 = dip4["p_iso_eV"]
        f_k4 = float(2.0 * p_iso4 / (4.0 * max(r1_c4, 1.0)))
        has_c4_dip = 1.0
        sig_fk4 = max(0.45, 1.6 / np.sqrt(max(sub["n_c4_sites"], 1)))

    k4_dyn, _, _, _ = _estimate_dyn_c4_stiffness(sub["dyn"], sigma_loc_A=max(sigma_loc_A, 0.035))
    has_dyn_k4 = 1.0 if k4_dyn is not None else 0.0

    b3_np = sub["b3"]
    b4_np = sub["b4"]
    b2_np = sub["b2"]
    b3_j, b3_m = _pad_bonds(b3_np, max(len(b3_np), 256) if not temperature_free else 4, 3)
    b4_j, b4_m = _pad_bonds(b4_np, max(len(b4_np), 128) if not temperature_free else 4, 4)

    ang3_np = sub["ang3_deg"]
    if len(ang3_np) >= 3:
        med_2d_ang = float(np.median(ang3_np))
        ang3_target = float(np.clip(med_2d_ang - 5.5, 108.0, 116.5))
        has_ang = 1.0
    else:
        ang3_target = 112.0
        has_ang = 0.0

    data_j = {
        "r1_c3": jnp.array(r1_c3, dtype=jnp.float64),
        "f_k3": jnp.array(f_k3, dtype=jnp.float64),
        "sig_fk3": jnp.array(sig_fk3, dtype=jnp.float64),
        "r1_c4": jnp.array(r1_c4, dtype=jnp.float64),
        "f_k4": jnp.array(f_k4, dtype=jnp.float64),
        "sig_fk4": jnp.array(sig_fk4, dtype=jnp.float64),
        "has_c4_dip": jnp.array(has_c4_dip, dtype=jnp.float64),
        "k4_dyn": jnp.array(k4_dyn if k4_dyn is not None else 16.0, dtype=jnp.float64),
        "has_dyn_k4": jnp.array(has_dyn_k4, dtype=jnp.float64),
        "r4_med": jnp.array(float(np.median(b4_np)) if len(b4_np) else 1.76, dtype=jnp.float64),
        "has_b4": jnp.array(1.0 if len(b4_np) >= 2 else 0.0, dtype=jnp.float64),
        "r2_med": jnp.array(float(np.median(b2_np)) if len(b2_np) else 1.72, dtype=jnp.float64),
        "has_b2": jnp.array(1.0 if len(b2_np) >= 4 else 0.0, dtype=jnp.float64),
        "ang3_target": jnp.array(ang3_target, dtype=jnp.float64),
        "has_ang": jnp.array(has_ang, dtype=jnp.float64),
        "kbt_eff": jnp.array(max(kbt_eff_eV, 0.05), dtype=jnp.float64),
        "sigma_loc": jnp.array(sigma_loc_A, dtype=jnp.float64),
        "b3": b3_j,
        "b3_mask": b3_m,
        "b4": b4_j,
        "b4_mask": b4_m,
    }

    vg_fn, hes_fn = _build_jax_objectives(temperature_free)

    if temperature_free:
        x0 = (
            x0_init[:7].copy()
            if x0_init is not None
            else np.array([1.75, np.log(3.45), 1.60, 0.0, np.log(1.30), -0.38, 0.62], dtype=np.float64)
        )
        bounds = [
            (1.64, 1.90),
            (np.log(2.4), np.log(4.8)),
            (1.15, 2.25),
            (-0.26, 0.26),
            (np.log(0.40), np.log(2.5)),
            (-0.43, -0.28),
            (0.42, 0.80),
        ]
    else:
        x0 = (
            x0_init.copy()
            if x0_init is not None
            else np.array(
                [1.75, np.log(3.45), 1.60, 0.0, np.log(0.95), -0.37, 0.62, np.log(0.12), np.log(0.07)],
                dtype=np.float64,
            )
        )
        bounds = [
            (1.64, 1.90),
            (np.log(2.4), np.log(4.8)),
            (1.15, 2.25),
            (-0.26, 0.26),
            (np.log(0.40), np.log(2.5)),
            (-0.43, -0.28),
            (0.42, 0.80),
            (np.log(0.05), np.log(0.28)),
            (np.log(0.02), np.log(0.15)),
        ]

    opt = minimize(
        lambda x: tuple(np.asarray(v) for v in vg_fn(jnp.asarray(x, dtype=jnp.float64), data_j)),
        x0=x0,
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": 80, "ftol": 1e-8},
    )
    th = opt.x
    r0_val = float(th[0])
    de_val = float(np.exp(th[1]))
    al_val = float(th[2])
    gamma_val = float(th[3])
    lam_val = float(np.exp(th[4]))
    cos0_val = float(th[5])
    z0_val = float(th[6])
    k_val = float(2.0 * de_val * (al_val ** 2))

    r0_err, k_err, de_err = None, None, None
    if compute_hessian_uq:
        h_mat = np.asarray(hes_fn(jnp.asarray(th, dtype=jnp.float64), data_j))
        cov = np.linalg.pinv(h_mat + 1e-4 * np.eye(len(th)))
        std = np.sqrt(np.maximum(np.diag(cov), 0.0))
        r0_err = float(std[0])
        de_err = float(de_val * std[1])
        gk = np.zeros(len(th), dtype=np.float64)
        gk[1] = k_val
        gk[2] = 4.0 * de_val * al_val
        k_err = float(np.sqrt(max(float(gk @ cov @ gk), 0.0)))

    r_eq4, de4, k4 = effective_bond_props(r0_val, de_val, al_val, gamma_val, 4.0)
    r_eq2, _, _ = effective_bond_props(r0_val, de_val, al_val, gamma_val, 2.0)
    sisi_r0 = float(np.clip(np.median(sub["b_sisi"]), 2.05, 2.65)) if len(sub["b_sisi"]) >= 3 else 2.30

    return {
        "theta": th,
        "r0_sic_A": r0_val,
        "de_sic_eV": de_val,
        "alpha_Ainv": al_val,
        "k_sic_eV_A2": k_val,
        "gamma_bo": gamma_val,
        "si_lambda": lam_val,
        "si_cos0": cos0_val,
        "buckling_z_A": z0_val,
        "r0_err_A": r0_err,
        "k_err_eV_A2": k_err,
        "de_err_eV": de_err,
        "r0_sic4_A": r_eq4,
        "k_sic4_eV_A2": k4,
        "de_sic4_eV": de4,
        "r0_sic2_A": r_eq2,
        "sisi_r0_A": sisi_r0,
        "p_iso3_eV": p_iso3,
        "f_kanzaki3_eV_A": f_k3,
        "r1_c3_obs_A": r1_c3,
        "k4_dyn_eV_A2": k4_dyn,
    }


def _package_track_result(
    res: dict[str, Any],
    dataset_name: str,
    variant: str,
    name: str,
    temperature_free: bool,
    kbt_eff_eV: float | None,
    mm: dict[str, Any],
) -> TrackResult:
    r = DEFAULT_R_GRID
    cc_ref = DigitalTwinParams()
    r0, de, al, g_bo = res["r0_sic_A"], res["de_sic_eV"], res["alpha_Ainv"], res["gamma_bo"]
    u_sic3 = morse_bo_u(r, r0, de, al, gamma_bo=g_bo, z_coord=3.0)
    f_sic3 = morse_bo_f(r, r0, de, al, gamma_bo=g_bo, z_coord=3.0)
    u_sic4 = morse_bo_u(r, r0, de, al, gamma_bo=g_bo, z_coord=4.0)
    f_sic4 = morse_bo_f(r, r0, de, al, gamma_bo=g_bo, z_coord=4.0)

    manybody = {
        "sic_gamma_bo": g_bo,
        "si_lambda": res["si_lambda"],
        "si_cos0": res["si_cos0"],
        "si_c4_angular_scale": 0.15,
        "sisi_r0": res["sisi_r0_A"],
        "r0_sic4_A": res["r0_sic4_A"],
        "r0_sic2_A": res["r0_sic2_A"],
    }
    return TrackResult(
        track_id="track_D",
        name=name,
        dataset=dataset_name,
        is_3d_deprojected=True,
        temperature_free=temperature_free,
        variant=variant,
        r_grid_A=r,
        u_sic_eV=u_sic3,
        f_sic_eV_A=f_sic3,
        u_cc_eV=morse_bo_u(r, cc_ref.cc_r0, cc_ref.cc_de, cc_ref.cc_alpha),
        f_cc_eV_A=morse_bo_f(r, cc_ref.cc_r0, cc_ref.cc_de, cc_ref.cc_alpha),
        r0_sic_A=r0,
        k_sic_eV_A2=res["k_sic_eV_A2"],
        de_sic_eV=de,
        fmax_sic_eV_A=float(0.5 * de * al),
        r0_cc_A=cc_ref.cc_r0,
        k_cc_eV_A2=float(2.0 * cc_ref.cc_de * cc_ref.cc_alpha ** 2),
        de_cc_eV=cc_ref.cc_de,
        kbt_eff_eV=None if temperature_free else kbt_eff_eV,
        buckling_z_A=res["buckling_z_A"],
        r0_sic_err_A=res["r0_err_A"],
        k_sic_err_eV_A2=res["k_err_eV_A2"],
        de_sic_err_eV=res["de_err_eV"],
        extras={
            "n_isolated_sic3_sites": mm["n_c3_sites"],
            "n_sic4_sites": len(mm["b4"]),
            "n_sic2_sites": len(mm["b2"]),
            "n_sisi_dimers": len(mm["b_sisi"]),
            "p_iso_eV": res["p_iso3_eV"],
            "f_kanzaki_per_bond_eV_A": res["f_kanzaki3_eV_A"],
            "f_kanzaki_per_bond_nN": res["f_kanzaki3_eV_A"] * EV_PER_A_TO_NN,
            "r1_sic3_observed_A": res["r1_c3_obs_A"],
            "k4_dyn_eV_A2": res["k4_dyn_eV_A2"],
            "u_sic4_eV": u_sic4.tolist(),
            "f_sic4_eV_A": f_sic4.tolist(),
            "manybody_params": manybody,
            "refinement_notes": (
                "Fast multi-motif 3D Abell-Morse bond-order + fitted angular SW + exact 3D Kanzaki/dynamometer balance."
            ),
        },
    )


def run_track_d_v4(
    train_frames: dict[int, dict[str, np.ndarray]],
    dataset_name: str,
    kbt_eff_eV: float = 0.1052,
    sigma_loc_A: float = 0.038,
    mm_pre: dict[str, Any] | None = None,
) -> TrackResult:
    """Run Track D v4: Hybrid multi-motif 3D many-body Eshelby + latent-z MAP engine."""
    cal = calibrate_graphene_dipole_factor()
    k_lat = cal["k_lat_twin_eV_A2"] if dataset_name == "digital_twin" else cal["k_lat_dft_eV_A2"]
    mu_eff = k_lat / (2.0 * np.pi)

    mm = mm_pre if mm_pre is not None else extract_multimotif_eshelby_data(train_frames, use_dynamometer=True)
    res = _solve_subset_v4(
        mm,
        mu_eff=mu_eff,
        kbt_eff_eV=kbt_eff_eV,
        sigma_loc_A=sigma_loc_A,
        temperature_free=False,
        compute_hessian_uq=True,
    )
    return _package_track_result(
        res,
        dataset_name=dataset_name,
        variant="v4",
        name="Many-Body Eshelby Bond-Order (v4)",
        temperature_free=False,
        kbt_eff_eV=kbt_eff_eV,
        mm=mm,
    )


def run_track_d_v4_tfree(
    train_frames: dict[int, dict[str, np.ndarray]],
    dataset_name: str,
    n_bootstrap: int = 16,
    seed: int = 42,
    mm_pre: dict[str, Any] | None = None,
) -> TrackResult:
    """Run strictly temperature-free Track D v4 ablation (zero kBT anywhere; site-bootstrap UQ)."""
    cal = calibrate_graphene_dipole_factor()
    k_lat = cal["k_lat_twin_eV_A2"] if dataset_name == "digital_twin" else cal["k_lat_dft_eV_A2"]
    mu_eff = k_lat / (2.0 * np.pi)

    mm = mm_pre if mm_pre is not None else extract_multimotif_eshelby_data(train_frames, use_dynamometer=True)
    res = _solve_subset_v4(
        mm,
        mu_eff=mu_eff,
        kbt_eff_eV=0.0,
        sigma_loc_A=0.0,
        temperature_free=True,
        compute_hessian_uq=False,
    )

    rng = np.random.default_rng(seed)
    boot_r0, boot_k, boot_de = [], [], []
    n_c3 = mm["n_c3_sites"]
    if n_c3 >= 6:
        for _ in range(n_bootstrap):
            c3_pick = rng.choice(n_c3, size=n_c3, replace=True)
            b3_pick = rng.choice(len(mm["b3"]), size=len(mm["b3"]), replace=True) if len(mm["b3"]) else []
            b4_pick = rng.choice(len(mm["b4"]), size=len(mm["b4"]), replace=True) if len(mm["b4"]) else []
            sub_b = {
                **mm,
                "all_r3": [mm["all_r3"][i] for i in c3_pick],
                "all_u3": [mm["all_u3"][i] for i in c3_pick],
                "b3": mm["b3"][b3_pick] if len(mm["b3"]) else mm["b3"],
                "r1_c3_A": mm["b3"][b3_pick].ravel() if len(mm["b3"]) else mm["r1_c3_A"],
                "ang3_deg": mm["ang3_deg"][b3_pick] if len(mm["ang3_deg"]) else mm["ang3_deg"],
                "b4": mm["b4"][b4_pick] if len(mm["b4"]) else mm["b4"],
            }
            rb = _solve_subset_v4(
                sub_b,
                mu_eff=mu_eff,
                kbt_eff_eV=0.0,
                sigma_loc_A=0.0,
                temperature_free=True,
                x0_init=res["theta"],
                compute_hessian_uq=False,
            )
            boot_r0.append(rb["r0_sic_A"])
            boot_k.append(rb["k_sic_eV_A2"])
            boot_de.append(rb["de_sic_eV"])

    res["r0_err_A"] = float(np.std(boot_r0)) if boot_r0 else 0.03
    res["k_err_eV_A2"] = float(np.std(boot_k)) if boot_k else 2.5
    res["de_err_eV"] = float(np.std(boot_de)) if boot_de else 0.35

    return _package_track_result(
        res,
        dataset_name=dataset_name,
        variant="v4_tfree",
        name="Many-Body Eshelby Bond-Order (v4 Temp-Free)",
        temperature_free=True,
        kbt_eff_eV=None,
        mm=mm,
    )


def run_track_d_v4_streaming(
    train_frames: dict[int, dict[str, np.ndarray]],
    dataset_name: str,
    kbt_eff_eV: float = 0.1052,
    sigma_loc_A: float = 0.038,
) -> dict[str, Any]:
    """Run progressive frame-by-frame online Track D v4 & Temp-Free learning (frames 0..T)."""
    cal = calibrate_graphene_dipole_factor()
    k_lat = cal["k_lat_twin_eV_A2"] if dataset_name == "digital_twin" else cal["k_lat_dft_eV_A2"]
    mu_eff = k_lat / (2.0 * np.pi)

    mm = extract_multimotif_eshelby_data(train_frames, use_dynamometer=True)
    _ = _solve_subset_v4(
        _slice_extracted_by_frame(mm, min(train_frames.keys())),
        mu_eff=mu_eff,
        kbt_eff_eV=kbt_eff_eV,
        sigma_loc_A=sigma_loc_A,
        temperature_free=False,
        compute_hessian_uq=True,
    )
    _ = _solve_subset_v4(
        _slice_extracted_by_frame(mm, min(train_frames.keys())),
        mu_eff=mu_eff,
        kbt_eff_eV=0.0,
        sigma_loc_A=0.0,
        temperature_free=True,
        compute_hessian_uq=True,
    )

    r_plot = np.linspace(1.25, 2.75, 101)
    frame_keys = sorted(train_frames.keys())
    history_v4: list[dict[str, Any]] = []
    history_tfree: list[dict[str, Any]] = []

    x_prev_v4 = None
    x_prev_tf = None

    for fidx in frame_keys:
        sub = _slice_extracted_by_frame(mm, fidx)

        t0 = time.perf_counter()
        rv4 = _solve_subset_v4(
            sub,
            mu_eff=mu_eff,
            kbt_eff_eV=kbt_eff_eV,
            sigma_loc_A=sigma_loc_A,
            temperature_free=False,
            x0_init=x_prev_v4,
            compute_hessian_uq=True,
        )
        dt_v4_ms = 1000.0 * (time.perf_counter() - t0)
        x_prev_v4 = rv4["theta"]

        t1 = time.perf_counter()
        rtf = _solve_subset_v4(
            sub,
            mu_eff=mu_eff,
            kbt_eff_eV=0.0,
            sigma_loc_A=0.0,
            temperature_free=True,
            x0_init=x_prev_tf,
            compute_hessian_uq=True,
        )
        dt_tf_ms = 1000.0 * (time.perf_counter() - t1)
        x_prev_tf = rtf["theta"]

        def _snap(
            res: dict[str, Any],
            dt_ms: float,
            cur_fidx: int = fidx,
            cur_sub: dict[str, Any] = sub,
        ) -> dict[str, Any]:
            r0, de, al, gb = res["r0_sic_A"], res["de_sic_eV"], res["alpha_Ainv"], res["gamma_bo"]
            return {
                "frame_idx": int(cur_fidx),
                "n_c3_sites": int(cur_sub["n_c3_sites"]),
                "n_c4_sites": len(cur_sub["b4"]),
                "n_c2_sites": len(cur_sub["b2"]),
                "update_ms": float(dt_ms),
                "r0_sic_A": float(r0),
                "r0_err_A": float(res["r0_err_A"] or 0.04),
                "r0_sic4_A": float(res["r0_sic4_A"]),
                "k_sic_eV_A2": float(res["k_sic_eV_A2"]),
                "k_err_eV_A2": float(res["k_err_eV_A2"] or 3.0),
                "de_sic_eV": float(de),
                "de_err_eV": float(res["de_err_eV"] or 0.35),
                "buckling_z_A": float(res["buckling_z_A"]),
                "gamma_bo": float(gb),
                "si_lambda": float(res["si_lambda"]),
                "si_cos0": float(res["si_cos0"]),
                "u_z3_eV": morse_bo_u(r_plot, r0, de, al, gamma_bo=gb, z_coord=3.0).tolist(),
                "u_z4_eV": morse_bo_u(r_plot, r0, de, al, gamma_bo=gb, z_coord=4.0).tolist(),
                "f_z3_eV_A": morse_bo_f(r_plot, r0, de, al, gamma_bo=gb, z_coord=3.0).tolist(),
            }

        history_v4.append(_snap(rv4, dt_v4_ms))
        history_tfree.append(_snap(rtf, dt_tf_ms))

    return {
        "dataset": dataset_name,
        "r_grid_A": r_plot.tolist(),
        "frame_indices": frame_keys,
        "history_v4": history_v4,
        "history_tfree": history_tfree,
        "per_frame_sites": mm["per_frame_sites"],
    }
