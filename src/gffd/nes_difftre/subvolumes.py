"""C3: Spatial correlation spheres, intra-well beam filter, 3D lifting & Many-Body Digital Twin."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import linear_sum_assignment

from gffd.compute import GRAPHENE_CC_A, KB_EV_PER_K, init_jax
from gffd.motifs import classify_frame_motifs
from gffd.nes_difftre.prior_replay import EA_GRAPHENE_CC_A
from gffd.nes_difftre.residual_potential import (
    ErhartAlbeResidualParams,
    build_padded_neighbor_list,
    compute_ea_residual_energy_nbr,
    compute_erhart_albe_energy_nbr,
)
from gffd.tersoff_ea import _EA_DCUT_NP, _EA_RCUT_NP, _cutoff_fc

DEFAULT_N_SUB: int = 56
DEFAULT_K_NBR: int = 16


# ==============================================================================
# 1. 100 kV Beam Regime Filter (Intra-Well Vibrational vs Knock-On Hops)
# ==============================================================================
def filter_intra_well_observations(
    frames: dict[int, dict[str, np.ndarray]],
    target_motifs: tuple[int, ...] = (10, 11),
    jump_threshold_A: float = 0.60,
    max_match_dist_A: float = 2.50,
) -> dict[str, Any]:
    """Identify intra-well Si observations (< 0.60 A step and preserved motif ID)."""
    fids = sorted(frames.keys())
    if not fids:
        return {"selected": {}, "stats": {}}

    # Track Si indices frame-by-frame to separate quasi-static vibrations from hops
    intra_flags: dict[int, np.ndarray] = {}
    for fidx in fids:
        sp = frames[fidx]["species"]
        intra_flags[fidx] = np.zeros(len(sp), dtype=bool)

    n_matched_steps = 0
    n_intra_steps = 0
    n_jump_steps = 0
    step_disps: list[float] = []

    from itertools import pairwise
    for a_idx, b_idx in pairwise(fids):
        fa, fb = frames[a_idx], frames[b_idx]
        si_a = np.where((fa["species"] == 1) & fa.get("si_quality_ok", np.ones(len(fa["species"]), dtype=bool)))[0]
        si_b = np.where((fb["species"] == 1) & fb.get("si_quality_ok", np.ones(len(fb["species"]), dtype=bool)))[0]
        if len(si_a) == 0 or len(si_b) == 0:
            continue

        pa, pb = fa["pos_A"][si_a], fb["pos_A"][si_b]
        cost = np.linalg.norm(pa[:, None, :] - pb[None, :, :], axis=-1)
        cost_m = np.where(cost <= max_match_dist_A, cost, 1e6)
        ri, ci = linear_sum_assignment(cost_m)

        for r, c in zip(ri, ci, strict=True):
            d = float(cost[r, c])
            if d > max_match_dist_A:
                continue
            ia, ib = int(si_a[r]), int(si_b[c])
            ma, mb = int(fa["motif_id"][ia]), int(fb["motif_id"][ib])
            n_matched_steps += 1
            step_disps.append(d)
            if d < jump_threshold_A:
                n_intra_steps += 1
                if ma == mb and ma in target_motifs:
                    intra_flags[a_idx][ia] = True
                    intra_flags[b_idx][ib] = True
            else:
                n_jump_steps += 1

    # Fallback: if a dataset has only 1 frame, accept target_motifs directly
    if len(fids) == 1:
        f0 = fids[0]
        sp0 = frames[f0]["species"]
        m0 = frames[f0]["motif_id"]
        ok0 = frames[f0].get("si_quality_ok", np.ones(len(sp0), dtype=bool))
        intra_flags[f0] = (sp0 == 1) & ok0 & np.isin(m0, target_motifs)

    selected: dict[int, list[int]] = {}
    n_c3, n_c4 = 0, 0
    for fidx in fids:
        idxs = np.where(intra_flags[fidx])[0].tolist()
        selected[fidx] = idxs
        for idx in idxs:
            mid = int(frames[fidx]["motif_id"][idx])
            if mid == 10:
                n_c3 += 1
            elif mid == 11:
                n_c4 += 1

    return {
        "selected": selected,
        "stats": {
            "n_frames": len(fids),
            "n_matched_steps": n_matched_steps,
            "n_intra_well_steps": n_intra_steps,
            "n_jump_steps": n_jump_steps,
            "intra_well_fraction": float(n_intra_steps / max(n_matched_steps, 1)),
            "n_selected_sic3": n_c3,
            "n_selected_sic4": n_c4,
            "n_selected_total_si": n_c3 + n_c4,
            "median_step_A": float(np.median(step_disps)) if step_disps else 0.0,
        },
    }


# ==============================================================================
# 2. Fixed-Shape Spatial Correlation Spheres & Latent-3D Lifting + Sanitization
# ==============================================================================
def extract_spatial_subvolumes(
    frames: dict[int, dict[str, np.ndarray]],
    selected_si: dict[int, list[int]] | None = None,
    include_c_bulk: int = 18,
    include_motifs: tuple[int, ...] = (10, 11),
    r_corr_A: float = 6.20,
    r_interior_A: float = 4.25,
    n_sub: int = DEFAULT_N_SUB,
    k_max: int = DEFAULT_K_NBR,
    seed: int = 42,
) -> dict[str, Any]:
    """Extract fixed-shape (M, N_sub) correlation spheres centered on intra-well Si & bulk C."""
    fids = sorted(frames.keys())
    if selected_si is None:
        flt = filter_intra_well_observations(frames, target_motifs=include_motifs)
        selected_si = flt["selected"]
        filter_stats = flt["stats"]
    else:
        filter_stats = {}

    rng = np.random.default_rng(seed)
    sub_list: list[dict[str, Any]] = []

    def _build_one(fidx: int, center_idx: int, motif_id: int) -> dict[str, Any] | None:
        rec = frames[fidx]
        pos_2d = rec["pos_A"]
        sp = rec["species"]
        c_xy = pos_2d[center_idx]
        d = np.linalg.norm(pos_2d - c_xy[None, :], axis=1)
        nbrs_all = np.where(d <= r_corr_A)[0]
        # Sort by distance so index 0 is ALWAYS the center atom
        order = np.argsort(d[nbrs_all])
        nbrs_sorted = nbrs_all[order][:n_sub]
        n_act = len(nbrs_sorted)
        if n_act < 18:
            return None

        rel_xy = pos_2d[nbrs_sorted] - c_xy[None, :]
        loc_sp = sp[nbrs_sorted].astype(np.int32)
        loc_d = np.linalg.norm(rel_xy, axis=1)

        # Verify intact 1st shell for Si-C3 (3 C) and Si-C4 (4 C)
        c_1st = np.where((loc_sp == 0) & (loc_d > 0.5) & (loc_d < 2.15))[0]
        if motif_id == 10 and len(c_1st) != 3:
            return None
        if motif_id == 11 and len(c_1st) != 4:
            return None
        # Reject spheres containing spurious close atom pairs (< 0.95 A DCNN double-detection ghosts)
        # or extra Si inside core (unless motif is Si-Si dimer (14))
        d_sub = np.linalg.norm(rel_xy[:, None, :] - rel_xy[None, :, :], axis=-1)
        np.fill_diagonal(d_sub, np.inf)
        if float(np.min(d_sub)) < 0.95:
            return None
        if motif_id in (10, 11, 0):
            other_si = np.where((np.arange(n_act) > 0) & (loc_sp == 1) & (loc_d < 3.4))[0]
            if len(other_si) > 0:
                return None

        # Determine boundary rim vs interior atoms
        # Atoms near edge of sphere (r > r_interior_A) or undercoordinated C (< 3 C/Si nbrs) are boundary
        pos_pad = np.zeros((n_sub, 3), dtype=np.float64)
        pos_pad[:n_act, :2] = rel_xy
        sp_pad = np.zeros(n_sub, dtype=np.int32)
        sp_pad[:n_act] = loc_sp
        am_pad = np.zeros(n_sub, dtype=bool)
        am_pad[:n_act] = True

        # Local bond count on active atoms
        cn_sub = np.sum(d_sub < 1.95, axis=1)
        is_rim = np.zeros(n_sub, dtype=bool)
        is_rim[:n_act] = (loc_d > r_interior_A) | ((loc_sp == 0) & (cn_sub < 3))
        is_rim[0] = False  # Center never pinned

        first_shell_mask = np.zeros(n_sub, dtype=bool)
        first_shell_mask[c_1st] = True
        core_mask = np.zeros(n_sub, dtype=bool)
        core_mask[:n_act] = ~is_rim[:n_act]

        ni, nm = build_padded_neighbor_list(pos_pad, atom_mask=am_pad, r_skin=3.10, k_max=k_max)

        return {
            "frame_id": int(fidx),
            "center_global_idx": int(center_idx),
            "motif_id": int(motif_id),
            "n_active": int(n_act),
            "pos_3d": pos_pad,
            "species": sp_pad,
            "atom_mask": am_pad,
            "is_boundary": is_rim,
            "core_mask": core_mask,
            "first_shell_mask": first_shell_mask,
            "nbr_idx": ni,
            "nbr_mask": nm,
        }

    for fidx in fids:
        rec = frames[fidx]
        for si_idx in selected_si.get(fidx, []):
            mid = int(rec["motif_id"][si_idx])
            if mid not in include_motifs:
                continue
            sv = _build_one(fidx, int(si_idx), mid)
            if sv is not None:
                sub_list.append(sv)

    # Sample representative C_bulk spheres evenly across frames
    if include_c_bulk > 0:
        c_cands: list[tuple[int, int]] = []
        for fidx in fids:
            rec = frames[fidx]
            pos_2d, sp, mids = rec["pos_A"], rec["species"], rec["motif_id"]
            si_pos = pos_2d[sp == 1]
            c_bulk = np.where((sp == 0) & (mids == 0))[0]
            if len(c_bulk) == 0:
                continue
            if len(si_pos):
                d_si = np.min(np.linalg.norm(pos_2d[c_bulk, None, :] - si_pos[None, :, :], axis=-1), axis=1)
                c_bulk = c_bulk[d_si > 5.0]
            # Stay away from outer image edges
            if len(c_bulk):
                x0, x1 = np.percentile(pos_2d[:, 0], [15, 85])
                y0, y1 = np.percentile(pos_2d[:, 1], [15, 85])
                in_box = (
                    (pos_2d[c_bulk, 0] > x0)
                    & (pos_2d[c_bulk, 0] < x1)
                    & (pos_2d[c_bulk, 1] > y0)
                    & (pos_2d[c_bulk, 1] < y1)
                )
                c_bulk = c_bulk[in_box]
            for ci in c_bulk:
                c_cands.append((fidx, int(ci)))

        if c_cands:
            pick = rng.choice(len(c_cands), size=min(include_c_bulk * 2, len(c_cands)), replace=False)
            added = 0
            for pidx in pick:
                f_i, c_i = c_cands[int(pidx)]
                sv = _build_one(f_i, c_i, 0)
                if sv is not None:
                    sub_list.append(sv)
                    added += 1
                    if added >= include_c_bulk:
                        break

    if not sub_list:
        raise RuntimeError("No valid spatial subvolumes extracted.")

    return {
        "pos_2d_raw": np.stack([s["pos_3d"][:, :2] for s in sub_list], axis=0),
        "pos_3d": np.stack([s["pos_3d"] for s in sub_list], axis=0),
        "species": np.stack([s["species"] for s in sub_list], axis=0),
        "atom_mask": np.stack([s["atom_mask"] for s in sub_list], axis=0),
        "is_boundary": np.stack([s["is_boundary"] for s in sub_list], axis=0),
        "core_mask": np.stack([s["core_mask"] for s in sub_list], axis=0),
        "first_shell_mask": np.stack([s["first_shell_mask"] for s in sub_list], axis=0),
        "nbr_idx": np.stack([s["nbr_idx"] for s in sub_list], axis=0),
        "nbr_mask": np.stack([s["nbr_mask"] for s in sub_list], axis=0),
        "motif_id": np.array([s["motif_id"] for s in sub_list], dtype=np.int32),
        "frame_id": np.array([s["frame_id"] for s in sub_list], dtype=np.int32),
        "n_active": np.array([s["n_active"] for s in sub_list], dtype=np.int32),
        "filter_stats": filter_stats,
    }


def _compute_batch_ea_stats(
    pos_3d: np.ndarray,
    sp: np.ndarray,
    ni: np.ndarray,
    nm: np.ndarray,
    am: np.ndarray,
    core_mask: np.ndarray,
) -> dict[str, float]:
    """Compute r_min, F_max (core), and mean local virial pressure under frozen U_EA."""
    init_jax()

    def _one(p, s, idx, msk, act, core):
        g_fn = jax.grad(lambda x: compute_erhart_albe_energy_nbr(x, s, idx, msk, atom_mask=act))
        f = -g_fn(p)
        f_core_norm = jnp.where(core, jnp.linalg.norm(f, axis=-1), 0.0)
        f_max = jnp.max(f_core_norm)
        vir = jnp.sum(jnp.where(core[:, None], p[:, :2] * f[:, :2], 0.0)) / jnp.maximum(jnp.sum(core), 1.0)
        diff = p[:, None, :] - p[idx]
        r2 = jnp.sum(diff ** 2, axis=-1)
        pair_ok = msk & act[:, None] & act[idx]
        r_min = jnp.min(jnp.sqrt(jnp.where(pair_ok, jnp.maximum(r2, 1e-12), 100.0)))
        return r_min, f_max, vir

    vm = jax.jit(jax.vmap(_one, in_axes=(0, 0, 0, 0, 0, 0)))
    r_m, f_m, v_m = vm(
        jnp.asarray(pos_3d),
        jnp.asarray(sp),
        jnp.asarray(ni),
        jnp.asarray(nm),
        jnp.asarray(am),
        jnp.asarray(core_mask),
    )
    return {
        "r_min_A": float(np.min(r_m)),
        "f_max_core_eV_A": float(np.max(f_m)),
        "f_med_core_eV_A": float(np.median(f_m)),
        "virial_mean_eV": float(np.mean(np.abs(v_m))),
    }


def lift_and_sanitize_subvolumes(
    subvols: dict[str, Any],
    z_seed_sic3_A: float = 0.60,
    scale_to_ea_lattice: bool = False,
    max_xy_shift_A: float = 0.040,
    n_steps: int = 160,
) -> dict[str, Any]:
    """Lift 2D subvolumes to 3D (seeding z_SiC3) and apply C3 tethered sanitization under U_EA."""
    init_jax()
    pos_3d = subvols["pos_3d"].copy()
    sp = subvols["species"]
    am = subvols["atom_mask"]
    rim = subvols["is_boundary"]
    core = subvols["core_mask"]
    fs = subvols["first_shell_mask"]
    ni = subvols["nbr_idx"]
    nm = subvols["nbr_mask"]
    mids = subvols["motif_id"]

    # 1. Latent-3D lifting: seed z_Si on Si-C3, keep Si-C4 & C_bulk planar
    is_c3 = mids == 10
    pos_3d[:, :, 2] = 0.0
    pos_3d[is_c3, 0, 2] = z_seed_sic3_A
    for i in np.where(is_c3)[0]:
        pos_3d[i, fs[i], 2] = -0.04

    before_stats = _compute_batch_ea_stats(pos_3d, sp, ni, nm, am, core)

    # 2. C3 Tethered 3D pre-sanitization under frozen U_EA
    lat_scale = (EA_GRAPHENE_CC_A / GRAPHENE_CC_A) if scale_to_ea_lattice else 1.0
    pos_in = pos_3d.copy()
    pos_in[:, :, :2] *= lat_scale
    ref_in = pos_in.copy()
    is_si_center = np.isin(mids, [10, 11])

    def _san_one(p_init, p_ref, s, idx, msk, act, bnd, fsh, is_si_c):
        def _obj(x: jax.Array) -> jax.Array:
            e_ea = compute_erhart_albe_energy_nbr(x, s, idx, msk, atom_mask=act)
            # Strong rim pin (x,y,z) + gentle interior (x,y) tether (~0.5*sigma_loc)
            w_xy = jnp.where(bnd, 25.0, 8.0) * act.astype(jnp.float64)
            w_z = jnp.where(bnd, 25.0, 0.0) * act.astype(jnp.float64)
            e_teth = 0.5 * jnp.sum(
                w_xy[:, None] * (x[:, :2] - p_ref[:, :2]) ** 2 + w_z[:, None] * (x[:, 2:3] - p_ref[:, 2:3]) ** 2
            )
            # Soft topological guard preventing 2D Si-C bonds from crossing the 2.15 A motif cutoff
            d_2d_0 = jnp.sqrt(jnp.sum((x[:, :2] - x[0:1, :2]) ** 2, axis=-1) + 1e-16) / lat_scale
            non_fs = act & (~fsh) & (jnp.arange(x.shape[0]) > 0) & (s == 0)
            pen_fs = jnp.sum(jnp.where(fsh, jax.nn.relu(d_2d_0 - 2.06) ** 2, 0.0))
            pen_nfs = jnp.sum(jnp.where(non_fs, jax.nn.relu(2.22 - d_2d_0) ** 2, 0.0))
            e_topo = jnp.where(is_si_c, 250.0 * (pen_fs + pen_nfs), 0.0)
            return e_ea + e_teth + e_topo

        g_fn = jax.grad(_obj)

        def step(x: jax.Array, _: None):
            g = g_fn(x) * act[:, None]
            x_next = x + jnp.clip(-0.005 * g, -0.020, 0.020)
            # Enforce strict radial Euclidean cap <= max_xy_shift_A
            cap = max_xy_shift_A * lat_scale
            dxy = x_next[:, :2] - p_ref[:, :2]
            dxy_norm = jnp.sqrt(jnp.sum(dxy ** 2, axis=-1, keepdims=True) + 1e-16)
            scale_clip = jnp.minimum(1.0, cap / dxy_norm)
            x_next = jnp.concatenate([p_ref[:, :2] + dxy * scale_clip, x_next[:, 2:3]], axis=-1)
            return x_next, None

        x_fin, _ = jax.lax.scan(step, p_init, None, length=n_steps)
        return x_fin

    vmap_san = jax.jit(jax.vmap(_san_one, in_axes=(0, 0, 0, 0, 0, 0, 0, 0, 0)))
    pos_san_scaled = np.asarray(
        vmap_san(
            jnp.asarray(pos_in),
            jnp.asarray(ref_in),
            jnp.asarray(sp),
            jnp.asarray(ni),
            jnp.asarray(nm),
            jnp.asarray(am),
            jnp.asarray(rim),
            jnp.asarray(fs),
            jnp.asarray(is_si_center),
        ),
        dtype=np.float64,
    )
    pos_san = pos_san_scaled.copy()
    pos_san[:, :, :2] /= lat_scale
    pos_san[~am] = 0.0

    # Zero-out z on Si-C4 / C_bulk if tiny numerical noise (< 1e-4) and verify 0% motif drift
    after_stats = _compute_batch_ea_stats(pos_san, sp, ni, nm, am, core)
    xy_shifts = np.linalg.norm(pos_san[:, :, :2] - pos_3d[:, :, :2], axis=-1)[am]

    motif_drift_count = 0
    for i in range(len(pos_san)):
        act_i = am[i]
        mot = classify_frame_motifs(pos_san[i, act_i, :2], sp[i, act_i])
        if int(mot["motif_ids"][0]) != int(mids[i]):
            motif_drift_count += 1

    z_c3_vals, z_c4_vals, z_cbulk_vals = [], [], []
    for i in range(len(pos_san)):
        if mids[i] == 10:
            z_c3_vals.append(abs(float(pos_san[i, 0, 2] - np.mean(pos_san[i, fs[i], 2]))))
        elif mids[i] == 11:
            z_c4_vals.append(abs(float(pos_san[i, 0, 2] - np.mean(pos_san[i, fs[i], 2]))))
        elif mids[i] == 0:
            z_cbulk_vals.append(float(np.sqrt(np.mean(pos_san[i, core[i], 2] ** 2))))

    san_report = {
        "n_subvolumes": len(pos_san),
        "n_sic3": int(np.sum(mids == 10)),
        "n_sic4": int(np.sum(mids == 11)),
        "n_cbulk": int(np.sum(mids == 0)),
        "motif_drift_count": int(motif_drift_count),
        "motif_drift_pct": 100.0 * float(motif_drift_count / max(len(pos_san), 1)),
        "max_xy_shift_A": float(np.max(xy_shifts)),
        "mean_xy_shift_A": float(np.mean(xy_shifts)),
        "z_sic3_mean_A": float(np.mean(z_c3_vals)) if z_c3_vals else 0.0,
        "z_sic4_mean_A": float(np.mean(z_c4_vals)) if z_c4_vals else 0.0,
        "z_cbulk_rms_A": float(np.mean(z_cbulk_vals)) if z_cbulk_vals else 0.0,
        "before": before_stats,
        "after": after_stats,
    }

    out = dict(subvols)
    out["pos_3d_unlifted_raw"] = pos_3d
    out["pos_3d"] = pos_san
    out["sanitization_report"] = san_report
    return out


def build_stem_subvolume_bank(
    frames: dict[int, dict[str, np.ndarray]],
    scale_to_ea_lattice: bool = True,
    include_c_bulk: int = 18,
    seed: int = 42,
) -> dict[str, Any]:
    """Full C3 pipeline: intra-well filter -> spatial spheres -> latent-3D lift & sanitization."""
    flt = filter_intra_well_observations(frames, target_motifs=(10, 11))
    sv = extract_spatial_subvolumes(
        frames,
        selected_si=flt["selected"],
        include_c_bulk=include_c_bulk,
        include_motifs=(10, 11),
        seed=seed,
    )
    sv["filter_stats"] = flt["stats"]
    return lift_and_sanitize_subvolumes(
        sv,
        z_seed_sic3_A=0.60,
        scale_to_ea_lattice=scale_to_ea_lattice,
        max_xy_shift_A=0.040,
    )


# ==============================================================================
# 3. Non-Circular Hidden-Truth Many-Body Digital Twin
# ==============================================================================
def compute_hidden_truth_energy_nbr(
    positions: jax.Array,
    species: jax.Array,
    nbr_idx: jax.Array,
    nbr_mask: jax.Array,
    atom_mask: jax.Array | None = None,
) -> jax.Array:
    """Analytic non-circular hidden ground-truth potential (U_EA + physical many-body shifts).

    Encodes true physics NOT spanned by C1's RBF basis:
      1. Si-C softening & slight equilibrium shift at Z=3 (k_eff ~ 16.8 eV/A^2, r0 ~ 1.76 A).
      2. Negative Z-dependent bond-order contraction for Z=4 Si-C4 (~1.72 A vs EA 1.95 A).
      3. Local defect-ring C-C softening around Si-C4 divacancies (~1.51 A pentagon relaxation).
      4. Planarity-screened C-Si-C angular relaxation (z_SiC3 ~ 0.60 A, lower umbrella barrier).
      5. Mild Si-Si equilibrium shift (~2.28 A).
    """
    n, k_max = nbr_idx.shape
    a_mask = jnp.ones((n,), dtype=bool) if atom_mask is None else jnp.asarray(atom_mask, dtype=bool)
    pair_ok = nbr_mask & a_mask[:, None] & a_mask[nbr_idx]

    e_ea = compute_erhart_albe_energy_nbr(positions, species, nbr_idx, nbr_mask, atom_mask=atom_mask)

    diff = positions[:, None, :] - positions[nbr_idx]
    r2 = jnp.sum(diff ** 2, axis=-1)
    r = jnp.sqrt(jnp.where(pair_ok, jnp.maximum(r2, 1e-16), 1.0))

    sp_i = species[:, None]
    sp_j = species[nbr_idx]
    is_cc = pair_ok & (sp_i == 0) & (sp_j == 0)
    is_sic = pair_ok & (sp_i != sp_j)
    is_sisi = pair_ok & (sp_i == 1) & (sp_j == 1)

    fc_cc = jnp.where(pair_ok, _cutoff_fc(r, _EA_RCUT_NP[0], _EA_DCUT_NP[0]), 0.0)
    fc_sic = jnp.where(pair_ok, _cutoff_fc(r, _EA_RCUT_NP[1], _EA_DCUT_NP[1]), 0.0)
    fc_sisi = jnp.where(pair_ok, _cutoff_fc(r, _EA_RCUT_NP[2], _EA_DCUT_NP[2]), 0.0)

    z_c = jnp.sum(jnp.where(pair_ok & (sp_j == 0), fc_sic, 0.0), axis=1)
    z_si_pair = jnp.where(sp_i == 1, z_c[:, None], z_c[nbr_idx])

    # 1. Analytic Morse-like Si-C perturbation + realistic Fermi-Dirac Z=4 contraction
    # Mild softening/shift at Z=3 + realistic physical Z=4 bond-order contraction (~1.84 A vs EA 1.94 A)
    w_sic = jnp.where(is_sic, fc_sic, 0.0)
    du_sic_base = -0.18 * jnp.exp(-((r - 1.76) / 0.24) ** 2) + 0.14 * (1.0 - jnp.exp(-1.55 * (r - 1.76))) ** 2
    z4_gate = jax.nn.sigmoid((z_si_pair - 3.45) / 0.18)
    # Realistic Z=4 inward bond-order contraction (preserving physical k_SiC4)
    du_sic_zbo = z4_gate * (-0.95 * jnp.exp(-2.0 * (r - 1.72) ** 2) + 0.65 * (r - 1.74) ** 2)
    e_sic_pert = 0.5 * jnp.sum(w_sic * (du_sic_base + du_sic_zbo))

    # 2. Local C-C ring softening near Si-C4 (using tanh proximity, distinct from C1)
    n_si = jnp.sum(jnp.where(pair_ok & (sp_j == 1), fc_sic, 0.0), axis=1)
    z_si_mean = jnp.sum(jnp.where(pair_ok & (sp_j == 1), fc_sic * z_c[nbr_idx], 0.0), axis=1) / (n_si + 1e-6)
    near_c4_i = jnp.tanh(2.0 * n_si) * jax.nn.sigmoid((z_si_mean - 3.45) / 0.20)
    w_cc_c4 = jnp.where(is_cc, fc_cc, 0.0) * (1.0 - (1.0 - near_c4_i[:, None]) * (1.0 - near_c4_i[nbr_idx]))
    # Realistic ~10% local C-C softening near Si-C4 (~1.495 A equilibrium)
    du_cc_c4 = -1.60 * (r - 1.475) ** 2 + 0.45 * (r - 1.50) ** 2
    e_cc_pert = 0.5 * jnp.sum(w_cc_c4 * du_cc_c4)

    # 3. C-Si-C angular perturbation (buckling z_SiC3 ~ 0.56 A, softer umbrella barrier)
    u_vec = jnp.where(pair_ok[:, :, None], (-diff) / jnp.maximum(r[:, :, None], 1e-12), 0.0)
    cos_ijk = jnp.einsum("ijd,ikd->ijk", u_vec, u_vec)
    mask_k = pair_ok[:, :, None] & pair_ok[:, None, :] & (~jnp.eye(k_max, dtype=bool)[None, :, :])
    sp_i3 = species[:, None, None]
    sp_j3 = sp_j[:, :, None]
    sp_k3 = sp_j[:, None, :]
    is_csc = mask_k & (sp_i3 == 1) & (sp_j3 == 0) & (sp_k3 == 0)
    w_ijk = jnp.where(is_csc, fc_sic[:, :, None] * fc_sic[:, None, :], 0.0)
    is_z3 = 1.0 - jax.nn.sigmoid((z_c - 3.45) / 0.18)[:, None, None]
    du_ang = is_z3 * (0.35 * (cos_ijk + 0.30) ** 2 - 0.10 * jnp.exp(-((cos_ijk + 0.5) / 0.08) ** 2))
    e_ang_pert = 0.5 * jnp.sum(w_ijk * du_ang)

    # 4. Mild Si-Si equilibrium shift
    w_sisi = jnp.where(is_sisi, fc_sisi, 0.0)
    du_sisi = 0.12 * (r - 2.28) ** 2 - 0.08
    e_sisi_pert = 0.5 * jnp.sum(w_sisi * du_sisi)

    return e_ea + e_sic_pert + e_cc_pert + e_ang_pert + e_sisi_pert


def build_manybody_twin_patch(a_cc: float = EA_GRAPHENE_CC_A, seed: int = 101) -> dict[str, Any]:
    """Build a ~175-atom graphene patch with 4 Si-C3, 3 Si-C4, 1 Si-C2 edge, and 1 Si-Si dimer."""
    rng = np.random.default_rng(seed)
    a1 = np.array([np.sqrt(3.0) * a_cc, 0.0, 0.0])
    a2 = np.array([0.5 * np.sqrt(3.0) * a_cc, 1.5 * a_cc, 0.0])
    pts = [
        ix * a1 + iy * a2 + np.array([0.0, b, 0.0])
        for ix in range(10)
        for iy in range(9)
        for b in (0.0, a_cc)
    ]
    pos = np.array(pts, dtype=np.float64)
    pos -= pos.mean(axis=0)
    sp = np.zeros(len(pos), dtype=np.int32)

    x_min, x_max = pos[:, 0].min(), pos[:, 0].max()
    y_min, y_max = pos[:, 1].min(), pos[:, 1].max()
    is_pin = (
        (pos[:, 0] < x_min + 2.0)
        | (pos[:, 0] > x_max - 2.0)
        | (pos[:, 1] < y_min + 2.0)
        | (pos[:, 1] > y_max - 2.0)
    )
    used: set[int] = set()

    def _pick(tx: float, ty: float) -> int:
        cands = [i for i in np.where(~is_pin)[0] if i not in used]
        return cands[int(np.argmin([np.hypot(pos[i, 0] - tx, pos[i, 1] - ty) for i in cands]))]

    def _reserve(cx: float, cy: float, rad: float = 3.2) -> None:
        d = np.linalg.norm(pos[:, :2] - np.array([cx, cy]), axis=1)
        used.update(np.where(d < rad)[0].tolist())

    # 4 isolated Si-C3 sites
    for k, (tx, ty) in enumerate([(-6.5, -4.5), (6.5, -4.5), (-6.5, 4.5), (0.0, -5.0)]):
        idx = _pick(tx, ty)
        sp[idx] = 1
        pos[idx, 2] = 0.55 if k % 2 == 0 else -0.55
        _reserve(pos[idx, 0], pos[idx, 1], 3.2)

    remove_set: set[int] = set()
    # 3 isolated Si-C4 divacancy sites
    for tx, ty in [(6.5, 4.5), (-2.0, 4.5), (3.8, 0.2)]:
        ca = _pick(tx, ty)
        da = np.linalg.norm(pos[:, :2] - pos[ca, :2], axis=1)
        nbs = [int(i) for i in np.where((da > 0.5) & (da < 1.75) & (~is_pin))[0] if i not in used]
        if nbs:
            cb = nbs[0]
            mid = 0.5 * (pos[ca] + pos[cb])
            pos[ca] = mid
            sp[ca] = 1
            remove_set.add(cb)
            dm = np.linalg.norm(pos[:, :2] - mid[:2], axis=1)
            for nb in np.where((dm > 1.0) & (dm < 2.25))[0]:
                if nb not in (ca, cb):
                    pos[nb, :2] = mid[:2] + 0.88 * (pos[nb, :2] - mid[:2])
            _reserve(mid[0], mid[1], 3.5)

    # 1 Si-C2 edge hole near (-4.2, 0.0)
    h0 = _pick(-4.2, 0.0)
    dh = np.linalg.norm(pos[:, :2] - pos[h0, :2], axis=1)
    hn = [int(i) for i in np.where((dh > 0.5) & (dh < 1.75) & (~is_pin))[0] if i not in used]
    if len(hn) >= 2:
        remove_set.add(h0)
        remove_set.add(hn[0])
        sp[hn[1]] = 1
        pos[hn[1], 2] = 0.25 * rng.choice([-1.0, 1.0])
        _reserve(pos[h0, 0], pos[h0, 1], 3.5)

    # 1 Si-Si dimer near (0.0, 0.0)
    d1 = _pick(0.2, 0.2)
    dd1 = np.linalg.norm(pos[:, :2] - pos[d1, :2], axis=1)
    dn = [int(i) for i in np.where((dd1 > 0.5) & (dd1 < 1.75) & (~is_pin))[0] if i not in used]
    if dn:
        d2 = dn[0]
        sp[d1] = 1
        sp[d2] = 1
        pos[d1, 2] = 0.52
        pos[d2, 2] = -0.52

    keep = np.ones(len(pos), dtype=bool)
    for r_i in remove_set:
        keep[r_i] = False

    return {
        "pos0": pos[keep],
        "species": sp[keep],
        "is_pinned": is_pin[keep],
    }


def generate_manybody_twin_dataset(
    n_frames: int = 50,
    sim_temp_k: float = 950.0,
    sigma_loc_A: float = 0.035,
    c_dropout_near_si: float = 0.05,
    seed: int = 101,
) -> dict[str, Any]:
    """Generate 50-frame Hidden-Truth Many-Body Digital Twin with exact held-out 3D forces/energies."""
    init_jax()
    patch = build_manybody_twin_patch(seed=seed)
    pos0, sp, is_pin = patch["pos0"], patch["species"], patch["is_pinned"]
    ni, nm = build_padded_neighbor_list(pos0, r_skin=3.40, k_max=16)

    pos0_j = jnp.asarray(pos0, dtype=jnp.float64)
    sp_j = jnp.asarray(sp, dtype=jnp.int32)
    ni_j = jnp.asarray(ni, dtype=jnp.int32)
    nm_j = jnp.asarray(nm, dtype=bool)
    pin_w = jnp.asarray(is_pin[:, None], dtype=jnp.float64)

    def _e_phys(x: jax.Array) -> jax.Array:
        return compute_hidden_truth_energy_nbr(x, sp_j, ni_j, nm_j)

    def _e_pin(x: jax.Array) -> jax.Array:
        return _e_phys(x) + 0.5 * 5.0 * jnp.sum(pin_w * (x - pos0_j) ** 2)

    vg_phys = jax.jit(jax.value_and_grad(_e_phys))
    g_pin = jax.jit(jax.grad(_e_pin))

    def _rel_step(x: jax.Array, _: None):
        return x + jnp.clip(-0.006 * g_pin(x), -0.04, 0.04), None

    pos_rel, _ = jax.lax.scan(_rel_step, pos0_j, None, length=450)

    # BAOAB Langevin MD at 950 K
    conv = 0.0096485332
    mass = jnp.where(sp_j == 0, 12.011, 28.085)[:, None]
    kbt = KB_EV_PER_K * sim_temp_k
    dt_fs = 0.5
    gamma_fs = 0.05
    c1 = jnp.exp(-gamma_fs * dt_fs)
    sigma_v = jnp.sqrt((kbt * conv / mass) * (1.0 - c1 ** 2))

    def md_step(carry, key):
        x, v = carry
        acc = -g_pin(x) * conv / mass
        v = v + 0.5 * dt_fs * acc
        x = x + 0.5 * dt_fs * v
        v = c1 * v + sigma_v * jax.random.normal(key, shape=x.shape, dtype=jnp.float64)
        x = x + 0.5 * dt_fs * v
        acc2 = -g_pin(x) * conv / mass
        v = v + 0.5 * dt_fs * acc2
        return (x, v), None

    md_block = jax.jit(lambda c, ks: jax.lax.scan(md_step, c, ks))
    key = jax.random.PRNGKey(seed + 55)
    key, k_eq = jax.random.split(key)
    carry, _ = md_block((pos_rel, jnp.zeros_like(pos_rel)), jax.random.split(k_eq, 350))

    frames_3d = np.empty((n_frames, len(pos0), 3), dtype=np.float64)
    energies_true = np.empty((n_frames,), dtype=np.float64)
    forces_true = np.empty((n_frames, len(pos0), 3), dtype=np.float64)

    for t in range(n_frames):
        key, k_sub = jax.random.split(key)
        carry, _ = md_block(carry, jax.random.split(k_sub, 60))
        xt = carry[0]
        et, gt = vg_phys(xt)
        frames_3d[t] = np.asarray(xt, dtype=np.float64)
        energies_true[t] = float(et)
        forces_true[t] = -np.asarray(gt, dtype=np.float64)

    # Corrupt 2D observations (CRLB noise + 5% halo dropout near Si)
    rng = np.random.default_rng(seed + 999)
    si_idx = np.where(sp == 1)[0]
    c_idx = np.where(sp == 0)[0]

    frames_obs: dict[int, dict[str, np.ndarray]] = {}
    for t in range(n_frames):
        xy_clean = frames_3d[t, :, :2]
        xy_obs = xy_clean + rng.normal(0.0, sigma_loc_A, size=xy_clean.shape)
        keep = np.ones(len(sp), dtype=bool)
        if c_dropout_near_si > 0:
            for s in si_idx:
                d2 = np.linalg.norm(xy_clean[c_idx] - xy_clean[s], axis=1)
                for ci in c_idx[d2 < 2.15]:
                    if rng.random() < c_dropout_near_si:
                        keep[ci] = False
        pos_f = xy_obs[keep]
        sp_f = sp[keep]
        si_ok = np.ones(len(sp_f), dtype=bool)
        mot = classify_frame_motifs(pos_f, sp_f, si_quality_ok=si_ok)
        frames_obs[t] = {
            "pos_A": pos_f,
            "species": sp_f,
            "si_quality_ok": si_ok,
            "motif_id": mot["motif_ids"],
        }

    train_frames = {f: frames_obs[f] for f in range(35) if f in frames_obs}
    val_frames = {f: frames_obs[f] for f in range(35, n_frames) if f in frames_obs}

    # Measure relaxed ground-truth motif metrics for reporting
    pos_rel_np = np.asarray(pos_rel, dtype=np.float64)
    d_rel = np.linalg.norm(pos_rel_np[:, None, :] - pos_rel_np[None, :, :], axis=-1)
    c3_3d, c3_2d, z_c3, c4_3d, c4_2d, cc_c4 = [], [], [], [], [], []
    for s in si_idx:
        nbs = np.where((sp == 0) & (d_rel[s] > 0.5) & (d_rel[s] < 2.30))[0]
        if len(nbs) == 3:
            c3_3d.extend(d_rel[s, nbs].tolist())
            c3_2d.extend(np.linalg.norm(pos_rel_np[nbs, :2] - pos_rel_np[s, :2], axis=1).tolist())
            z_c3.append(abs(float(pos_rel_np[s, 2] - np.mean(pos_rel_np[nbs, 2]))))
        elif len(nbs) == 4:
            c4_3d.extend(d_rel[s, nbs].tolist())
            c4_2d.extend(np.linalg.norm(pos_rel_np[nbs, :2] - pos_rel_np[s, :2], axis=1).tolist())
            for nb in nbs:
                c_nbs = np.where((sp == 0) & (d_rel[nb] > 0.5) & (d_rel[nb] < 1.85))[0]
                cc_c4.extend(d_rel[nb, c_nbs].tolist())

    # Compare initial theta=0 EA Force RMSE on held-out 35..49 frames
    p_zero = ErhartAlbeResidualParams.zero()
    vg_ea = jax.jit(jax.value_and_grad(lambda x: compute_ea_residual_energy_nbr(x, sp_j, ni_j, nm_j, p_zero)))
    ea_f_err_sq = []
    for t in range(35, n_frames):
        _, g_ea = vg_ea(jnp.asarray(frames_3d[t]))
        f_ea = -np.asarray(g_ea)
        ea_f_err_sq.append(np.sum((f_ea[~is_pin] - forces_true[t, ~is_pin]) ** 2, axis=-1))

    truth_meta = {
        "sim_temp_k": sim_temp_k,
        "kbt_eV": float(kbt),
        "sigma_loc_A": sigma_loc_A,
        "n_atoms": len(sp),
        "n_si": len(si_idx),
        "relaxed_sic3_3d_A": float(np.mean(c3_3d)) if c3_3d else float("nan"),
        "relaxed_sic3_2d_A": float(np.mean(c3_2d)) if c3_2d else float("nan"),
        "relaxed_sic3_z_A": float(np.mean(z_c3)) if z_c3 else float("nan"),
        "relaxed_sic4_3d_A": float(np.mean(c4_3d)) if c4_3d else float("nan"),
        "relaxed_sic4_2d_A": float(np.mean(c4_2d)) if c4_2d else float("nan"),
        "relaxed_cc_near_sic4_A": float(np.mean(cc_c4)) if cc_c4 else float("nan"),
        "ea_baseline_force_rmse_eV_A": float(np.sqrt(np.mean(np.concatenate(ea_f_err_sq)))),
    }

    return {
        "truth_meta": truth_meta,
        "species": sp,
        "is_pinned": is_pin,
        "pos_relaxed_3d": pos_rel_np,
        "frames_3d": frames_3d,
        "energies_true_eV": energies_true,
        "forces_true_eV_A": forces_true,
        "nbr_idx": ni,
        "nbr_mask": nm,
        "train_frames": train_frames,
        "val_frames": val_frames,
    }
