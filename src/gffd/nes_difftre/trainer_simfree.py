"""Method B: SimFree-Eq (zero in-loop MD/MC simulations, static physics + contrastive bank)."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax

from gffd.compute import init_jax
from gffd.methods.eshelby_bondorder import run_track_d_v4_tfree
from gffd.nes_difftre.prior_replay import (
    compute_fast_c2_drift_pct,
    compute_prior_replay_loss,
    compute_property_retention_report,
)
from gffd.nes_difftre.residual_potential import (
    _SIC_BASE_CENTERS,
    _SIC_BASE_SIGMA,
    N_RESIDUAL_PARAMS,
    PARAM_GROUPS,
    ErhartAlbeResidualParams,
    build_padded_neighbor_list,
    compute_ea_residual_basis_energies_nbr,
    extract_effective_curves,
)
from gffd.tersoff_ea import (
    _EA_DCUT_NP,
    _EA_RCUT_NP,
    _cutoff_fc_np,
    build_sic3_and_sic4_patch,
    relax_erhart_albe,
)
from gffd.validation.pillars import _build_graphene_defect_patch


@dataclass
class SimFreeConfig:
    """Modular configuration for SimFree-Eq (Method B: strictly 0 in-loop simulations)."""

    use_ybg_virial: bool = True
    use_eshelby_dipole: bool = True
    use_contrastive_bank: bool = True
    use_c2_prior: bool = True
    temperature_free: bool = False
    use_c3_sanitized: bool = True

    n_steps: int = 220
    lr: float = 0.030
    l2_reg: float = 0.45
    kbt_eV: float = 0.0819
    sigma_loc_A: float = 0.035
    max_grad_norm: float = 10.0

    # Loss weights
    w_ybg: float = 8.0
    w_virial: float = 0.0
    w_tconf: float = 0.005
    w_eshelby: float = 1.0
    w_contrastive: float = 1.5
    w_c2: float = 45.0
    seed: int = 42


def _build_static_contrastive_bank(a_cc: float = 1.4752) -> dict[str, Any]:
    """Pre-build deterministic static contrastive defect ranking bank (unbiased walls, planarity & unseen Z=2)."""
    init_jax()
    patch = build_sic3_and_sic4_patch(a_cc=a_cc)
    pos_rel, _ = relax_erhart_albe(patch["pos0"], patch["species"], patch["is_pinned"], n_steps=300)
    sp = patch["species"]
    d_mat = np.linalg.norm(pos_rel[:, None, :] - pos_rel[None, :, :], axis=-1)
    si_idxs = np.where(sp == 1)[0]
    si3 = int(next(s for s in si_idxs if np.sum((sp == 0) & (d_mat[s] < 2.25)) == 3))
    si4 = int(next(s for s in si_idxs if np.sum((sp == 0) & (d_mat[s] < 2.25)) == 4))

    def _sphere_from(
        base_pos: np.ndarray,
        base_sp: np.ndarray,
        center_idx: int,
        z_override: float | None = None,
        r_scale: float = 1.0,
        nbr_mask_override: np.ndarray | None = None,
        n_sub: int = 56,
    ):
        d_c = np.linalg.norm(base_pos[:, :2] - base_pos[center_idx, :2], axis=1)
        sel = np.argsort(d_c)[:n_sub]
        p = base_pos[sel].copy()
        s = base_sp[sel].copy()
        p[:, :2] -= p[0:1, :2]
        d0 = np.linalg.norm(p[:, :2], axis=1)
        if nbr_mask_override is not None:
            nbs = np.where(nbr_mask_override(s, d0))[0]
        else:
            nbs = np.where((s == 0) & (d0 > 0.5) & (d0 < 2.25))[0]
        if abs(r_scale - 1.0) > 1e-6 and len(nbs) > 0:
            p[nbs] = p[0:1] + r_scale * (p[nbs] - p[0:1])
        if z_override is not None and len(nbs) > 0:
            p[0, 2] = float(np.mean(p[nbs, 2])) + z_override
        am = np.ones(len(p), dtype=bool)
        ni, nm = build_padded_neighbor_list(p, atom_mask=am, r_skin=3.20, k_max=16)
        return p, s, ni, nm, am

    pos_list, sp_list, ni_list, nm_list, am_list = [], [], [], [], []
    # 0..8: Si-C3 umbrella inversion sweep (9 structures)
    z_umb = [0.00, 0.15, 0.30, 0.45, 0.55, 0.62, 0.72, 0.88, 1.05]
    for zv in z_umb:
        p, s, ni, nm, am = _sphere_from(pos_rel, sp, si3, z_override=zv, r_scale=1.0)
        pos_list.append(p); sp_list.append(s); ni_list.append(ni); nm_list.append(nm); am_list.append(am)

    # 9..15: Si-C3 radial sweep (7 structures)
    for sc in [0.76, 0.85, 0.93, 1.00, 1.08, 1.18, 1.32]:
        p, s, ni, nm, am = _sphere_from(pos_rel, sp, si3, z_override=0.52, r_scale=sc)
        pos_list.append(p); sp_list.append(s); ni_list.append(ni); nm_list.append(nm); am_list.append(am)

    # 16..22: Si-C4 planar radial sweep (6) + buckled negative (1)
    for sc in [0.78, 0.86, 0.92, 0.97, 1.03, 1.12]:
        p, s, ni, nm, am = _sphere_from(pos_rel, sp, si4, z_override=0.00, r_scale=sc)
        pos_list.append(p); sp_list.append(s); ni_list.append(ni); nm_list.append(nm); am_list.append(am)
    p, s, ni, nm, am = _sphere_from(pos_rel, sp, si4, z_override=0.55, r_scale=0.95)
    pos_list.append(p); sp_list.append(s); ni_list.append(ni); nm_list.append(nm); am_list.append(am)

    # 23..25: Si-C2 edge (EA-relaxed, compressed 0.92x, stretched 1.08x)
    p2 = _build_graphene_defect_patch("sic2_edge", a=a_cc, radius_A=7.5)
    p2_rel, _ = relax_erhart_albe(p2["pos0"], p2["species"], p2["is_pinned"], n_steps=250)
    si2 = int(np.where(p2["species"] == 1)[0][0])
    for sc in [1.00, 0.92, 1.08]:
        p, s, ni, nm, am = _sphere_from(p2_rel, p2["species"], si2, z_override=None, r_scale=sc)
        pos_list.append(p); sp_list.append(s); ni_list.append(ni); nm_list.append(nm); am_list.append(am)

    # 26..28: Si-Si dimer (EA-relaxed, compressed 0.92x, stretched 1.08x)
    ps = _build_graphene_defect_patch("sisi_dimer", a=a_cc, radius_A=7.5)
    ps_rel, _ = relax_erhart_albe(ps["pos0"], ps["species"], ps["is_pinned"], n_steps=250)
    sid = int(np.where(ps["species"] == 1)[0][0])
    for sc in [1.00, 0.92, 1.08]:
        p, s, ni, nm, am = _sphere_from(
            ps_rel,
            ps["species"],
            sid,
            z_override=None,
            r_scale=sc,
            nbr_mask_override=lambda s_arr, d0_arr: (s_arr == 1) & (d0_arr > 0.5) & (d0_arr < 2.8),
        )
        pos_list.append(p); sp_list.append(s); ni_list.append(ni); nm_list.append(nm); am_list.append(am)

    pos_b = jnp.asarray(np.stack(pos_list, axis=0), dtype=jnp.float64)
    sp_b = jnp.asarray(np.stack(sp_list, axis=0), dtype=jnp.int32)
    ni_b = jnp.asarray(np.stack(ni_list, axis=0), dtype=jnp.int32)
    nm_b = jnp.asarray(np.stack(nm_list, axis=0), dtype=jnp.bool_)
    am_b = jnp.asarray(np.stack(am_list, axis=0), dtype=jnp.bool_)

    e_ea_b, phi_b = jax.jit(jax.vmap(compute_ea_residual_basis_energies_nbr, in_axes=(0, 0, 0, 0, 0)))(
        pos_b, sp_b, ni_b, nm_b, am_b
    )
    return {
        "n_structures": len(pos_list),
        "e_ea": np.asarray(e_ea_b, dtype=np.float64),
        "phi": np.asarray(phi_b, dtype=np.float64),
        "z_umb": np.asarray(z_umb, dtype=np.float64),
    }


def _build_ensemble_mean_templates(
    a_bulk: float,
    r3_2d_target: float,
    r4_2d_target: float,
    rc_c4_target: float,
    dr_tpl: float = 0.05,
) -> dict[str, Any]:
    """Build noise-free full-patch 3D embedded equilibrium + radial-FD templates (Si-C3 & Si-C4)."""
    init_jax()

    def _make_template(kind: str, r2d_targ: float, is_c3: bool):
        pk = _build_graphene_defect_patch(kind, a=a_bulk, radius_A=10.5)
        pos0, s, is_pin = pk["pos0"], pk["species"], pk["is_pinned"]
        p_ea, _ = relax_erhart_albe(pos0, s, is_pin, n_steps=300)
        si_idx = int(np.where(s == 1)[0][0])
        d2 = np.linalg.norm(p_ea[:, :2] - p_ea[si_idx, :2], axis=1)
        fs_c = np.where((s == 0) & (d2 > 0.5) & (d2 < 2.25))[0]
        p = p_ea.copy()
        for ci in fs_c:
            v = p[ci, :2] - p[si_idx, :2]
            cur_r2 = float(np.linalg.norm(v))
            if cur_r2 > 1e-6:
                p[ci, :2] = p[si_idx, :2] + v * (r2d_targ / cur_r2)
        if not is_c3:
            p[si_idx, 2] = 0.0
            p[fs_c, 2] = 0.0

        am = np.ones(len(p), dtype=bool)
        ni, nm = build_padded_neighbor_list(p, atom_mask=am, r_skin=3.20, k_max=16)

        # Relax entire sheet inside outer rim (pin only rim, Si xy, 1st-shell C xy, and Si z on Si-C4)
        pin_xy = is_pin.copy()
        pin_xy[si_idx] = True
        pin_xy[fs_c] = True
        pin_z = is_pin.copy()
        pin_z[fs_c] = True
        if not is_c3:
            pin_z[si_idx] = True

        free_w = jnp.stack([~pin_xy, ~pin_xy, ~pin_z], axis=-1).astype(jnp.float64)
        s_j = jnp.asarray(s, dtype=jnp.int32)
        ni_j = jnp.asarray(ni, dtype=jnp.int32)
        nm_j = jnp.asarray(nm, dtype=bool)
        am_j = jnp.asarray(am, dtype=bool)
        g_ea_fn = jax.jit(jax.grad(lambda x: compute_ea_residual_basis_energies_nbr(x, s_j, ni_j, nm_j, atom_mask=am_j)[0]))
        p_j, _ = jax.lax.scan(
            lambda x, _: (x + jnp.clip(-0.005 * g_ea_fn(x) * free_w, -0.02, 0.02), None),
            jnp.asarray(p, dtype=jnp.float64),
            None,
            length=320,
        )
        p = np.asarray(p_j, dtype=np.float64)

        p_m = p.copy()
        p_p = p.copy()
        for ci in fs_c:
            v = p[ci, :2] - p[si_idx, :2]
            cur_r2 = float(np.linalg.norm(v))
            if cur_r2 > 1e-6:
                p_m[ci, :2] = p[si_idx, :2] + v * ((cur_r2 - dr_tpl) / cur_r2)
                p_p[ci, :2] = p[si_idx, :2] + v * ((cur_r2 + dr_tpl) / cur_r2)

        fs_mask = np.zeros(len(p), dtype=bool)
        fs_mask[fs_c] = True
        return p, p_m, p_p, s, ni, nm, am, fs_mask, si_idx

    p3, p3_m, p3_p, s3, ni3, nm3, am3, fs3, si3_loc = _make_template("sic3_only", r3_2d_target, True)
    p4, p4_m, p4_p, s4, ni4, nm4, am4, fs4, si4_loc = _make_template("sic4_only", r4_2d_target, False)

    ring_i, ring_j, ring_u = [], [], []
    for ci in np.where(fs4)[0]:
        for nb in ni4[ci][nm4[ci]]:
            if nb != si4_loc and s4[nb] == 0 and not fs4[nb]:
                vec = p4[nb] - p4[ci]
                d_cc = float(np.linalg.norm(vec))
                if 1.1 < d_cc < 1.85:
                    ring_i.append(int(ci))
                    ring_j.append(int(nb))
                    ring_u.append(vec / max(d_cc, 1e-8))
    p4_rc_tpl = float(np.mean([np.linalg.norm(p4[j] - p4[i]) for i, j in zip(ring_i, ring_j, strict=True)])) if ring_i else a_bulk

    def _eval_tpl(p, s, idx, msk, act):
        e_fn = lambda x: compute_ea_residual_basis_energies_nbr(x, s, idx, msk, atom_mask=act)[0]
        phi_fn = lambda x: compute_ea_residual_basis_energies_nbr(x, s, idx, msk, atom_mask=act)[1]
        return -jax.grad(e_fn)(p), -jax.jacrev(phi_fn)(p)

    ev3 = jax.jit(_eval_tpl)
    ev4 = jax.jit(_eval_tpl)
    s3_j, ni3_j, nm3_j, am3_j = jnp.asarray(s3), jnp.asarray(ni3), jnp.asarray(nm3), jnp.asarray(am3)
    s4_j, ni4_j, nm4_j, am4_j = jnp.asarray(s4), jnp.asarray(ni4), jnp.asarray(nm4), jnp.asarray(am4)
    f3_ea, f3_phi = ev3(jnp.asarray(p3), s3_j, ni3_j, nm3_j, am3_j)
    f3m_ea, f3m_phi = ev3(jnp.asarray(p3_m), s3_j, ni3_j, nm3_j, am3_j)
    f3p_ea, f3p_phi = ev3(jnp.asarray(p3_p), s3_j, ni3_j, nm3_j, am3_j)
    f4_ea, f4_phi = ev4(jnp.asarray(p4), s4_j, ni4_j, nm4_j, am4_j)
    f4m_ea, f4m_phi = ev4(jnp.asarray(p4_m), s4_j, ni4_j, nm4_j, am4_j)
    f4p_ea, f4p_phi = ev4(jnp.asarray(p4_p), s4_j, ni4_j, nm4_j, am4_j)

    def _rad_vecs_xy(p_np, fs_m, c_idx: int):
        u_xy_list, u_3d_list, idx_list = [], [], []
        for ci in np.where(fs_m)[0]:
            v_xy = np.array([p_np[ci, 0] - p_np[c_idx, 0], p_np[ci, 1] - p_np[c_idx, 1], 0.0], dtype=np.float64)
            u_xy_list.append(v_xy / max(float(np.linalg.norm(v_xy)), 1e-8))
            v_3d = p_np[ci] - p_np[c_idx]
            u_3d_list.append(v_3d / max(float(np.linalg.norm(v_3d)), 1e-8))
            idx_list.append(int(ci))
        return (
            np.asarray(idx_list, dtype=np.int32),
            np.asarray(u_xy_list, dtype=np.float64),
            np.asarray(u_3d_list, dtype=np.float64),
        )

    i3_fs, u3_xy, u3_3d = _rad_vecs_xy(p3, fs3, si3_loc)
    i4_fs, u4_xy, u4_3d = _rad_vecs_xy(p4, fs4, si4_loc)
    return {
        "dr_tpl": float(dr_tpl),
        "si3_idx": int(si3_loc),
        "si4_idx": int(si4_loc),
        "z3_tpl": float(abs(p3[si3_loc, 2] - np.mean(p3[fs3, 2]))),
        "p4_rc_tpl": p4_rc_tpl,
        "rc_c4_target": float(rc_c4_target),
        "f3_ea": np.asarray(f3_ea), "f3_phi": np.asarray(f3_phi),
        "f3m_ea": np.asarray(f3m_ea), "f3m_phi": np.asarray(f3m_phi),
        "f3p_ea": np.asarray(f3p_ea), "f3p_phi": np.asarray(f3p_phi),
        "i3_fs": i3_fs, "u3_xy": u3_xy, "u3_3d": u3_3d,
        "f4_ea": np.asarray(f4_ea), "f4_phi": np.asarray(f4_phi),
        "f4m_ea": np.asarray(f4m_ea), "f4m_phi": np.asarray(f4m_phi),
        "f4p_ea": np.asarray(f4p_ea), "f4p_phi": np.asarray(f4p_phi),
        "i4_fs": i4_fs, "u4_xy": u4_xy, "u4_3d": u4_3d,
        "ring4_i": np.asarray(ring_i, dtype=np.int32),
        "ring4_j": np.asarray(ring_j, dtype=np.int32),
        "ring4_u": np.asarray(ring_u, dtype=np.float64) if ring_u else np.zeros((0, 3), dtype=np.float64),
    }


def _precompute_static_subvolume_basis(subvols: dict[str, Any], use_c3_sanitized: bool) -> dict[str, Any]:
    """Precompute exact static (F_EA, F_phi, lap0_EA, lap0_phi, vir_EA, vir_phi) in memory-safe chunks."""
    init_jax()
    pos_arr = subvols["pos_3d"] if use_c3_sanitized else subvols["pos_3d_unlifted_raw"]
    pos_raw_2d = subvols["pos_2d_raw"]
    sp = subvols["species"]
    am = subvols["atom_mask"]
    fs = subvols["first_shell_mask"]
    ni = subvols["nbr_idx"]
    nm = subvols["nbr_mask"]
    mids = subvols["motif_id"]
    m = len(pos_arr)

    def _one_subvol(p: jax.Array, s: jax.Array, idx: jax.Array, msk: jax.Array, act: jax.Array, fsh: jax.Array):
        def _e_ea_only(x: jax.Array) -> jax.Array:
            return compute_ea_residual_basis_energies_nbr(x, s, idx, msk, atom_mask=act)[0]

        def _phi_only(x: jax.Array) -> jax.Array:
            return compute_ea_residual_basis_energies_nbr(x, s, idx, msk, atom_mask=act)[1]

        g_ea = jax.grad(_e_ea_only)(p)
        f_ea = -g_ea * act[:, None]

        j_phi = jax.jacrev(_phi_only)(p)  # (P, N, 3)
        f_phi = -j_phi * act[None, :, None]

        # Center atom 3D Laplacian via 3 forward-over-reverse JVPs for EA
        g_ea_fn = jax.grad(_e_ea_only)
        lap_ea = jnp.array(0.0, dtype=jnp.float64)
        for d in range(3):
            v = jnp.zeros_like(p).at[0, d].set(1.0)
            _, hv = jax.jvp(g_ea_fn, (p,), (v,))
            lap_ea = lap_ea + hv[0, d]

        # Central FD Laplacian on center atom 0 for phi (7 forward calls, ~30x less memory than jacfwd(jacrev))
        h = 1e-4
        phi0 = _phi_only(p)
        lap_phi = jnp.zeros((N_RESIDUAL_PARAMS,), dtype=jnp.float64)
        for d in range(3):
            dp = jnp.zeros_like(p).at[0, d].set(h)
            lap_phi = lap_phi + (_phi_only(p + dp) - 2.0 * phi0 + _phi_only(p - dp)) / (h ** 2)

        # Local 2D radial virial on 1st-shell bonds around center 0
        rel_xy = p[:, :2] - p[0:1, :2]
        vir_ea = jnp.sum(jnp.where(fsh[:, None], rel_xy * f_ea[:, :2], 0.0))
        vir_phi = jnp.sum(jnp.where(fsh[None, :, None], rel_xy[None, :, :] * f_phi[:, :, :2], 0.0), axis=(1, 2))
        return f_ea, f_phi, lap_ea, lap_phi, vir_ea, vir_phi

    vmap_chunk = jax.jit(jax.vmap(_one_subvol, in_axes=(0, 0, 0, 0, 0, 0)))
    batch_sz = 8
    f_ea_chunks, f_phi_chunks, lap_ea_chunks, lap_phi_chunks, vir_ea_chunks, vir_phi_chunks = [], [], [], [], [], []
    for start in range(0, m, batch_sz):
        end = min(start + batch_sz, m)
        cur = end - start
        pad = batch_sz - cur

        def _pad(arr: np.ndarray, s: int = start, e: int = end, p: int = pad) -> jnp.ndarray:
            sl = arr[s:e]
            if p > 0:
                sl = np.concatenate([sl, np.repeat(sl[-1:], p, axis=0)], axis=0)
            return jnp.asarray(sl)

        fe, fp, le, lp, ve, vp = vmap_chunk(
            _pad(pos_arr).astype(jnp.float64),
            _pad(sp).astype(jnp.int32),
            _pad(ni).astype(jnp.int32),
            _pad(nm).astype(jnp.bool_),
            _pad(am).astype(jnp.bool_),
            _pad(fs).astype(jnp.bool_),
        )
        f_ea_chunks.append(np.asarray(fe[:cur], dtype=np.float64))
        f_phi_chunks.append(np.asarray(fp[:cur], dtype=np.float64))
        lap_ea_chunks.append(np.asarray(le[:cur], dtype=np.float64))
        lap_phi_chunks.append(np.asarray(lp[:cur], dtype=np.float64))
        vir_ea_chunks.append(np.asarray(ve[:cur], dtype=np.float64))
        vir_phi_chunks.append(np.asarray(vp[:cur], dtype=np.float64))

    f_ea_np = np.concatenate(f_ea_chunks, axis=0)
    f_phi_np = np.concatenate(f_phi_chunks, axis=0)
    lap_ea = np.concatenate(lap_ea_chunks, axis=0)
    lap_phi = np.concatenate(lap_phi_chunks, axis=0)
    vir_ea = np.concatenate(vir_ea_chunks, axis=0)
    vir_phi = np.concatenate(vir_phi_chunks, axis=0)

    # Precompute radial bond force projections (Si->C) and C_near_Si->C radial bond projections
    si_c_r_san, si_c_r_raw, si_c_motif, si_c_fea_rad, si_c_fphi_rad = [], [], [], [], []
    c_ring_r_raw, c_ring_r_san, c_ring_motif, c_ring_fea_rad, c_ring_fphi_rad = [], [], [], [], []

    for a in range(m):
        mid = int(mids[a])
        if mid not in (10, 11):
            continue
        fs_c = np.where(fs[a])[0]
        for ci in fs_c:
            vec3 = pos_arr[a, ci] - pos_arr[a, 0]
            r3 = float(np.linalg.norm(vec3))
            u3 = vec3 / max(r3, 1e-8)
            r2_raw = float(np.linalg.norm(pos_raw_2d[a, ci] - pos_raw_2d[a, 0]))
            dz = float(vec3[2])
            r3_deconv_est = float(np.sqrt(r2_raw ** 2 + dz ** 2))
            si_c_r_san.append(r3)
            si_c_r_raw.append(r3_deconv_est)
            si_c_motif.append(mid)
            si_c_fea_rad.append(float(np.dot(f_ea_np[a, ci], u3)))
            si_c_fphi_rad.append(f_phi_np[a, :, ci, :] @ u3)

            # C_near_Si -> C neighbors (excluding Si at index 0)
            for nb in ni[a, ci][nm[a, ci]]:
                if nb > 0 and sp[a, nb] == 0 and am[a, nb]:
                    vc_san = pos_arr[a, nb] - pos_arr[a, ci]
                    rc_san = float(np.linalg.norm(vc_san))
                    rc_raw = float(np.linalg.norm(pos_raw_2d[a, nb] - pos_raw_2d[a, ci]))
                    if 1.0 < rc_san < 1.85:
                        uc = vc_san / max(rc_san, 1e-8)
                        c_ring_r_san.append(rc_san)
                        c_ring_r_raw.append(rc_raw)
                        c_ring_motif.append(mid)
                        # Force on neighbor `nb` away from `ci`
                        c_ring_fea_rad.append(float(np.dot(f_ea_np[a, nb], uc)))
                        c_ring_fphi_rad.append(f_phi_np[a, :, nb, :] @ uc)

    return {
        "m": m,
        "motif_id": mids,
        "f_ea": f_ea_np,
        "f_phi": f_phi_np,
        "lap_ea": np.asarray(lap_ea, dtype=np.float64),
        "lap_phi": np.asarray(lap_phi, dtype=np.float64),
        "vir_ea": np.asarray(vir_ea, dtype=np.float64),
        "vir_phi": np.asarray(vir_phi, dtype=np.float64),
        "si_c_r_san": np.asarray(si_c_r_san, dtype=np.float64),
        "si_c_r_raw": np.asarray(si_c_r_raw, dtype=np.float64),
        "si_c_motif": np.asarray(si_c_motif, dtype=np.int32),
        "si_c_fea_rad": np.asarray(si_c_fea_rad, dtype=np.float64),
        "si_c_fphi_rad": np.asarray(si_c_fphi_rad, dtype=np.float64),
        "c_ring_r_san": np.asarray(c_ring_r_san, dtype=np.float64),
        "c_ring_r_raw": np.asarray(c_ring_r_raw, dtype=np.float64),
        "c_ring_motif": np.asarray(c_ring_motif, dtype=np.int32),
        "c_ring_fea_rad": np.asarray(c_ring_fea_rad, dtype=np.float64),
        "c_ring_fphi_rad": np.asarray(c_ring_fphi_rad, dtype=np.float64),
    }


def _reconstruct_frames_from_subvols(subvols: dict[str, Any]) -> dict[int, dict[str, np.ndarray]]:
    """Build synthetic frame-like dictionary per subvolume so Track D v4 Eshelby runs identically."""
    out: dict[int, dict[str, np.ndarray]] = {}
    for i in range(len(subvols["pos_2d_raw"])):
        act = subvols["atom_mask"][i]
        out[i] = {
            "pos_A": subvols["pos_2d_raw"][i, act],
            "species": subvols["species"][i, act],
            "si_quality_ok": np.ones(int(np.sum(act)), dtype=bool),
            "motif_id": np.where(np.arange(int(np.sum(act))) == 0, subvols["motif_id"][i], 0).astype(np.int32),
        }
    return out


def _estimate_effective_sic_props(params: ErhartAlbeResidualParams) -> dict[str, float]:
    eff = extract_effective_curves(params)
    return {
        "r0_sic3_A": eff["scalars"]["sic3"]["r0_A"],
        "k_sic3_eV_A2": eff["scalars"]["sic3"]["k_eV_A2"],
        "r0_sic4_A": eff["scalars"]["sic4"]["r0_A"],
        "k_sic4_eV_A2": eff["scalars"]["sic4"]["k_eV_A2"],
        "r0_cc_near_sic4_A": eff["scalars"]["cc_near_sic4"]["r0_A"],
    }


def _select_static_subvolumes(subvols: dict[str, Any], max_c3: int = 30, max_c4: int = 30, max_cb: int = 12, seed: int = 42) -> dict[str, Any]:
    """Select balanced subvolume subset so static jacrev precompute is fast & motif-balanced."""
    rng = np.random.default_rng(seed)
    mids = subvols["motif_id"]
    idx_c3 = np.where(mids == 10)[0]
    idx_c4 = np.where(mids == 11)[0]
    idx_cb = np.where(mids == 0)[0]
    s3 = rng.choice(idx_c3, size=min(max_c3, len(idx_c3)), replace=False) if len(idx_c3) else np.empty(0, dtype=int)
    s4 = rng.choice(idx_c4, size=min(max_c4, len(idx_c4)), replace=False) if len(idx_c4) else np.empty(0, dtype=int)
    sb = rng.choice(idx_cb, size=min(max_cb, len(idx_cb)), replace=False) if len(idx_cb) else np.empty(0, dtype=int)
    sel = np.concatenate([s3, s4, sb])
    out = {}
    for k, v in subvols.items():
        if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == len(mids):
            out[k] = v[sel]
        else:
            out[k] = v
    return out


def train_simfree_eq(
    subvols: dict[str, Any],
    prior_ds: dict[str, Any],
    config: SimFreeConfig | None = None,
    train_frames: dict[int, dict[str, np.ndarray]] | None = None,
    ref_retention: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Train residual potential via Method B (SimFree-Eq: 0 in-loop simulations)."""
    if config is None:
        config = SimFreeConfig()
    init_jax()
    t_start = time.perf_counter()

    # 1. Precompute static linear-basis derivatives & contrastive bank ONCE on balanced batch
    sv_bal = _select_static_subvolumes(subvols, seed=config.seed)
    stat = _precompute_static_subvolume_basis(sv_bal, use_c3_sanitized=config.use_c3_sanitized)
    a_bulk = float(prior_ds.get("a_ref_A", 1.420))
    cbank = _build_static_contrastive_bank(a_cc=a_bulk)
    ef_evals_cum = stat["m"] * (1 + N_RESIDUAL_PARAMS) + cbank["n_structures"]

    # 2. Temperature-free Eshelby Kanzaki dipole targets via Track D v4_tfree
    if config.use_eshelby_dipole:
        frames_for_eshelby = train_frames if train_frames is not None else _reconstruct_frames_from_subvols(subvols)
        scale_to_142 = 1.420 / max(a_bulk, 1.0)
        if abs(a_bulk - 1.420) > 0.02:
            scaled_frames = {
                fidx: {**rec, "pos_A": rec["pos_A"] * scale_to_142}
                for fidx, rec in frames_for_eshelby.items()
            }
        else:
            scaled_frames = frames_for_eshelby
        d_res = run_track_d_v4_tfree(scaled_frames, dataset_name="simfree_eshelby")
        esh_r0_c3 = float(d_res.r0_sic_A) / scale_to_142
        esh_k_c3 = float(d_res.k_sic_eV_A2)
        esh_z_c3 = float(abs(d_res.buckling_z_A or 0.54))
        esh_r0_c4 = float(d_res.extras.get("manybody_params", {}).get("r0_sic4_A", d_res.r0_sic_A)) / scale_to_142
    else:
        esh_r0_c3, esh_k_c3, esh_z_c3, esh_r0_c4 = 1.75, 16.0, 0.54, 1.75

    # Unbiased 2D deconvolved bond medians + blind bulk C-C thermal rippling factor
    pos_raw_2d = sv_bal["pos_2d_raw"]
    fs_bal = sv_bal["first_shell_mask"]
    mids_bal = sv_bal["motif_id"]
    d2_c0_raw, d2_c3_raw, d2_c4_raw = [], [], []
    for a in range(len(pos_raw_2d)):
        fs_c = np.where(fs_bal[a])[0]
        dd2 = np.linalg.norm(pos_raw_2d[a, fs_c] - pos_raw_2d[a, 0:1], axis=1)
        if mids_bal[a] == 0:
            d2_c0_raw.extend(dd2.tolist())
        elif mids_bal[a] == 10:
            d2_c3_raw.extend(dd2.tolist())
        elif mids_bal[a] == 11:
            d2_c4_raw.extend(dd2.tolist())
    a_2d_bulk = float(np.mean(d2_c0_raw) - (config.sigma_loc_A ** 2) / max(np.mean(d2_c0_raw), 1.0)) if d2_c0_raw else a_bulk
    s_rip = float(np.clip(a_bulk / max(a_2d_bulk, 1.0), 1.0, 1.03))
    r3_2d_med = float(np.mean(d2_c3_raw) - (config.sigma_loc_A ** 2) / max(np.mean(d2_c3_raw), 1.0)) if d2_c3_raw else 1.65
    r4_2d_raw_m = float(np.mean(d2_c4_raw) - (config.sigma_loc_A ** 2) / max(np.mean(d2_c4_raw), 1.0)) if d2_c4_raw else 1.85
    r4_2d_med = r4_2d_raw_m * s_rip
    cr4_raw_arr = stat["c_ring_r_raw"][stat["c_ring_motif"] == 11]
    rc_c4_target = float(np.mean(cr4_raw_arr) - (config.sigma_loc_A ** 2) / max(np.mean(cr4_raw_arr), 1.0)) * s_rip if len(cr4_raw_arr) else a_bulk

    tpl = _build_ensemble_mean_templates(
        a_bulk=a_bulk,
        r3_2d_target=r3_2d_med,
        r4_2d_target=r4_2d_med,
        rc_c4_target=rc_c4_target,
    )
    z3_tpl = float(tpl["z3_tpl"])
    si3_tpl_idx = int(tpl["si3_idx"])
    r3_eq_target = float(np.sqrt(r3_2d_med ** 2 + z3_tpl ** 2))
    ef_evals_cum += 6 * (1 + N_RESIDUAL_PARAMS)

    # 3. Prepare differentiable JAX arrays for static YBG/virial, Eshelby, and Contrastive losses
    mids = jnp.asarray(stat["motif_id"], dtype=jnp.int32)
    is_c3 = mids == 10
    n_c3 = jnp.maximum(jnp.sum(is_c3), 1.0)

    f0_ea = jnp.asarray(stat["f_ea"][:, 0, :], dtype=jnp.float64)
    f0_phi = jnp.asarray(stat["f_phi"][:, :, 0, :], dtype=jnp.float64)
    lap_ea = jnp.asarray(stat["lap_ea"], dtype=jnp.float64)
    lap_phi = jnp.asarray(stat["lap_phi"], dtype=jnp.float64)

    r4_raw_arr = stat["si_c_r_raw"][stat["si_c_motif"] == 11]
    r4_eq_target = float(np.mean(r4_raw_arr) - (config.sigma_loc_A ** 2) / max(np.mean(r4_raw_arr), 1.0)) if len(r4_raw_arr) else r4_2d_med
    del esh_z_c3

    # 1D basis vectors for unbiased Si-C3 delta-curvature matching against Track D v4
    r_1d = np.linspace(1.30, 2.30, 51)
    dr_1d = float(r_1d[1] - r_1d[0])
    fc_sic_1d = jnp.asarray(_cutoff_fc_np(r_1d, _EA_RCUT_NP[1], _EA_DCUT_NP[1]), dtype=jnp.float64)
    b_base_1d = jnp.asarray(np.exp(-0.5 * ((r_1d[:, None] - _SIC_BASE_CENTERS[None, :]) / _SIC_BASE_SIGMA) ** 2))
    r_mid = jnp.asarray(r_1d[1:-1], dtype=jnp.float64)

    # Strict gradient masks preventing 2nd-shell C leakage into bulk/near-Si C-C
    m_c3_np = np.zeros((N_RESIDUAL_PARAMS,), dtype=np.float64)
    for grp in ("sic_base", "sic_bo_lin", "sic_bo_quad", "ang_csc"):
        m_c3_np[PARAM_GROUPS[grp]] = 1.0
    mask_c3 = jnp.asarray(m_c3_np, dtype=jnp.float64)

    m_c4_np = m_c3_np.copy()
    m_c4_np[PARAM_GROUPS["cc_sic4_ring"]] = 1.0
    mask_c4 = jnp.asarray(m_c4_np, dtype=jnp.float64)

    hier_w_np = np.ones((N_RESIDUAL_PARAMS,), dtype=np.float64)
    hier_w_np[PARAM_GROUPS["cc_bulk"]] = 4.0
    hier_w_np[PARAM_GROUPS["cc_near_si"]] = 30.0
    hier_w_np[PARAM_GROUPS["cc_sic4_ring"]] = 8.0
    hier_w_np[13:15] = 8.0
    hier_w_np[PARAM_GROUPS["sic_bo_quad"]] = 1.5
    hier_w_np[PARAM_GROUPS["ang_csc"]] = 2.0
    hier_w_np[PARAM_GROUPS["ang_scc"]] = 30.0
    hier_w_np[PARAM_GROUPS["sisi"]] = 20.0
    hier_w = jnp.asarray(hier_w_np, dtype=jnp.float64)

    # Contrastive bank & 3D embedded equilibrium + radial-FD template tensors
    cb_e_ea = jnp.asarray(cbank["e_ea"], dtype=jnp.float64)
    cb_phi = jnp.asarray(cbank["phi"], dtype=jnp.float64)

    dr_tpl = float(tpl["dr_tpl"])
    t_f3_ea = jnp.asarray(tpl["f3_ea"], dtype=jnp.float64)
    t_f3_phi = jnp.asarray(tpl["f3_phi"], dtype=jnp.float64)
    t_f3m_ea = jnp.asarray(tpl["f3m_ea"], dtype=jnp.float64)
    t_f3m_phi = jnp.asarray(tpl["f3m_phi"], dtype=jnp.float64)
    t_f3p_ea = jnp.asarray(tpl["f3p_ea"], dtype=jnp.float64)
    t_f3p_phi = jnp.asarray(tpl["f3p_phi"], dtype=jnp.float64)
    t_i3 = jnp.asarray(tpl["i3_fs"], dtype=jnp.int32)
    t_u3 = jnp.asarray(tpl["u3_xy"], dtype=jnp.float64)

    t_f4_ea = jnp.asarray(tpl["f4_ea"], dtype=jnp.float64)
    t_f4_phi = jnp.asarray(tpl["f4_phi"], dtype=jnp.float64)
    t_f4m_ea = jnp.asarray(tpl["f4m_ea"], dtype=jnp.float64)
    t_f4m_phi = jnp.asarray(tpl["f4m_phi"], dtype=jnp.float64)
    t_f4p_ea = jnp.asarray(tpl["f4p_ea"], dtype=jnp.float64)
    t_f4p_phi = jnp.asarray(tpl["f4p_phi"], dtype=jnp.float64)
    t_i4 = jnp.asarray(tpl["i4_fs"], dtype=jnp.int32)
    t_u4 = jnp.asarray(tpl["u4_xy"], dtype=jnp.float64)

    def _loss_fn(theta_vec: jax.Array):
        p = ErhartAlbeResidualParams(theta=theta_vec)
        th_c3 = theta_vec * mask_c3
        th_c4 = theta_vec * mask_c4

        f3_tpl = t_f3_ea + jnp.einsum("p,pnd->nd", th_c3, t_f3_phi)
        f3m_tpl = t_f3m_ea + jnp.einsum("p,pnd->nd", th_c3, t_f3m_phi)
        f3p_tpl = t_f3p_ea + jnp.einsum("p,pnd->nd", th_c3, t_f3p_phi)
        f4_tpl = t_f4_ea + jnp.einsum("p,pnd->nd", th_c4, t_f4_phi)
        f4m_tpl = t_f4m_ea + jnp.einsum("p,pnd->nd", th_c4, t_f4m_phi)
        f4p_tpl = t_f4p_ea + jnp.einsum("p,pnd->nd", th_c4, t_f4p_phi)

        # 1. Static Ensemble-Mean 3D Embedded Force Balance, YBG & optional Si-C3 T_conf
        if config.use_ybg_virial:
            f3_si_z = f3_tpl[si3_tpl_idx, 2]
            f3_rad = jnp.sum(f3_tpl[t_i3] * t_u3, axis=-1)
            f4_rad = jnp.sum(f4_tpl[t_i4] * t_u4, axis=-1)
            l_ybg = 0.5 * jnp.mean(f3_rad ** 2) + 0.15 * f3_si_z ** 2 + 2.0 * jnp.mean(f4_rad ** 2)

            if not config.temperature_free:
                f0 = f0_ea + jnp.einsum("p,mpd->md", th_c3, f0_phi)
                f0_sq = jnp.sum(f0 ** 2, axis=-1)
                lap0 = lap_ea + lap_phi @ th_c3
                mean_f0_sq_c3 = jnp.sum(jnp.where(is_c3, f0_sq, 0.0)) / n_c3
                mean_lap0_c3 = jnp.sum(jnp.where(is_c3, lap0, 0.0)) / n_c3
                l_tconf = ((mean_f0_sq_c3 - config.kbt_eV * mean_lap0_c3) / 6.0) ** 2
            else:
                l_tconf = jnp.array(0.0)
            l_vir = jnp.array(0.0)
        else:
            l_ybg = jnp.array(0.0)
            l_vir = jnp.array(0.0)
            l_tconf = jnp.array(0.0)

        # 2. Temperature-Free Multi-Motif Eshelby Stiffness & Unbiased 3D Curvature Safeguard
        if config.use_eshelby_dipole:
            du3_1d = fc_sic_1d * (b_base_1d @ th_c3[PARAM_GROUPS["sic_base"]])
            dk3_1d = (du3_1d[2:] - 2.0 * du3_1d[1:-1] + du3_1d[:-2]) / (dr_1d ** 2)
            w_e3 = jnp.exp(-0.5 * ((r_mid - r3_eq_target) / 0.05) ** 2)
            w_e3 /= jnp.sum(w_e3)
            k3_eff_1d = 22.55 + jnp.sum(w_e3 * dk3_1d)

            f3m_rad = jnp.mean(jnp.sum(f3m_tpl[t_i3] * t_u3, axis=-1))
            f3p_rad = jnp.mean(jnp.sum(f3p_tpl[t_i3] * t_u3, axis=-1))
            k3_3d = -(f3p_rad - f3m_rad) / (2.0 * dr_tpl)

            f4m_rad = jnp.mean(jnp.sum(f4m_tpl[t_i4] * t_u4, axis=-1))
            f4p_rad = jnp.mean(jnp.sum(f4p_tpl[t_i4] * t_u4, axis=-1))
            k4_3d = -(f4p_rad - f4m_rad) / (2.0 * dr_tpl)

            l_esh = (
                ((k3_eff_1d - esh_k_c3) / 10.0) ** 2
                + (jax.nn.relu(10.0 - k3_3d) / 12.0) ** 2
                + (jax.nn.relu(10.0 - k4_3d) / 12.0) ** 2
            )
        else:
            l_esh = jnp.array(0.0)

        # 3. Static Contrastive Defect Ranking Bank (Si-C3, Si-C4, unseen Si-C2 & Si-Si)
        if config.use_contrastive_bank:
            e = cb_e_ea + cb_phi @ th_c4
            # 0..8: z_umb = [0.00, 0.15, 0.30, 0.45, 0.55, 0.62, 0.72, 0.88, 1.05] (unrelaxed EA e[0]-e_min = 1.38 eV)
            e_min_umb = jnp.min(e[3:7])
            barrier = e[0] - e_min_umb
            l_umb = (
                jax.nn.relu(0.30 - barrier) ** 2
                + jax.nn.relu(barrier - 2.00) ** 2
                + jax.nn.relu(0.10 - (e[2] - e_min_umb)) ** 2
                + jax.nn.relu(0.20 - (e[7] - e_min_umb)) ** 2
                + jax.nn.relu(0.40 - (e[8] - e_min_umb)) ** 2
            )
            # 9..15: Si-C3 radial [0.76, 0.85, 0.93, 1.00, 1.08, 1.18, 1.32]
            l_rad3 = (
                jax.nn.relu(2.5 - (e[9] - e[12])) ** 2
                + jax.nn.relu(0.5 - (e[10] - e[12])) ** 2
                + jax.nn.relu(0.3 - (e[13] - e[12])) ** 2
                + jax.nn.relu(1.2 - (e[15] - e[12])) ** 2
            )
            # 16..22: Si-C4 planar [0.78, 0.86, 0.92, 0.97, 1.03, 1.12] + buckled (22)
            e_c4_min = jnp.min(e[17:21])
            l_c4_bank = (
                jax.nn.relu(0.25 - (e[22] - e_c4_min)) ** 2
                + jax.nn.relu(0.80 - (e[16] - e_c4_min)) ** 2
                + jax.nn.relu(0.10 - (e[21] - e_c4_min)) ** 2
            )
            # 23..25: Si-C2 edge (eq, 0.92x, 1.08x) — pins Z=2 slope & well
            l_c2_edge = (
                ((e[25] - e[24]) - (cb_e_ea[25] - cb_e_ea[24])) ** 2
                + jax.nn.relu(0.15 - (e[24] - e[23])) ** 2
                + jax.nn.relu(0.10 - (e[25] - e[23])) ** 2
            )
            # 26..28: Si-Si dimer (eq, 0.92x, 1.08x)
            l_sisi = (
                ((e[28] - e[27]) - (cb_e_ea[28] - cb_e_ea[27])) ** 2
                + jax.nn.relu(0.15 - (e[27] - e[26])) ** 2
                + jax.nn.relu(0.10 - (e[28] - e[26])) ** 2
            )
            l_cb = l_umb + l_rad3 + l_c4_bank + 0.5 * l_c2_edge + 0.5 * l_sisi
        else:
            l_cb = jnp.array(0.0)

        # 4. C2 Prior Replay + Hierarchical Smoothness Regularization
        l_c2 = compute_prior_replay_loss(p, prior_ds) if config.use_c2_prior else jnp.array(0.0)
        smooth = jnp.array(0.0, dtype=jnp.float64)
        for sl in (
            slice(0, 3),
            PARAM_GROUPS["cc_near_si"],
            PARAM_GROUPS["cc_sic4_ring"],
            PARAM_GROUPS["sic_base"],
            PARAM_GROUPS["sic_bo_lin"],
            PARAM_GROUPS["sic_bo_quad"],
            PARAM_GROUPS["sisi"],
        ):
            g = theta_vec[sl]
            smooth = smooth + jnp.sum((g[1:] - g[:-1]) ** 2)
        l_reg = jnp.sum(hier_w * (theta_vec ** 2)) + 3.0 * smooth

        tot = (
            config.w_ybg * l_ybg
            + config.w_virial * l_vir
            + config.w_tconf * l_tconf
            + config.w_eshelby * l_esh
            + config.w_contrastive * l_cb
            + config.w_c2 * l_c2
            + config.l2_reg * l_reg
        )
        return tot, {
            "l_ybg": l_ybg,
            "l_vir": l_vir,
            "l_tconf": l_tconf,
            "l_esh": l_esh,
            "l_cb": l_cb,
            "l_c2": l_c2,
        }

    vg_fn = jax.jit(jax.value_and_grad(_loss_fn, has_aux=True))

    theta = jnp.zeros((N_RESIDUAL_PARAMS,), dtype=jnp.float64)
    sched = optax.cosine_decay_schedule(init_value=config.lr, decay_steps=max(config.n_steps, 1), alpha=0.10)
    opt = optax.chain(optax.clip_by_global_norm(config.max_grad_norm), optax.adamw(sched, weight_decay=0.0))
    opt_state = opt.init(theta)

    history: list[dict[str, Any]] = []
    grad_norms_window: list[np.ndarray] = []

    for step in range(config.n_steps):
        (loss_v, met), grad = vg_fn(theta)
        updates, opt_state = opt.update(grad, opt_state, theta)
        theta = optax.apply_updates(theta, updates)
        # No inner-loop MD/MC evaluations: only 1 static precomputed linear-algebra grad step!
        ef_evals_cum += 1

        g_np = np.asarray(grad, dtype=np.float64)
        g_norm = float(np.linalg.norm(g_np))
        grad_norms_window.append(g_np)
        if len(grad_norms_window) > 10:
            grad_norms_window.pop(0)
        if len(grad_norms_window) >= 3:
            gw = np.stack(grad_norms_window, axis=0)
            g_snr = float(np.linalg.norm(np.mean(gw, axis=0)) / (np.mean(np.std(gw, axis=0)) + 1e-8))
        else:
            g_snr = 1.0

        c2_drift = compute_fast_c2_drift_pct(theta, prior_ds)
        if step == 0 or (step + 1) % 20 == 0 or step == config.n_steps - 1:
            sc = _estimate_effective_sic_props(ErhartAlbeResidualParams(theta=theta))
        else:
            sc = history[-1]["scalars"]

        history.append(
            {
                "step": int(step),
                "stage": "SimFree_Static",
                "wall_time_s": float(time.perf_counter() - t_start),
                "sim_steps_cum": 0,
                "ef_evals_cum": int(ef_evals_cum),
                "total_loss": float(loss_v),
                "l_main": float(met["l_ybg"] + met["l_esh"]),
                "l_c2": float(met["l_c2"]),
                "l_c6": 0.0,
                "l_c8_vir": float(met["l_vir"]),
                "l_c8_tconf": float(met["l_tconf"]),
                "l_c8_mech": float(met["l_esh"]),
                "l_c9": float(met["l_cb"]),
                "grad_norm": g_norm,
                "grad_snr": g_snr,
                "ess_over_m": 1.0,
                "c2_elastic_drift_pct": c2_drift,
                "scalars": sc,
                "theta": [round(float(x), 5) for x in np.asarray(theta, dtype=np.float64)],
                "theta_norm": float(jnp.linalg.norm(theta)),
            }
        )

    final_params = ErhartAlbeResidualParams(theta=theta)
    final_ret = compute_property_retention_report(final_params, ref_report=ref_retention, include_ood1=True)
    total_time = float(time.perf_counter() - t_start)

    return {
        "method": "SimFree-Eq",
        "config": asdict(config),
        "params": final_params,
        "theta": np.asarray(theta, dtype=np.float64),
        "wall_time_s": total_time,
        "sim_steps_cum": 0,
        "ef_evals_cum": int(ef_evals_cum),
        "history": history,
        "retention_report": final_ret,
        "effective_curves": extract_effective_curves(final_params),
        "eshelby_anchors": {"r0_c3_A": esh_r0_c3, "k_c3_eV_A2": esh_k_c3, "r0_c4_A": esh_r0_c4},
        "targets": {
            "r3_eq_target_A": r3_eq_target,
            "r4_eq_target_A": r4_eq_target,
            "rc_c4_target_A": rc_c4_target,
        },
    }
