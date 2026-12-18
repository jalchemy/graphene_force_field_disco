"""Method A: NES-DiffTRe (in-loop short-horizon K-step Langevin simulation trainer)."""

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
    compute_ea_residual_energy_nbr,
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
class NESConfig:
    """Modular configuration for NES-DiffTRe (Method A). Note: C7 intentionally omitted."""

    use_c2_prior: bool = True
    use_c3_sanitized: bool = True
    horizon_K: int = 5
    estimator_mode: str = "bptt_kstep"  # "bptt_1step" | "bptt_kstep" | "girsanov_kstep"
    use_c6_energy_drift: bool = True
    use_c8_virial_tconf: bool = True
    use_c9_sink_defense: bool = True

    stage_a_steps: int = 30
    stage_b_steps: int = 60
    lr_stage_a: float = 0.030
    lr_stage_b: float = 0.018
    l2_reg: float = 0.35
    kbt_eV: float = 0.0819
    sigma_loc_A: float = 0.035
    mob_step: float = 0.0060
    max_grad_norm: float = 10.0

    # Loss weights
    w_stat: float = 200.0
    w_c2: float = 45.0
    w_c6: float = 2.0
    w_c8_virial: float = 0.0
    w_c8_tconf: float = 0.005
    w_c8_mech: float = 1.0
    w_c9: float = 1.5

    girsanov_ess_refresh: float = 0.55
    seed: int = 42


def _build_static_c9_prototypes(a_cc: float = 1.4752) -> dict[str, Any]:
    """Build deterministic Tier-1 adversarial & unseen-edge sink-defense prototypes."""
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
        r_scale_nbrs: float = 1.0,
        nbr_mask_override=None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        d_c = np.linalg.norm(base_pos[:, :2] - base_pos[center_idx, :2], axis=1)
        sel = np.argsort(d_c)[:56]
        p = base_pos[sel].copy()
        s = base_sp[sel].copy()
        p[:, :2] -= p[0:1, :2]
        d0 = np.linalg.norm(p[:, :2], axis=1)
        if nbr_mask_override is not None:
            nbs = np.where(nbr_mask_override(s, d0))[0]
        else:
            nbs = np.where((s == 0) & (d0 > 0.5) & (d0 < 2.25))[0]
        if abs(r_scale_nbrs - 1.0) > 1e-6 and len(nbs) > 0:
            p[nbs] = p[0:1] + r_scale_nbrs * (p[nbs] - p[0:1])
        if z_override is not None and len(nbs) > 0:
            p[0, 2] = float(np.mean(p[nbs, 2])) + z_override
        am = np.ones(len(p), dtype=bool)
        ni, nm = build_padded_neighbor_list(p, atom_mask=am, r_skin=3.20, k_max=16)
        return p, s, ni, nm

    protos_pos, protos_sp, protos_ni, protos_nm = [], [], [], []
    # 0..7: Si-C3 & Si-C4 walls & planarity
    specs = [
        (si3, 0.54, 1.0),
        (si3, 0.00, 1.0),
        (si3, 1.00, 1.0),
        (si3, 0.45, 0.76),
        (si3, 0.54, 1.32),
        (si4, 0.00, 0.95),
        (si4, 0.00, 1.00),
        (si4, 0.55, 0.95),
    ]
    for idx_c, zv, rsc in specs:
        p, s, ni, nm = _sphere_from(pos_rel, sp, idx_c, z_override=zv, r_scale_nbrs=rsc)
        protos_pos.append(p); protos_sp.append(s); protos_ni.append(ni); protos_nm.append(nm)

    # 8..10: Si-C2 edge (eq, 0.92x, 1.08x)
    p2 = _build_graphene_defect_patch("sic2_edge", a=a_cc, radius_A=7.5)
    p2_rel, _ = relax_erhart_albe(p2["pos0"], p2["species"], p2["is_pinned"], n_steps=250)
    si2 = int(np.where(p2["species"] == 1)[0][0])
    for rsc in [1.00, 0.92, 1.08]:
        p, s, ni, nm = _sphere_from(p2_rel, p2["species"], si2, z_override=None, r_scale_nbrs=rsc)
        protos_pos.append(p); protos_sp.append(s); protos_ni.append(ni); protos_nm.append(nm)

    # 11..13: Si-Si dimer (eq, 0.92x, 1.08x)
    ps = _build_graphene_defect_patch("sisi_dimer", a=a_cc, radius_A=7.5)
    ps_rel, _ = relax_erhart_albe(ps["pos0"], ps["species"], ps["is_pinned"], n_steps=250)
    sid = int(np.where(ps["species"] == 1)[0][0])
    for rsc in [1.00, 0.92, 1.08]:
        p, s, ni, nm = _sphere_from(
            ps_rel,
            ps["species"],
            sid,
            z_override=None,
            r_scale_nbrs=rsc,
            nbr_mask_override=lambda s_a, d_a: (s_a == 1) & (d_a > 0.5) & (d_a < 2.8),
        )
        protos_pos.append(p); protos_sp.append(s); protos_ni.append(ni); protos_nm.append(nm)

    pos_b = jnp.asarray(np.stack(protos_pos, axis=0), dtype=jnp.float64)
    sp_b = jnp.asarray(np.stack(protos_sp, axis=0), dtype=jnp.int32)
    ni_b = jnp.asarray(np.stack(protos_ni, axis=0), dtype=jnp.int32)
    nm_b = jnp.asarray(np.stack(protos_nm, axis=0), dtype=bool)
    am_b = jnp.ones(pos_b.shape[:2], dtype=bool)

    e_ea_b, phi_b = jax.jit(jax.vmap(compute_ea_residual_basis_energies_nbr, in_axes=(0, 0, 0, 0, 0)))(
        pos_b, sp_b, ni_b, nm_b, am_b
    )
    return {"e_ea": np.asarray(e_ea_b), "phi": np.asarray(phi_b)}


def _extract_subvolume_targets(subvols: dict[str, Any], sigma_loc_A: float) -> dict[str, Any]:
    """Compute deconvolved target 2D bond/angle observables and g(r) histograms from subvolume bank."""
    pos_raw = subvols["pos_2d_raw"]  # (M, N_sub, 2)
    pos_3d = subvols["pos_3d"]
    am = subvols["atom_mask"]
    fs = subvols["first_shell_mask"]
    sp = subvols["species"]
    mids = subvols["motif_id"]
    ni = subvols["nbr_idx"]
    nm = subvols["nbr_mask"]

    m = len(pos_3d)
    cc_pair_i = np.zeros((m, 12), dtype=np.int32)
    cc_pair_j = np.zeros((m, 12), dtype=np.int32)
    cc_pair_mask = np.zeros((m, 12), dtype=bool)

    d_c0_raw, d_c3_raw, d_c4_raw, d_cc_c3_raw, d_cc_c4_raw, ang_c3_raw = [], [], [], [], [], []
    for a in range(m):
        fs_c = np.where(fs[a])[0]
        if mids[a] == 0:
            dd = np.linalg.norm(pos_raw[a, fs_c] - pos_raw[a, 0:1], axis=1)
            d_c0_raw.extend(dd.tolist())
        elif mids[a] == 10:
            vecs = pos_raw[a, fs_c] - pos_raw[a, 0:1]
            dd = np.linalg.norm(vecs, axis=1)
            d_c3_raw.extend(dd.tolist())
            uv = vecs / np.maximum(dd[:, None], 1e-8)
            for i in range(len(uv)):
                for j in range(i + 1, len(uv)):
                    ang_c3_raw.append(float(np.degrees(np.arccos(np.clip(np.dot(uv[i], uv[j]), -1.0, 1.0)))))
        elif mids[a] == 11:
            dd = np.linalg.norm(pos_raw[a, fs_c] - pos_raw[a, 0:1], axis=1)
            d_c4_raw.extend(dd.tolist())

        if mids[a] in (10, 11):
            p_cnt = 0
            for ci in fs_c:
                for nb in ni[a, ci][nm[a, ci]]:
                    if nb > 0 and sp[a, nb] == 0 and am[a, nb]:
                        d_ij = float(np.linalg.norm(pos_raw[a, ci] - pos_raw[a, nb]))
                        if 1.0 < d_ij < 1.85 and p_cnt < 12:
                            cc_pair_i[a, p_cnt] = int(ci)
                            cc_pair_j[a, p_cnt] = int(nb)
                            cc_pair_mask[a, p_cnt] = True
                            p_cnt += 1
                            if mids[a] == 10:
                                d_cc_c3_raw.append(d_ij)
                            else:
                                d_cc_c4_raw.append(d_ij)

    def _clean_stats_and_hist(arr: list[float], default_m: float, default_s: float, bins: np.ndarray) -> tuple[float, float, np.ndarray]:
        if not arr:
            hist0 = np.exp(-0.5 * ((bins - default_m) / 0.08) ** 2)
            return default_m, default_s, hist0 / np.maximum(np.sum(hist0), 1e-8)
        x = np.asarray(arr, dtype=np.float64)
        raw_m = float(np.mean(x))
        raw_s = float(np.std(x))
        mean_c = float(raw_m - (sigma_loc_A ** 2) / max(raw_m, 1.0))
        var_c = max(float(np.var(x)) - 2.0 * (sigma_loc_A ** 2), default_s ** 2)
        std_c = float(np.sqrt(var_c))
        x_deconv = mean_c + (x - raw_m) * (std_c / max(raw_s, 1e-4))
        w = np.exp(-0.5 * ((x_deconv[:, None] - bins[None, :]) / 0.065) ** 2)
        hist = np.mean(w, axis=0)
        hist /= max(float(np.sum(hist)), 1e-8)
        return mean_c, std_c, hist

    bins_c3 = np.linspace(1.48, 1.92, 6)
    bins_c4 = np.linspace(1.62, 2.12, 6)
    c0_m, _, _ = _clean_stats_and_hist(d_c0_raw, 1.45, 0.05, np.linspace(1.25, 1.65, 5))
    c3_m, c3_s, g_c3_targ = _clean_stats_and_hist(d_c3_raw, 1.62, 0.05, bins_c3)
    c4_m, c4_s, g_c4_targ = _clean_stats_and_hist(d_c4_raw, 1.68, 0.05, bins_c4)
    cc_raw_all = d_cc_c3_raw + d_cc_c4_raw
    cc_m, cc_s, _ = _clean_stats_and_hist(cc_raw_all, 1.45, 0.05, np.linspace(1.25, 1.65, 5))
    cc_c4_m, cc_c4_s, _ = _clean_stats_and_hist(d_cc_c4_raw, cc_m, cc_s, np.linspace(1.25, 1.65, 5))
    ang_m = float(np.mean(ang_c3_raw)) if ang_c3_raw else 116.0

    return {
        "cc_pair_i": cc_pair_i,
        "cc_pair_j": cc_pair_j,
        "cc_pair_mask": cc_pair_mask,
        "c0_2d_mean_A": c0_m,
        "c3_mean_A": c3_m,
        "c3_std_A": c3_s,
        "c4_mean_A": c4_m,
        "c4_std_A": c4_s,
        "cc_ns_mean_A": cc_m,
        "cc_ns_std_A": cc_s,
        "cc_c4_mean_A": cc_c4_m,
        "cc_c4_std_A": cc_c4_s,
        "ang_c3_mean_deg": ang_m,
        "bins_c3": bins_c3,
        "g_c3_targ": g_c3_targ,
        "bins_c4": bins_c4,
        "g_c4_targ": g_c4_targ,
    }


def _select_training_batch(subvols: dict[str, Any], max_c3: int = 14, max_c4: int = 14, max_cb: int = 8, seed: int = 42) -> dict[str, Any]:
    """Select balanced fixed-shape batch of subvolumes so Si-C4 is never drowned out by Si-C3."""
    rng = np.random.default_rng(seed)
    mids = subvols["motif_id"]
    idx_c3 = np.where(mids == 10)[0]
    idx_c4 = np.where(mids == 11)[0]
    idx_cb = np.where(mids == 0)[0]

    sel_c3 = rng.choice(idx_c3, size=min(max_c3, len(idx_c3)), replace=False) if len(idx_c3) else np.empty(0, dtype=int)
    sel_c4 = rng.choice(idx_c4, size=min(max_c4, len(idx_c4)), replace=False) if len(idx_c4) else np.empty(0, dtype=int)
    sel_cb = rng.choice(idx_cb, size=min(max_cb, len(idx_cb)), replace=False) if len(idx_cb) else np.empty(0, dtype=int)
    sel = np.concatenate([sel_c3, sel_c4, sel_cb])

    out = {}
    for k, v in subvols.items():
        if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == len(mids):
            out[k] = v[sel]
        else:
            out[k] = v
    return out


def _estimate_effective_sic_props(params: ErhartAlbeResidualParams) -> dict[str, float]:
    eff = extract_effective_curves(params)
    s3 = eff["scalars"]["sic3"]
    s4 = eff["scalars"]["sic4"]
    scc = eff["scalars"]["cc_near_sic4"]
    return {
        "r0_sic3_A": s3["r0_A"],
        "k_sic3_eV_A2": s3["k_eV_A2"],
        "r0_sic4_A": s4["r0_A"],
        "k_sic4_eV_A2": s4["k_eV_A2"],
        "r0_cc_near_sic4_A": scc["r0_A"],
    }


def train_nes_difftre(
    subvols: dict[str, Any],
    prior_ds: dict[str, Any],
    config: NESConfig | None = None,
    train_frames: dict[int, dict[str, np.ndarray]] | None = None,
    ref_retention: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Train residual potential via Method A (NES-DiffTRe 2-stage short-horizon dynamics)."""
    if config is None:
        config = NESConfig()
    init_jax()
    t_start = time.perf_counter()

    # Subvolume batch + target observables
    sv_raw = subvols if config.use_c3_sanitized else {**subvols, "pos_3d": subvols["pos_3d_unlifted_raw"]}
    batch = _select_training_batch(sv_raw, seed=config.seed)
    targs = _extract_subvolume_targets(batch, sigma_loc_A=config.sigma_loc_A)
    a_bulk = float(prior_ds.get("a_ref_A", 1.420))
    c9_bank = _build_static_c9_prototypes(a_cc=a_bulk)

    # C8 Eshelby mechanical stiffness & equilibrium anchor (from Track D v4_tfree)
    if config.use_c8_virial_tconf:
        if train_frames is None:
            from gffd.nes_difftre.trainer_simfree import _reconstruct_frames_from_subvols
            frames_esh = _reconstruct_frames_from_subvols(subvols)
        else:
            frames_esh = train_frames
        scale_to_142 = 1.420 / max(a_bulk, 1.0)
        scaled_f = (
            {k: {**v, "pos_A": v["pos_A"] * scale_to_142} for k, v in frames_esh.items()}
            if abs(a_bulk - 1.420) > 0.02
            else frames_esh
        )
        d_res = run_track_d_v4_tfree(scaled_f, dataset_name="nes_c8_eshelby")
        esh_k_c3 = float(d_res.k_sic_eV_A2)
    else:
        esh_k_c3 = 16.0

    r_1d = np.linspace(1.30, 2.30, 51)
    dr_1d = float(r_1d[1] - r_1d[0])
    fc_1d = jnp.asarray(_cutoff_fc_np(r_1d, _EA_RCUT_NP[1], _EA_DCUT_NP[1]), dtype=jnp.float64)
    b_base_1d = jnp.asarray(np.exp(-0.5 * ((r_1d[:, None] - _SIC_BASE_CENTERS[None, :]) / _SIC_BASE_SIGMA) ** 2))
    r_mid_1d = jnp.asarray(r_1d[1:-1], dtype=jnp.float64)

    s_rip = float(np.clip(a_bulk / max(targs["c0_2d_mean_A"], 1.0), 1.0, 1.03))
    c4_targ_A = float(targs["c4_mean_A"] * s_rip)
    cc_c4_targ_A = float(targs["cc_c4_mean_A"] * s_rip)
    w_cc_c4 = 0.6 if abs(cc_c4_targ_A - a_bulk) > 0.020 else 0.0

    pos0_np = np.asarray(batch["pos_3d"], dtype=np.float64).copy()
    if config.use_c3_sanitized:
        fs_np = np.asarray(batch["first_shell_mask"], dtype=bool)
        mids_np = np.asarray(batch["motif_id"], dtype=np.int32)
        for mid_t, targ_m in [(10, targs["c3_mean_A"]), (11, c4_targ_A)]:
            idx_m = np.where(mids_np == mid_t)[0]
            if len(idx_m) > 0:
                ds_m = []
                for a in idx_m:
                    fc_a = np.where(fs_np[a])[0]
                    ds_m.extend(np.linalg.norm(pos0_np[a, fc_a, :2] - pos0_np[a, 0:1, :2], axis=1).tolist())
                shift = float(np.clip(targ_m - np.mean(ds_m), -0.025, 0.025)) if ds_m else 0.0
                for a in idx_m:
                    fc_a = np.where(fs_np[a])[0]
                    vecs = pos0_np[a, fc_a, :2] - pos0_np[a, 0:1, :2]
                    norms = np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-8)
                    pos0_np[a, fc_a, :2] += shift * (vecs / norms)

    pos0 = jnp.asarray(pos0_np, dtype=jnp.float64)
    bins_c3 = jnp.asarray(targs["bins_c3"], dtype=jnp.float64)
    g_c3_targ = jnp.asarray(targs["g_c3_targ"], dtype=jnp.float64)
    bins_c4 = jnp.asarray(targs["bins_c4"], dtype=jnp.float64)
    g_c4_targ = jnp.asarray(targs["g_c4_targ"], dtype=jnp.float64)
    sp = jnp.asarray(batch["species"], dtype=jnp.int32)
    am = jnp.asarray(batch["atom_mask"], dtype=jnp.bool_)
    rim = jnp.asarray(batch["is_boundary"], dtype=jnp.bool_)
    fs = jnp.asarray(batch["first_shell_mask"], dtype=jnp.bool_)
    ni = jnp.asarray(batch["nbr_idx"], dtype=jnp.int32)
    nm = jnp.asarray(batch["nbr_mask"], dtype=jnp.bool_)
    mids = jnp.asarray(batch["motif_id"], dtype=jnp.int32)

    cc_pi = jnp.asarray(targs["cc_pair_i"], dtype=jnp.int32)
    cc_pj = jnp.asarray(targs["cc_pair_j"], dtype=jnp.int32)
    cc_pm = jnp.asarray(targs["cc_pair_mask"], dtype=jnp.bool_)

    m_batch = pos0.shape[0]
    k_pin = 5.0
    mob = config.mob_step
    kbt = config.kbt_eV
    sig_noise = float(np.sqrt(2.0 * max(kbt, 1e-6) * mob))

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

    # Precompute static C8 anchor targets from deconvolved observables (or reference geometry)
    is_c3 = mids == 10
    is_c4 = mids == 11
    n_c3 = jnp.maximum(jnp.sum(is_c3), 1.0)

    def _subvol_energy_pinned(x: jax.Array, x_ref: jax.Array, s: jax.Array, idx: jax.Array, msk: jax.Array, act: jax.Array, bnd: jax.Array, p: ErhartAlbeResidualParams) -> jax.Array:
        e_p = compute_ea_residual_energy_nbr(x, s, idx, msk, p, atom_mask=act)
        w_b = bnd.astype(jnp.float64) * act.astype(jnp.float64)
        e_b = 0.5 * k_pin * jnp.sum(w_b[:, None] * (x - x_ref) ** 2)
        return e_p + e_b

    def _center_laplacian(x: jax.Array, x_ref: jax.Array, s: jax.Array, idx: jax.Array, msk: jax.Array, act: jax.Array, bnd: jax.Array, p: ErhartAlbeResidualParams) -> jax.Array:
        # 7 forward energy evals (exact FD Laplacian on atom 0, avoids slow 3rd-order AD)
        h = 1e-3
        e_c = _subvol_energy_pinned(x, x_ref, s, idx, msk, act, bnd, p)
        lap = jnp.array(0.0, dtype=jnp.float64)
        for d in range(3):
            dx = jnp.zeros_like(x).at[0, d].set(h)
            ep = _subvol_energy_pinned(x + dx, x_ref, s, idx, msk, act, bnd, p)
            em = _subvol_energy_pinned(x - dx, x_ref, s, idx, msk, act, bnd, p)
            lap = lap + (ep - 2.0 * e_c + em) / (h ** 2)
        return lap

    def _rollout_one(x0: jax.Array, s: jax.Array, idx: jax.Array, msk: jax.Array, act: jax.Array, bnd: jax.Array, keys: jax.Array, p: ErhartAlbeResidualParams):
        def step(x: jax.Array, k_i: jax.Array):
            g = jax.grad(_subvol_energy_pinned)(x, x0, s, idx, msk, act, bnd, p)
            f = -25.0 * jnp.tanh(g / 25.0)
            eps = jax.random.normal(k_i, shape=x.shape, dtype=jnp.float64)
            x_next = x + (mob * f + sig_noise * eps) * act[:, None]
            return x_next, x

        x_fin, x_hist = jax.lax.scan(step, x0, keys)
        e_ref = _subvol_energy_pinned(x_hist[1] if x_hist.shape[0] >= 3 else x0, x0, s, idx, msk, act, bnd, p)
        e_fin = _subvol_energy_pinned(x_fin, x0, s, idx, msk, act, bnd, p)
        g_fin = jax.grad(_subvol_energy_pinned)(x_fin, x0, s, idx, msk, act, bnd, p)
        f_fin = -g_fin * act[:, None]
        lap0 = _center_laplacian(x_fin, x0, s, idx, msk, act, bnd, p)
        return x_fin, x_hist, e_ref, e_fin, f_fin, lap0

    def _compute_observables_loss(x_fin: jax.Array) -> tuple[jax.Array, dict[str, jax.Array]]:
        # 2D projected Si-C3 & Si-C4 bond lengths
        d_xy = jnp.sqrt(jnp.sum((x_fin[:, :, :2] - x_fin[:, 0:1, :2]) ** 2, axis=-1) + 1e-16)
        # Mask out non-1st-shell bonds
        d_fs = jnp.where(fs, d_xy, 0.0)
        n_fs = jnp.maximum(jnp.sum(fs, axis=1), 1.0)
        mean_per_site_c3 = jnp.sum(d_fs, axis=1) / n_fs

        # Compute global mean and std across Si-C3 bonds
        w_c3 = fs & is_c3[:, None]
        n_b3 = jnp.maximum(jnp.sum(w_c3), 1.0)
        m3 = jnp.sum(jnp.where(w_c3, d_xy, 0.0)) / n_b3
        v3 = jnp.sum(jnp.where(w_c3, (d_xy - m3) ** 2, 0.0)) / n_b3
        s3 = jnp.sqrt(v3 + 1e-8)

        w_c4 = fs & is_c4[:, None]
        n_b4 = jnp.maximum(jnp.sum(w_c4), 1.0)
        m4 = jnp.sum(jnp.where(w_c4, d_xy, 0.0)) / n_b4
        v4 = jnp.sum(jnp.where(w_c4, (d_xy - m4) ** 2, 0.0)) / n_b4
        s4 = jnp.sqrt(v4 + 1e-8)

        # Smooth 6-bin g(r) histogram matching on Si-C3 & Si-C4
        ker_c3 = jnp.exp(-0.5 * ((d_xy[:, :, None] - bins_c3[None, None, :]) / 0.065) ** 2)
        g_c3 = jnp.sum(jnp.where(w_c3[:, :, None], ker_c3, 0.0), axis=(0, 1)) / n_b3
        g_c3 = g_c3 / jnp.maximum(jnp.sum(g_c3), 1e-8)

        ker_c4 = jnp.exp(-0.5 * ((d_xy[:, :, None] - bins_c4[None, None, :]) / 0.065) ** 2)
        g_c4 = jnp.sum(jnp.where(w_c4[:, :, None], ker_c4, 0.0), axis=(0, 1)) / n_b4
        g_c4 = g_c4 / jnp.maximum(jnp.sum(g_c4), 1e-8)

        # C-C near Si-C4 co-adaptation bonds
        p_i_xy = jnp.take_along_axis(x_fin[:, :, :2], cc_pi[:, :, None], axis=1)
        p_j_xy = jnp.take_along_axis(x_fin[:, :, :2], cc_pj[:, :, None], axis=1)
        d_cc_ns = jnp.sqrt(jnp.sum((p_i_xy - p_j_xy) ** 2, axis=-1) + 1e-16)
        cc_pm_c4 = cc_pm & is_c4[:, None]
        n_cc4 = jnp.maximum(jnp.sum(cc_pm_c4), 1.0)
        mcc_c4 = jnp.sum(jnp.where(cc_pm_c4, d_cc_ns, 0.0)) / n_cc4

        # 2D C-Si-C angles on Si-C3
        vecs_2d = x_fin[:, :, :2] - x_fin[:, 0:1, :2]
        u_2d = vecs_2d / jnp.maximum(d_xy[:, :, None], 1e-8)
        cos_2d = jnp.einsum("ajd,akd->ajk", u_2d, u_2d)
        not_same = ~jnp.eye(pos0.shape[1], dtype=bool)[None, :, :]
        w_ang = is_c3[:, None, None] & fs[:, :, None] & fs[:, None, :] & not_same
        ang_deg = jnp.degrees(jnp.arccos(jnp.clip(cos_2d, -0.9999, 0.9999)))
        m_ang = jnp.sum(jnp.where(w_ang, ang_deg, 0.0)) / jnp.maximum(jnp.sum(w_ang), 1.0)

        l_c3 = (m3 - targs["c3_mean_A"]) ** 2 + 0.04 * (s3 - targs["c3_std_A"]) ** 2 + 0.04 * jnp.mean((g_c3 - g_c3_targ) ** 2)
        l_c4 = (m4 - c4_targ_A) ** 2 + 0.04 * (s4 - targs["c4_std_A"]) ** 2 + 0.04 * jnp.mean((g_c4 - g_c4_targ) ** 2)
        l_cc = (mcc_c4 - cc_c4_targ_A) ** 2
        l_ang = ((m_ang - targs["ang_c3_mean_deg"]) / 15.0) ** 2
        del mean_per_site_c3
        return 0.6 * l_c3 + 2.0 * l_c4 + w_cc_c4 * l_cc + 0.25 * l_ang, {
            "m3": m3,
            "m4": m4,
            "mcc": mcc_c4,
            "m_ang": m_ang,
        }

    c9_e_ea = jnp.asarray(c9_bank["e_ea"], dtype=jnp.float64)
    c9_phi = jnp.asarray(c9_bank["phi"], dtype=jnp.float64)

    def _c9_loss(p: ErhartAlbeResidualParams) -> jax.Array:
        e = c9_e_ea + c9_phi @ p.theta
        l_flat = jax.nn.relu(0.30 - (e[1] - e[0])) ** 2 + jax.nn.relu((e[1] - e[0]) - 2.00) ** 2
        l_over = jax.nn.relu(0.25 - (e[2] - e[0])) ** 2
        l_walls = jax.nn.relu(2.50 - (e[3] - e[0])) ** 2 + jax.nn.relu(1.40 - (e[4] - e[0])) ** 2
        l_c4 = jax.nn.relu(0.25 - (e[7] - e[5])) ** 2
        l_c2_edge = (
            ((e[10] - e[9]) - (c9_e_ea[10] - c9_e_ea[9])) ** 2
            + jax.nn.relu(0.15 - (e[9] - e[8])) ** 2
            + jax.nn.relu(0.10 - (e[10] - e[8])) ** 2
        )
        l_sisi = (
            ((e[13] - e[12]) - (c9_e_ea[13] - c9_e_ea[12])) ** 2
            + jax.nn.relu(0.15 - (e[12] - e[11])) ** 2
            + jax.nn.relu(0.10 - (e[13] - e[11])) ** 2
        )
        return l_flat + l_over + l_walls + l_c4 + 0.5 * l_c2_edge + 0.5 * l_sisi

    def _aux_losses(p: ErhartAlbeResidualParams, x_fin: jax.Array, e0: jax.Array, e_fin: jax.Array, f_fin: jax.Array, lap0: jax.Array) -> dict[str, jax.Array]:
        l_c2 = compute_prior_replay_loss(p, prior_ds) if config.use_c2_prior else jnp.array(0.0)
        l_c6 = (jnp.mean(e_fin - e0) / 10.0) ** 2 if config.use_c6_energy_drift else jnp.array(0.0)

        if config.use_c8_virial_tconf:
            # Si-C3-only configurational temperature equipartition (avoids 0.035 A Si-C4 noise spike)
            f0_sq = jnp.sum(f_fin[:, 0, :] ** 2, axis=-1)
            mean_f0_sq = jnp.sum(jnp.where(is_c3, f0_sq, 0.0)) / n_c3
            mean_lap0 = jnp.sum(jnp.where(is_c3, lap0, 0.0)) / n_c3
            l_tconf = ((mean_f0_sq - kbt * mean_lap0) / 6.0) ** 2

            # C8 unbiased delta-curvature Eshelby stiffness anchor at observed 3D r0 (EA Z=3 k_ref=22.55)
            z3_san = float(subvols.get("sanitization_report", {}).get("z_sic3_mean_A", 0.54))
            r3_eq_obs = float(np.sqrt(targs["c3_mean_A"] ** 2 + z3_san ** 2))
            du3_1d = fc_1d * (b_base_1d @ p.theta[PARAM_GROUPS["sic_base"]])
            dk3_1d = (du3_1d[2:] - 2.0 * du3_1d[1:-1] + du3_1d[:-2]) / (dr_1d ** 2)
            w_e3 = jnp.exp(-0.5 * ((r_mid_1d - r3_eq_obs) / 0.06) ** 2)
            w_e3 /= jnp.sum(w_e3)
            k3_eff_1d = 22.55 + jnp.sum(w_e3 * dk3_1d)
            l_mech = ((k3_eff_1d - esh_k_c3) / 10.0) ** 2
            l_vir = jnp.array(0.0)
        else:
            l_vir = jnp.array(0.0)
            l_tconf = jnp.array(0.0)
            l_mech = jnp.array(0.0)

        l_c9 = _c9_loss(p) if config.use_c9_sink_defense else jnp.array(0.0)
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
            g = p.theta[sl]
            smooth = smooth + jnp.sum((g[1:] - g[:-1]) ** 2)
        l_reg = jnp.sum(hier_w * (p.theta ** 2)) + 3.0 * smooth
        return {
            "l_c2": l_c2,
            "l_c6": l_c6,
            "l_vir": l_vir,
            "l_tconf": l_tconf,
            "l_mech": l_mech,
            "l_c9": l_c9,
            "l_reg": l_reg,
        }

    def _build_bptt_step_fn(horizon_k: int, w_stat_scale: float = 1.0):
        def loss_fn(theta_vec: jax.Array, step_key: jax.Array):
            p = ErhartAlbeResidualParams(theta=theta_vec)
            keys = jax.random.split(step_key, m_batch * horizon_k).reshape((m_batch, horizon_k, 2))
            x_fin, _, e0, e_fin, f_fin, lap0 = jax.vmap(_rollout_one, in_axes=(0, 0, 0, 0, 0, 0, 0, None))(
                pos0, sp, ni, nm, am, rim, keys, p
            )
            l_stat, obs_m = _compute_observables_loss(x_fin)
            aux = _aux_losses(p, x_fin, e0, e_fin, f_fin, lap0)
            tot = (
                w_stat_scale * config.w_stat * l_stat
                + config.w_c2 * aux["l_c2"]
                + config.w_c6 * aux["l_c6"]
                + config.w_c8_virial * aux["l_vir"]
                + config.w_c8_tconf * aux["l_tconf"]
                + config.w_c8_mech * aux["l_mech"]
                + config.w_c9 * aux["l_c9"]
                + config.l2_reg * aux["l_reg"]
            )
            metrics = {"l_stat": l_stat, **aux, **obs_m}
            return tot, metrics

        return jax.jit(jax.value_and_grad(loss_fn, has_aux=True))

    # Girsanov reference trajectory generator & reweighted loss
    def _gen_girsanov_ref(theta_vec: jax.Array, step_key: jax.Array, horizon_k: int):
        p = ErhartAlbeResidualParams(theta=theta_vec)
        keys = jax.random.split(step_key, m_batch * horizon_k).reshape((m_batch, horizon_k, 2))
        x_fin, x_hist, _, _, _, _ = jax.vmap(_rollout_one, in_axes=(0, 0, 0, 0, 0, 0, 0, None))(
            pos0, sp, ni, nm, am, rim, keys, p
        )
        # Compute reference forces at each step x_hist: (M, K, N, 3)
        def _f_hist(xh, s, idx, msk, act, bnd):
            return jax.vmap(lambda x: -25.0 * jnp.tanh(jax.grad(_subvol_energy_pinned)(x, xh[0], s, idx, msk, act, bnd, p) / 25.0))(xh)

        f_ref = jax.vmap(_f_hist)(x_hist, sp, ni, nm, am, rim)
        # Reconstruct dx = x_{t+1} - x_t - mob * f_ref
        x_next = jnp.concatenate([x_hist[:, 1:, :, :], x_fin[:, None, :, :]], axis=1)
        noise_disp = x_next - x_hist - mob * f_ref
        return x_hist, x_fin, f_ref, noise_disp

    gen_girsanov_jit = jax.jit(_gen_girsanov_ref, static_argnums=(2,))

    def _build_girsanov_step_fn(horizon_k: int):
        def loss_fn(theta_vec: jax.Array, x_hist: jax.Array, x_fin: jax.Array, f_ref: jax.Array, noise_disp: jax.Array):
            p = ErhartAlbeResidualParams(theta=theta_vec)

            def _log_w_one(xh, fr, nd, x0_r, s, idx, msk, act, bnd):
                def _f_step(x):
                    g = jax.grad(_subvol_energy_pinned)(x, x0_r, s, idx, msk, act, bnd, p)
                    return -25.0 * jnp.tanh(g / 25.0) * act[:, None]

                f_th = jax.vmap(_f_step)(xh)
                df = f_th - fr
                inv_var = 1.0 / max(sig_noise ** 2, 1e-10)
                lw = jnp.sum(mob * inv_var * df * nd - 0.5 * (mob ** 2) * inv_var * (df ** 2))
                return jnp.clip(lw, -15.0, 15.0)

            log_w = jax.vmap(_log_w_one)(x_hist, f_ref, noise_disp, pos0, sp, ni, nm, am, rim)
            w_norm = jax.nn.softmax(log_w)
            ess_over_m = 1.0 / (m_batch * jnp.sum(w_norm ** 2))

            # Reweighted observable expectations on detached x_fin
            d_xy = jnp.sqrt(jnp.sum((x_fin[:, :, :2] - x_fin[:, 0:1, :2]) ** 2, axis=-1) + 1e-16)
            d_fs_m = jnp.sum(jnp.where(fs, d_xy, 0.0), axis=1) / jnp.maximum(jnp.sum(fs, axis=1), 1.0)
            w3 = w_norm * is_c3.astype(jnp.float64)
            w3 = w3 / jnp.maximum(jnp.sum(w3), 1e-12)
            w4 = w_norm * is_c4.astype(jnp.float64)
            w4 = w4 / jnp.maximum(jnp.sum(w4), 1e-12)
            m3_rw = jnp.sum(w3 * d_fs_m)
            m4_rw = jnp.sum(w4 * d_fs_m)

            # Also include static aux terms at x_fin evaluated under p
            def _eval_end(xf, x0_r, s, idx, msk, act, bnd):
                e0 = _subvol_energy_pinned(x0_r, x0_r, s, idx, msk, act, bnd, p)
                ef = _subvol_energy_pinned(xf, x0_r, s, idx, msk, act, bnd, p)
                gf = jax.grad(_subvol_energy_pinned)(xf, x0_r, s, idx, msk, act, bnd, p)
                ff = -gf * act[:, None]
                lp = _center_laplacian(xf, x0_r, s, idx, msk, act, bnd, p)
                return e0, ef, ff, lp

            e0, e_fin, f_fin, lap0 = jax.vmap(_eval_end)(x_fin, pos0, sp, ni, nm, am, rim)
            l_stat = 0.6 * (m3_rw - targs["c3_mean_A"]) ** 2 + 2.0 * (m4_rw - c4_targ_A) ** 2
            aux = _aux_losses(p, x_fin, e0, e_fin, f_fin, lap0)
            tot = (
                config.w_stat * l_stat
                + config.w_c2 * aux["l_c2"]
                + config.w_c6 * aux["l_c6"]
                + config.w_c8_virial * aux["l_vir"]
                + config.w_c8_tconf * aux["l_tconf"]
                + config.w_c8_mech * aux["l_mech"]
                + config.w_c9 * aux["l_c9"]
                + config.l2_reg * aux["l_reg"]
            )
            return tot, {"l_stat": l_stat, "ess_over_m": ess_over_m, **aux, "m3": m3_rw, "m4": m4_rw}

        return jax.jit(jax.value_and_grad(loss_fn, has_aux=True))

    # Build stage schedules: (stage_name, horizon_K, n_steps, lr, use_girsanov, w_stat_scale)
    if config.estimator_mode == "bptt_1step":
        stages = [("A_1step", 1, config.stage_a_steps + config.stage_b_steps, config.lr_stage_a, False, 1.0)]
    elif config.estimator_mode == "bptt_kstep":
        stages = [
            ("A_1step", 1, config.stage_a_steps, config.lr_stage_a, False, 0.25),
            ("B_kstep", config.horizon_K, config.stage_b_steps, config.lr_stage_b, False, 1.0),
        ]
    elif config.estimator_mode == "girsanov_kstep":
        stages = [
            ("A_1step", 1, config.stage_a_steps, config.lr_stage_a, False, 0.25),
            ("B_girsanov", config.horizon_K, config.stage_b_steps, config.lr_stage_b, True, 1.0),
        ]
    else:
        raise ValueError(f"Unknown estimator_mode: {config.estimator_mode}")

    theta = jnp.zeros((N_RESIDUAL_PARAMS,), dtype=jnp.float64)
    key = jax.random.PRNGKey(config.seed)

    history: list[dict[str, Any]] = []
    sim_steps_cum = 0
    ef_evals_cum = 0
    global_step = 0
    grad_norms_window: list[np.ndarray] = []

    ref_cache = None
    metrics_prev_ess = 1.0

    for st_name, hk, n_steps, lr, use_girsanov, w_sc in stages:
        sched = optax.cosine_decay_schedule(init_value=lr, decay_steps=max(n_steps, 1), alpha=0.15)
        opt = optax.chain(optax.clip_by_global_norm(config.max_grad_norm), optax.adamw(sched, weight_decay=0.0))
        opt_state = opt.init(theta)

        step_fn = _build_girsanov_step_fn(hk) if use_girsanov else _build_bptt_step_fn(hk, w_sc)

        # Warm compile outside or include honestly? Include compile + run honestly in wall_time_s
        for _ in range(n_steps):
            key, sk = jax.random.split(key)
            if use_girsanov:
                if ref_cache is None or float(metrics_prev_ess) < config.girsanov_ess_refresh:
                    ref_cache = gen_girsanov_jit(theta, sk, hk)
                    sim_steps_cum += m_batch * hk
                    ef_evals_cum += m_batch * hk
                xh, xf, fr, nd = ref_cache
                (loss_v, met), grad = step_fn(theta, xh, xf, fr, nd)
                ef_evals_cum += m_batch * (hk + 1) + len(prior_ds["positions"])
                ess_val = float(met["ess_over_m"])
                metrics_prev_ess = ess_val
            else:
                (loss_v, met), grad = step_fn(theta, sk)
                sim_steps_cum += m_batch * hk
                ef_evals_cum += m_batch * (hk + 2) + len(prior_ds["positions"])
                ess_val = 1.0

            updates, opt_state = opt.update(grad, opt_state, theta)
            theta = optax.apply_updates(theta, updates)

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

            # Fast O(0.1ms) C2 stress drift telemetry inside loop; full 5-property report once at end
            c2_drift = compute_fast_c2_drift_pct(theta, prior_ds)
            if global_step == 0 or (global_step + 1) % 20 == 0 or (global_step == sum(s[2] for s in stages) - 1):
                sc = _estimate_effective_sic_props(ErhartAlbeResidualParams(theta=theta))
            else:
                sc = history[-1]["scalars"]

            history.append(
                {
                    "step": global_step,
                    "stage": st_name,
                    "wall_time_s": float(time.perf_counter() - t_start),
                    "sim_steps_cum": int(sim_steps_cum),
                    "ef_evals_cum": int(ef_evals_cum),
                    "total_loss": float(loss_v),
                    "l_main": float(met["l_stat"]),
                    "l_c2": float(met["l_c2"]),
                    "l_c6": float(met["l_c6"]),
                    "l_c8_vir": float(met["l_vir"]),
                    "l_c8_tconf": float(met["l_tconf"]),
                    "l_c8_mech": float(met["l_mech"]),
                    "l_c9": float(met["l_c9"]),
                    "grad_norm": g_norm,
                    "grad_snr": g_snr,
                    "ess_over_m": ess_val,
                    "c2_elastic_drift_pct": c2_drift,
                    "scalars": sc,
                    "theta": [round(float(x), 5) for x in np.asarray(theta, dtype=np.float64)],
                    "theta_norm": float(jnp.linalg.norm(theta)),
                }
            )
            global_step += 1

        # Reset ref_cache when switching stage
        ref_cache = None
        metrics_prev_ess = 1.0

    final_params = ErhartAlbeResidualParams(theta=theta)
    final_ret = compute_property_retention_report(final_params, ref_report=ref_retention, include_ood1=True)
    total_time = float(time.perf_counter() - t_start)

    return {
        "method": "NES-DiffTRe",
        "config": asdict(config),
        "params": final_params,
        "theta": np.asarray(theta, dtype=np.float64),
        "wall_time_s": total_time,
        "sim_steps_cum": int(sim_steps_cum),
        "ef_evals_cum": int(ef_evals_cum),
        "history": history,
        "retention_report": final_ret,
        "effective_curves": extract_effective_curves(final_params),
        "targets": {k: v for k, v in targs.items() if not isinstance(v, np.ndarray)},
    }
