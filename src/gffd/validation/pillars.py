"""Phase 4 4-Pillar validation & out-of-domain (OOD) generalization suite."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import ks_2samp, wasserstein_distance

from gffd.compute import GRAPHENE_CC_A, KB_EV_PER_K, init_jax
from gffd.digital_twin import (
    DigitalTwinParams,
    build_candidate_neighbors,
    compute_3d_energy_nbr,
)
from gffd.methods.base import extract_first_shell_distances, morse_f, morse_u
from gffd.tersoff_ea import (
    compute_erhart_albe_energy,
    compute_erhart_albe_sic_curves,
    relax_erhart_albe,
)

# Published DFT & experimental literature references (Zhou 2012 PRL, Ramasse 2013 NanoLett, Susi 2014 PRL)
DFT_LITERATURE_REFS: dict[str, Any] = {
    "sic3_r0_3d_range_A": [1.72, 1.80],
    "sic3_z_range_A": [0.50, 0.65],
    "sic3_r0_2d_proj_range_A": [1.61, 1.69],
    "sic3_k_range_eV_A2": [10.0, 22.0],
    "sic3_de_range_eV": [3.0, 4.2],
    "sic4_r0_range_A": [1.72, 1.95],
    "sic4_z_max_A": 0.08,
    "umbrella_inversion_barrier_range_eV": [0.10, 0.55],
    "si_c_bond_inversion_beam_barrier_eV": [2.4, 3.8],
}


def make_candidate_params(rec: dict[str, Any], label: str | None = None) -> dict[str, Any]:
    """Convert a Phase 3/4 summary record into a calibrated 3D/2D DigitalTwinParams model."""
    r0 = float(rec["r0_sic_A"])
    de = float(rec["de_sic_eV"])
    k = float(rec["k_sic_eV_A2"])
    alpha = float(np.sqrt(max(k, 1.0) / (2.0 * max(de, 0.5))))
    z_target = float(rec.get("buckling_z_A") or 0.0) if rec.get("is_3d_deprojected") else 0.0
    mb = rec.get("manybody_params") or rec.get("extras", {}).get("manybody_params") or {}

    if "si_cos0" in mb:
        si_cos0 = float(mb["si_cos0"])
    elif z_target > 0.05:
        sin_ratio = min(z_target / max(r0, 1.4), 0.58)
        si_cos0 = float(np.clip(-0.62 + 1.50 * (sin_ratio ** 2), -0.44, -0.18))
    else:
        si_cos0 = -0.50

    params = DigitalTwinParams(
        sic_r0=r0,
        sic_de=de,
        sic_alpha=alpha,
        si_lambda=float(mb.get("si_lambda", 2.00)),
        si_cos0=si_cos0,
        sic_gamma_bo=float(mb.get("sic_gamma_bo", 0.0)),
        si_c4_angular_scale=float(mb.get("si_c4_angular_scale", 1.0)),
        sisi_r0=float(mb.get("sisi_r0", 2.350)),
        sic_r_on=max(r0 + 0.35, 2.05),
        sic_r_off=max(r0 + 0.72, 2.45),
    )
    return {
        "label": label or f"{rec['track_id']}_{rec['variant']}",
        "track_id": rec["track_id"],
        "variant": rec["variant"],
        "is_3d": bool(rec.get("is_3d_deprojected")),
        "z_target_A": z_target,
        "params": params,
        "r0_sic_A": r0,
        "k_sic_eV_A2": k,
        "de_sic_eV": de,
        "alpha_Ainv": alpha,
        "manybody_params": dict(mb),
    }


def _relax_and_md_patch(
    pos0: np.ndarray,
    sp: np.ndarray,
    is_pin: np.ndarray,
    params: DigitalTwinParams,
    kbt_eV: float,
    n_relax: int = 350,
    n_eq: int = 400,
    n_prod: int = 600,
    sample_every: int = 10,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Relax a 3D patch and run Langevin MD via JAX lax.scan, returning (pos_rel, traj_prod)."""
    init_jax()
    pos0_j = jnp.asarray(pos0, dtype=jnp.float64)
    sp_j = jnp.asarray(sp, dtype=jnp.int32)
    pin_w = jnp.asarray(is_pin[:, None], dtype=jnp.float64)
    ni, nm = build_candidate_neighbors(pos0, r_skin=3.2)
    ni_j, nm_j = jnp.asarray(ni, dtype=jnp.int32), jnp.asarray(nm, dtype=bool)

    def tot_e(xyz: jax.Array) -> jax.Array:
        return compute_3d_energy_nbr(xyz, sp_j, ni_j, nm_j, params) + 0.5 * 5.0 * jnp.sum(
            pin_w * (xyz - pos0_j) ** 2
        )

    grad_fn = jax.jit(jax.grad(tot_e))

    @jax.jit
    def run_sim(key: jax.Array, kbt_j: jax.Array):
        def rel_step(x: jax.Array, _: None):
            return x + jnp.clip(-0.008 * grad_fn(x), -0.04, 0.04), None

        pos_rel, _ = jax.lax.scan(rel_step, pos0_j, None, length=n_relax)

        mob = 0.004
        sig = jnp.sqrt(2.0 * jnp.maximum(kbt_j, 1e-6) * mob)

        def md_step(x: jax.Array, k_i: jax.Array):
            f = -jnp.clip(grad_fn(x), -25.0, 25.0)
            eps = jax.random.normal(k_i, shape=x.shape, dtype=jnp.float64)
            x_next = x + mob * f + sig * eps
            return x_next, x_next

        keys = jax.random.split(key, n_eq + n_prod)
        pos_eq, _ = jax.lax.scan(md_step, pos_rel, keys[:n_eq])
        _, traj = jax.lax.scan(md_step, pos_eq, keys[n_eq:])
        return pos_rel, traj[::sample_every]

    pos_rel_j, traj_j = run_sim(jax.random.PRNGKey(seed), jnp.array(kbt_eV, dtype=jnp.float64))
    return np.asarray(pos_rel_j, dtype=np.float64).copy(), np.asarray(traj_j, dtype=np.float64).copy()


def _build_graphene_defect_patch(
    kind: str = "sic3_sic4",
    a: float = GRAPHENE_CC_A,
    radius_A: float = 8.6,
) -> dict[str, Any]:
    """Construct clean 3D graphene patches for validation and OOD defect tests."""
    a1 = np.array([np.sqrt(3.0) * a, 0.0, 0.0])
    a2 = np.array([0.5 * np.sqrt(3.0) * a, 1.5 * a, 0.0])
    pts = [ix * a1 + iy * a2 + np.array([0.0, b, 0.0]) for ix in range(7) for iy in range(7) for b in (0.0, a)]
    pos = np.array(pts, dtype=np.float64)
    pos -= pos.mean(axis=0)
    r_c = np.linalg.norm(pos[:, :2], axis=1)
    pos = pos[r_c <= radius_A]
    sp = np.zeros(len(pos), dtype=np.int32)
    is_pin = np.linalg.norm(pos[:, :2], axis=1) > (radius_A - 1.4)

    def _nearest(tx: float, ty: float, excl: tuple[int, ...] = ()) -> int:
        cands = [i for i in range(len(pos)) if not is_pin[i] and i not in excl]
        return cands[int(np.argmin([np.hypot(pos[i, 0] - tx, pos[i, 1] - ty) for i in cands]))]

    keep = np.ones(len(pos), dtype=bool)
    if kind in ("sic3_sic4", "sic3_only"):
        si3 = _nearest(-2.4 if kind == "sic3_sic4" else 0.0, -0.6 if kind == "sic3_sic4" else 0.0)
        sp[si3] = 1
        pos[si3, 2] = 0.58
        if kind == "sic3_sic4":
            c4a = _nearest(2.8, 0.5, excl=(si3,))
            d_a = np.linalg.norm(pos[:, :2] - pos[c4a, :2], axis=1)
            c4b = int(np.where((d_a > 0.5) & (d_a < 1.65) & (~is_pin))[0][0])
            mid = 0.5 * (pos[c4a] + pos[c4b])
            pos[c4a] = mid
            sp[c4a] = 1
            d_mid = np.linalg.norm(pos[:, :2] - mid[:2], axis=1)
            for nb in np.where((d_mid > 1.0) & (d_mid < 2.2))[0]:
                if nb not in (c4a, c4b):
                    pos[nb, :2] = mid[:2] + 0.88 * (pos[nb, :2] - mid[:2])
            keep[c4b] = False
    elif kind == "sic4_only":
        c4a = _nearest(0.0, 0.0)
        d_a = np.linalg.norm(pos[:, :2] - pos[c4a, :2], axis=1)
        c4b = int(np.where((d_a > 0.5) & (d_a < 1.65) & (~is_pin))[0][0])
        mid = 0.5 * (pos[c4a] + pos[c4b])
        pos[c4a] = mid
        sp[c4a] = 1
        d_mid = np.linalg.norm(pos[:, :2] - mid[:2], axis=1)
        for nb in np.where((d_mid > 1.0) & (d_mid < 2.2))[0]:
            if nb not in (c4a, c4b):
                pos[nb, :2] = mid[:2] + 0.88 * (pos[nb, :2] - mid[:2])
        keep[c4b] = False
    elif kind == "sic2_edge":
        # Carve small inner vacancy leaving a 2-coordinated Si_C2 edge bridge
        si = _nearest(0.0, 0.0)
        sp[si] = 1
        pos[si, 2] = 0.35
        d_si = np.linalg.norm(pos[:, :2] - pos[si, :2], axis=1)
        nbrs = np.where((d_si > 0.5) & (d_si < 1.65))[0]
        if len(nbrs) >= 1:
            keep[nbrs[0]] = False
            # Also remove one second-shell neighbor behind nbrs[0] to keep clean edge pocket
            d_n = np.linalg.norm(pos[:, :2] - pos[nbrs[0], :2], axis=1)
            second = [int(i) for i in np.where((d_n > 0.5) & (d_n < 1.65))[0] if i != si and not is_pin[i]]
            if second:
                keep[second[0]] = False
    elif kind == "sisi_dimer":
        # Adjacent substitutional Si-Si dimer
        s1 = _nearest(-0.6, 0.0)
        d1 = np.linalg.norm(pos[:, :2] - pos[s1, :2], axis=1)
        s2 = int(np.where((d1 > 0.5) & (d1 < 1.65) & (~is_pin))[0][0])
        sp[s1] = 1
        sp[s2] = 1
        pos[s1, 2] = 0.52
        pos[s2, 2] = -0.52

    pos = pos[keep]
    sp = sp[keep]
    is_pin = is_pin[keep]
    return {"pos0": pos, "species": sp, "is_pinned": is_pin}


# ==============================================================================
# PILLAR 1: Digital Twin Sub-Motif & Projection Ablation
# ==============================================================================
def run_pillar1_twin_ablation(
    twin_records: list[dict[str, Any]],
    dt_val: dict[int, dict[str, np.ndarray]],
    truth_dict: dict[str, Any],
    truth_curves: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Audit sub-motif (Si-C3 vs Si-C4) errors & 3D->2D vs unprojected errors on Digital Twin."""
    d_c3 = extract_first_shell_distances(dt_val, si_motifs_filter=(10,))["sic"]
    d_c4 = extract_first_shell_distances(dt_val, si_motifs_filter=(11,))["sic"]
    d_cc = extract_first_shell_distances(dt_val)["cc"]

    r0_3d_true = float(truth_dict["params"]["sic_r0"])
    k_true = float(truth_dict["params"]["sic_k_eV_A2"])
    rows = []
    for rec in twin_records:
        if rec["variant"] not in ("v1", "v2", "v3", "consensus", "consensus_v3"):
            continue
        r0_m = float(rec["r0_sic_A"])
        w1_all = rec.get("heldout_w1_sic_A")
        w1_unproj = rec.get("extras", {}).get("heldout_w1_unprojected_A")
        rows.append(
            {
                "track_id": rec["track_id"],
                "variant": rec["variant"],
                "is_3d": bool(rec.get("is_3d_deprojected")),
                "r0_err_vs_3d_A": abs(r0_m - r0_3d_true),
                "k_rel_err": abs(float(rec["k_sic_eV_A2"]) - k_true) / k_true,
                "force_rmse_eV_A": rec.get("twin_force_rmse_eV_A"),
                "w1_projected_A": w1_all,
                "w1_unprojected_A": w1_unproj,
            }
        )

    return {
        "n_val_c3_bonds": len(d_c3),
        "n_val_c4_bonds": len(d_c4),
        "n_val_cc_bonds": len(d_cc),
        "val_c3_2d_median_A": float(np.median(d_c3)) if len(d_c3) else None,
        "val_c4_2d_median_A": float(np.median(d_c4)) if len(d_c4) else None,
        "truth_r0_3d_A": r0_3d_true,
        "truth_k_eV_A2": k_true,
        "rows": rows,
    }


# ==============================================================================
# PILLAR 2: Forward 3D Langevin MD vs Held-Out STEM Frames (35..49)
# ==============================================================================
def _extract_stem_observables(frames: dict[int, dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """Extract 2D radial & angular observables from frames for direct MD vs STEM comparison."""
    d_c3, d_c4, d_cc, ang_c3 = [], [], [], []
    for fidx in sorted(frames.keys()):
        rec = frames[fidx]
        pos, sp, mids = rec["pos_A"], rec["species"], rec["motif_id"]
        c_pos = pos[sp == 0]
        if len(c_pos) < 5:
            continue
        tc = cKDTree(c_pos)
        for ci in np.where((sp == 0) & (mids == 1))[0]:
            nb = tc.query_ball_point(pos[ci], r=1.80)
            dd = np.linalg.norm(c_pos[nb] - pos[ci][None, :], axis=1)
            dd = dd[(dd > 0.9) & (dd < 1.80)]
            d_cc.extend(dd.tolist())
        for si in np.where((sp == 1) & (mids == 10))[0]:
            nb = tc.query_ball_point(pos[si], r=2.15)
            vecs = c_pos[nb] - pos[si][None, :]
            dd = np.linalg.norm(vecs, axis=1)
            valid = dd > 0.7
            vecs = vecs[valid]
            dd = dd[valid]
            d_c3.extend(dd.tolist())
            if len(vecs) >= 2:
                uv = vecs / dd[:, None]
                for i in range(len(uv)):
                    for j in range(i + 1, len(uv)):
                        ang_c3.append(float(np.degrees(np.arccos(np.clip(np.dot(uv[i], uv[j]), -1.0, 1.0)))))
        for si in np.where((sp == 1) & (mids == 11))[0]:
            nb = tc.query_ball_point(pos[si], r=2.15)
            dd = np.linalg.norm(c_pos[nb] - pos[si][None, :], axis=1)
            d_c4.extend(dd[dd > 0.7].tolist())
    return {
        "c3_bonds_2d_A": np.asarray(d_c3, dtype=np.float64),
        "c4_bonds_2d_A": np.asarray(d_c4, dtype=np.float64),
        "cc_near_si_A": np.asarray(d_cc, dtype=np.float64),
        "ang_c3_2d_deg": np.asarray(ang_c3, dtype=np.float64),
    }


def _extract_md_observables(
    traj: np.ndarray,
    sp: np.ndarray,
    si3_bonds: list[tuple[int, int]],
    si4_bonds: list[tuple[int, int]],
    cc_ns_bonds: list[tuple[int, int]],
    si3_triplets: list[list[int]],
    sigma_loc_A: float,
    seed: int = 42,
) -> dict[str, Any]:
    """Project 3D MD trajectory to 2D STEM coordinates with sigma_loc and compute structural distributions."""
    rng = np.random.default_rng(seed)
    xy = traj[:, :, :2] + rng.normal(0.0, sigma_loc_A, size=traj[:, :, :2].shape)

    def _pair_d(pairs):
        if not pairs:
            return np.array([], dtype=np.float64)
        idx = np.asarray(pairs, dtype=np.int32)
        return np.linalg.norm(xy[:, idx[:, 0], :] - xy[:, idx[:, 1], :], axis=-1).ravel()

    d_c3 = _pair_d(si3_bonds)
    d_c4 = _pair_d(si4_bonds)
    d_cc = _pair_d(cc_ns_bonds)

    # 3D z buckling from unnoised 3D trajectory
    if si3_bonds:
        idx3 = np.asarray(si3_bonds, dtype=np.int32)
        z_mean = float(np.mean(np.abs(traj[:, idx3[:, 0], 2] - traj[:, idx3[:, 1], 2])))
        d_c3_3d = float(np.mean(np.linalg.norm(traj[:, idx3[:, 0], :] - traj[:, idx3[:, 1], :], axis=-1)))
    else:
        z_mean, d_c3_3d = 0.0, 0.0

    ang_list = []
    for si, c1, c2, c3 in si3_triplets:
        v = [xy[:, ci, :] - xy[:, si, :] for ci in (c1, c2, c3)]
        u = [vi / np.maximum(np.linalg.norm(vi, axis=-1, keepdims=True), 1e-12) for vi in v]
        for a, b in ((0, 1), (1, 2), (2, 0)):
            ang_list.append(np.degrees(np.arccos(np.clip(np.sum(u[a] * u[b], axis=-1), -1.0, 1.0))))
    ang_arr = np.concatenate(ang_list) if ang_list else np.array([], dtype=np.float64)

    return {
        "c3_bonds_2d_A": d_c3,
        "c4_bonds_2d_A": d_c4,
        "cc_near_si_A": d_cc,
        "ang_c3_2d_deg": ang_arr,
        "z_sic3_3d_A": z_mean,
        "d_sic3_3d_A": d_c3_3d,
    }


def run_pillar2_forward_md_heldout(
    candidates: list[dict[str, Any]],
    stem_val: dict[int, dict[str, np.ndarray]],
    kbt_eff_eV: float = 0.1052,
    sigma_loc_A: float = 0.038,
) -> dict[str, Any]:
    """Run forward 3D Langevin MD for each candidate potential & compare to held-out STEM 35..49."""
    obs_stem = _extract_stem_observables(stem_val)
    patch = _build_graphene_defect_patch("sic3_sic4")
    pos0, sp, is_pin = patch["pos0"], patch["species"], patch["is_pinned"]
    d0 = np.linalg.norm(pos0[:, :2][:, None, :] - pos0[:, :2][None, :, :], axis=-1)

    si3_bonds, si4_bonds, cc_ns_bonds, si3_trips = [], [], [], []
    near_si_c = set()
    for si in np.where(sp == 1)[0]:
        nbrs = np.where((sp == 0) & (d0[si] > 0.5) & (d0[si] < 2.2))[0]
        if len(nbrs) == 3:
            si3_trips.append([int(si), int(nbrs[0]), int(nbrs[1]), int(nbrs[2])])
            for nb in nbrs:
                si3_bonds.append((int(si), int(nb)))
                near_si_c.add(int(nb))
        elif len(nbrs) == 4:
            for nb in nbrs:
                si4_bonds.append((int(si), int(nb)))
                near_si_c.add(int(nb))
    for ci in near_si_c:
        for nb in np.where((sp == 0) & (d0[ci] > 0.5) & (d0[ci] < 1.7))[0]:
            cc_ns_bonds.append((int(ci), int(nb)))

    md_distributions: dict[str, dict[str, np.ndarray]] = {}
    summary_rows: list[dict[str, Any]] = []

    for cand in candidates:
        lbl = cand["label"]
        _, traj = _relax_and_md_patch(pos0, sp, is_pin, cand["params"], kbt_eV=kbt_eff_eV)
        md_obs = _extract_md_observables(
            traj, sp, si3_bonds, si4_bonds, cc_ns_bonds, si3_trips, sigma_loc_A=sigma_loc_A
        )
        md_distributions[lbl] = {
            "c3_bonds_2d_A": md_obs["c3_bonds_2d_A"],
            "c4_bonds_2d_A": md_obs["c4_bonds_2d_A"],
            "ang_c3_2d_deg": md_obs["ang_c3_2d_deg"],
        }

        w1_c3 = float(wasserstein_distance(obs_stem["c3_bonds_2d_A"], md_obs["c3_bonds_2d_A"]))
        ks_c3 = float(ks_2samp(obs_stem["c3_bonds_2d_A"], md_obs["c3_bonds_2d_A"]).statistic)
        w1_c4 = float(wasserstein_distance(obs_stem["c4_bonds_2d_A"], md_obs["c4_bonds_2d_A"]))
        w1_ang = float(wasserstein_distance(obs_stem["ang_c3_2d_deg"], md_obs["ang_c3_2d_deg"]))

        summary_rows.append(
            {
                "model": lbl,
                "is_3d": cand["is_3d"],
                "md_c3_2d_med_A": float(np.median(md_obs["c3_bonds_2d_A"])),
                "md_c3_2d_std_A": float(np.std(md_obs["c3_bonds_2d_A"])),
                "md_c4_2d_med_A": float(np.median(md_obs["c4_bonds_2d_A"])),
                "md_ang_c3_med_deg": float(np.median(md_obs["ang_c3_2d_deg"])),
                "md_cc_ns_med_A": float(np.median(md_obs["cc_near_si_A"])),
                "md_z_sic3_A": md_obs["z_sic3_3d_A"],
                "md_d_sic3_3d_A": md_obs["d_sic3_3d_A"],
                "w1_c3_2d_A": w1_c3,
                "ks_c3_2d": ks_c3,
                "w1_c4_2d_A": w1_c4,
                "w1_ang_deg": w1_ang,
            }
        )

    return {
        "stem_heldout": {
            "c3_bonds_2d_A": obs_stem["c3_bonds_2d_A"],
            "c4_bonds_2d_A": obs_stem["c4_bonds_2d_A"],
            "ang_c3_2d_deg": obs_stem["ang_c3_2d_deg"],
            "c3_2d_med_A": float(np.median(obs_stem["c3_bonds_2d_A"])),
            "c3_2d_std_A": float(np.std(obs_stem["c3_bonds_2d_A"])),
            "c4_2d_med_A": float(np.median(obs_stem["c4_bonds_2d_A"])),
            "ang_c3_med_deg": float(np.median(obs_stem["ang_c3_2d_deg"])),
            "cc_ns_med_A": float(np.median(obs_stem["cc_near_si_A"])),
        },
        "md_distributions": md_distributions,
        "rows": summary_rows,
    }


# ==============================================================================
# PILLAR 3: Quantum DFT Literature & Erhart-Albe Tersoff Benchmark
# ==============================================================================
def run_pillar3_quantum_and_tersoff_benchmark(
    candidates: list[dict[str, Any]],
    stem_records: list[dict[str, Any]],
    ea_ref: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compare discovered force curves against Erhart-Albe SiC-II Tersoff & DFT ranges."""
    if ea_ref is None:
        ea_ref = compute_erhart_albe_sic_curves()
    r = ea_ref["r_grid_A"]
    f_ea = ea_ref["f_sic_eV_A"]
    u_ea = ea_ref["u_sic_eV"]
    win = (r >= 1.45) & (r <= 2.40)

    comp_rows = []
    for cand in candidates:
        p: DigitalTwinParams = cand["params"]
        u_c = morse_u(r, p.sic_r0, p.sic_de, p.sic_alpha)
        f_c = morse_f(r, p.sic_r0, p.sic_de, p.sic_alpha)
        f_rmse_ea = float(np.sqrt(np.mean((f_c[win] - f_ea[win]) ** 2)))
        u_rmse_ea = float(np.sqrt(np.mean(((u_c[win] - np.min(u_c)) - (u_ea[win] - np.min(u_ea))) ** 2)))
        in_dft_r0 = DFT_LITERATURE_REFS["sic3_r0_3d_range_A"][0] <= cand["r0_sic_A"] <= DFT_LITERATURE_REFS["sic3_r0_3d_range_A"][1]
        in_dft_k = DFT_LITERATURE_REFS["sic3_k_range_eV_A2"][0] <= cand["k_sic_eV_A2"] <= DFT_LITERATURE_REFS["sic3_k_range_eV_A2"][1]
        in_dft_de = DFT_LITERATURE_REFS["sic3_de_range_eV"][0] <= cand["de_sic_eV"] <= DFT_LITERATURE_REFS["sic3_de_range_eV"][1]
        comp_rows.append(
            {
                "model": cand["label"],
                "r0_A": cand["r0_sic_A"],
                "k_eV_A2": cand["k_sic_eV_A2"],
                "de_eV": cand["de_sic_eV"],
                "z_A": cand["z_target_A"],
                "f_rmse_vs_ea_eV_A": f_rmse_ea,
                "u_rmse_vs_ea_eV": u_rmse_ea,
                "within_dft_r0": bool(in_dft_r0),
                "within_dft_k": bool(in_dft_k),
                "within_dft_de": bool(in_dft_de),
            }
        )

    # Extract Track F v3 MSM motif free energies & Kramers barriers for DFT beam-barrier check
    track_f_msm = {}
    for rec in stem_records:
        if rec["track_id"] == "track_F" and rec["variant"] == "v3":
            track_f_msm = rec.get("extras", {}).get("msm", {})
            break

    return {
        "erhart_albe_ref": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in ea_ref.items()},
        "dft_refs": DFT_LITERATURE_REFS,
        "rows": comp_rows,
        "track_f_v3_msm": track_f_msm,
    }


# ==============================================================================
# PILLAR 4: Out-of-Domain (OOD) Generalization Stress Tests
# ==============================================================================
def _ood1_uniaxial_tensile_fracture(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    """OOD 1: Stretch relaxed Si-C3 patch 0% -> 24% uniaxial x-strain and measure peak fracture force."""
    init_jax()
    patch = _build_graphene_defect_patch("sic3_only", radius_A=6.2)
    pos0, sp, is_pin = patch["pos0"], patch["species"], patch["is_pinned"]
    si_idx = int(np.where(sp == 1)[0][0])
    d_mat = np.linalg.norm(pos0[:, :2] - pos0[si_idx, :2], axis=1)
    nbrs = np.where((sp == 0) & (d_mat > 0.5) & (d_mat < 1.8))[0]
    # Pick C neighbor aligned closest to +x or -x strain axis
    x_scores = [abs(pos0[j, 0] - pos0[si_idx, 0]) / max(d_mat[j], 1e-6) for j in nbrs]
    tens_c = int(nbrs[int(np.argmax(x_scores))])

    strains = np.linspace(0.0, 0.24, 13)
    curves: dict[str, Any] = {}
    summary: list[dict[str, Any]] = []

    def _run_strain_sweep(use_ea: bool, params: DigitalTwinParams | None):
        pos_cur = pos0.copy()
        ni, nm = build_candidate_neighbors(pos0, r_skin=3.2)
        ni_j, nm_j = jnp.asarray(ni, dtype=jnp.int32), jnp.asarray(nm, dtype=bool)
        sp_j = jnp.asarray(sp, dtype=jnp.int32)
        pin_w = jnp.asarray(is_pin[:, None], dtype=jnp.float64)

        def _tot_ea(x: jax.Array, p_ref_j: jax.Array) -> jax.Array:
            return compute_erhart_albe_energy(x, sp_j) + 0.5 * 25.0 * jnp.sum(pin_w * (x - p_ref_j) ** 2)

        def _tot_cand(x: jax.Array, p_ref_j: jax.Array) -> jax.Array:
            return compute_3d_energy_nbr(x, sp_j, ni_j, nm_j, params) + 0.5 * 25.0 * jnp.sum(
                pin_w * (x - p_ref_j) ** 2
            )

        g_tot_fn = jax.jit(jax.grad(_tot_ea if use_ea else _tot_cand))
        g_phys_fn = jax.jit(
            jax.grad(
                lambda x: compute_erhart_albe_energy(x, sp_j)
                if use_ea
                else compute_3d_energy_nbr(x, sp_j, ni_j, nm_j, params)
            )
        )

        @jax.jit
        def _runner_eq(x_init: jax.Array, p_ref_j: jax.Array):
            x_rel, _ = jax.lax.scan(
                lambda x, _: (x + jnp.clip(-0.008 * g_tot_fn(x, p_ref_j), -0.04, 0.04), None),
                x_init,
                None,
                length=300,
            )
            return x_rel, g_phys_fn(x_rel)

        @jax.jit
        def _runner_strain(x_init: jax.Array, p_ref_j: jax.Array):
            x_rel, _ = jax.lax.scan(
                lambda x, _: (x + jnp.clip(-0.008 * g_tot_fn(x, p_ref_j), -0.04, 0.04), None),
                x_init,
                None,
                length=200,
            )
            return x_rel, g_phys_fn(x_rel)

        def _relax_at(p_start: np.ndarray, p_ref: np.ndarray, use_eq: bool = False) -> tuple[np.ndarray, float]:
            fn = _runner_eq if use_eq else _runner_strain
            x_rel, g_v = fn(jnp.asarray(p_start, dtype=jnp.float64), jnp.asarray(p_ref, dtype=jnp.float64))
            p_rel = np.asarray(x_rel, dtype=np.float64).copy()
            g_val = np.asarray(g_v, dtype=np.float64)
            p_right = is_pin & (p_ref[:, 0] > 0.0)
            f_tens = float(np.sum(np.abs(g_val[p_right, 0])))
            return p_rel, f_tens

        # First relax at 0% strain cleanly
        pos_cur, _ = _relax_at(pos_cur, pos0, use_eq=True)
        f_list, b_list = [], []
        for eps in strains:
            p_ref = pos0.copy()
            p_ref[:, 0] *= 1.0 + eps
            p_in = pos_cur.copy()
            p_in[is_pin, 0] = p_ref[is_pin, 0]
            pos_cur, f_t = _relax_at(p_in, p_ref, use_eq=False)
            b_len = float(np.linalg.norm(pos_cur[tens_c] - pos_cur[si_idx]))
            # Normalize total boundary force per active chain across 4 parallel hexagons (~4 chains)
            f_list.append(float(f_t / 4.0))
            b_list.append(b_len)
        return np.asarray(f_list), np.asarray(b_list)

    f_ea, b_ea = _run_strain_sweep(True, None)
    curves["erhart_albe"] = {"strain": strains.tolist(), "force_eV_A": f_ea.tolist(), "bond_len_A": b_ea.tolist()}
    pk_ea = int(np.argmax(f_ea))
    summary.append(
        {
            "model": "erhart_albe",
            "peak_tensile_force_eV_A": float(f_ea[pk_ea]),
            "critical_strain": float(strains[pk_ea]),
            "max_bond_len_A": float(np.max(b_ea)),
        }
    )

    for cand in candidates:
        f_c, b_c = _run_strain_sweep(False, cand["params"])
        curves[cand["label"]] = {"strain": strains.tolist(), "force_eV_A": f_c.tolist(), "bond_len_A": b_c.tolist()}
        pk = int(np.argmax(f_c))
        summary.append(
            {
                "model": cand["label"],
                "peak_tensile_force_eV_A": float(f_c[pk]),
                "critical_strain": float(strains[pk]),
                "max_bond_len_A": float(np.max(b_c)),
            }
        )
    return {"strains": strains.tolist(), "curves": curves, "summary": summary}


def _ood2_high_temp_stability(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    """OOD 2: Beam-shock high-T Langevin MD across 300, 1000, 2000, 3500 K."""
    temps_k = [300.0, 1000.0, 2000.0, 3500.0]
    patch = _build_graphene_defect_patch("sic3_only")
    pos0, sp, is_pin = patch["pos0"], patch["species"], patch["is_pinned"]
    si_idx = int(np.where(sp == 1)[0][0])
    d0 = np.linalg.norm(pos0[:, :2] - pos0[si_idx, :2], axis=1)
    nbrs = np.where((sp == 0) & (d0 > 0.5) & (d0 < 1.8))[0]
    pairs = np.array([(si_idx, int(nb)) for nb in nbrs], dtype=np.int32)

    rows = []
    for cand in candidates:
        lindemann_t, max_stretch_t, z_t, stable_t = [], [], [], []
        for t_k in temps_k:
            kbt = KB_EV_PER_K * t_k
            _, traj = _relax_and_md_patch(
                pos0, sp, is_pin, cand["params"], kbt_eV=kbt, n_relax=250, n_eq=250, n_prod=350, sample_every=7
            )
            finite_ok = bool(np.all(np.isfinite(traj)))
            if finite_ok:
                bl = np.linalg.norm(traj[:, pairs[:, 0], :] - traj[:, pairs[:, 1], :], axis=-1)
                mean_b = float(np.mean(bl))
                lind = float(np.std(bl) / max(mean_b, 1e-6))
                max_b = float(np.max(bl))
                z_val = float(np.mean(np.abs(traj[:, pairs[:, 0], 2] - traj[:, pairs[:, 1], 2])))
                no_blowup = bool(max_b < 2.65)
            else:
                lind, max_b, z_val, no_blowup = float("nan"), float("nan"), float("nan"), False
            lindemann_t.append(lind)
            max_stretch_t.append(max_b)
            z_t.append(z_val)
            stable_t.append(finite_ok and no_blowup)
        rows.append(
            {
                "model": cand["label"],
                "temps_K": temps_k,
                "lindemann_ratio": lindemann_t,
                "max_bond_A": max_stretch_t,
                "z_mean_A": z_t,
                "all_intact": bool(all(stable_t)),
            }
        )
    return {"temps_K": temps_k, "rows": rows}


def _ood3_unseen_defect_topologies(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    """OOD 3: Transferability to unseen Si-C4 divacancy, Si-C2 edge, and Si-Si dimer defects."""
    def _measure_topologies(use_ea: bool, params: DigitalTwinParams | None) -> dict[str, float]:
        out: dict[str, float] = {}
        # 1. Si-C4 divacancy
        p4 = _build_graphene_defect_patch("sic4_only", a=1.468 if use_ea else GRAPHENE_CC_A)
        if use_ea:
            pos4, _ = relax_erhart_albe(p4["pos0"], p4["species"], p4["is_pinned"], n_steps=500)
        else:
            pos4, _ = _relax_and_md_patch(p4["pos0"], p4["species"], p4["is_pinned"], params, kbt_eV=0.0, n_relax=400, n_eq=1, n_prod=1)
        si4 = int(np.where(p4["species"] == 1)[0][0])
        d4 = np.linalg.norm(pos4 - pos4[si4], axis=1)
        nb4 = np.where((p4["species"] == 0) & (d4 > 0.5) & (d4 < 2.3))[0]
        out["sic4_r_A"] = float(np.mean(d4[nb4])) if len(nb4) else float("nan")
        out["sic4_z_A"] = float(abs(pos4[si4, 2] - np.mean(pos4[nb4, 2]))) if len(nb4) else float("nan")

        # 2. Si-C2 edge bridge
        p2 = _build_graphene_defect_patch("sic2_edge", a=1.468 if use_ea else GRAPHENE_CC_A)
        if use_ea:
            pos2, _ = relax_erhart_albe(p2["pos0"], p2["species"], p2["is_pinned"], n_steps=500)
        else:
            pos2, _ = _relax_and_md_patch(p2["pos0"], p2["species"], p2["is_pinned"], params, kbt_eV=0.0, n_relax=400, n_eq=1, n_prod=1)
        si2 = int(np.where(p2["species"] == 1)[0][0])
        d2 = np.linalg.norm(pos2 - pos2[si2], axis=1)
        nb2 = np.where((p2["species"] == 0) & (d2 > 0.5) & (d2 < 2.3))[0]
        out["sic2_r_A"] = float(np.mean(d2[nb2])) if len(nb2) else float("nan")
        out["sic2_z_A"] = float(abs(pos2[si2, 2] - np.mean(pos2[nb2, 2]))) if len(nb2) else float("nan")

        # 3. Si-Si dimer
        p_di = _build_graphene_defect_patch("sisi_dimer", a=1.468 if use_ea else GRAPHENE_CC_A)
        if use_ea:
            posd, _ = relax_erhart_albe(p_di["pos0"], p_di["species"], p_di["is_pinned"], n_steps=500)
        else:
            posd, _ = _relax_and_md_patch(p_di["pos0"], p_di["species"], p_di["is_pinned"], params, kbt_eV=0.0, n_relax=400, n_eq=1, n_prod=1)
        sis = np.where(p_di["species"] == 1)[0]
        out["sisi_dimer_r_A"] = float(np.linalg.norm(posd[sis[0]] - posd[sis[1]]))
        out["sisi_dimer_dz_A"] = float(abs(posd[sis[0], 2] - posd[sis[1], 2]))
        return out

    rows = [{"model": "erhart_albe", **_measure_topologies(True, None)}]
    for cand in candidates:
        rows.append({"model": cand["label"], **_measure_topologies(False, cand["params"])})
    return {"rows": rows}


def _ood4_umbrella_inversion(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    """OOD 4: Si-C3 pyramidal umbrella inversion barrier E(z_rel) across z_rel in [-1.05, +1.05] A."""
    init_jax()
    z_grid = np.linspace(-1.05, 1.05, 23)

    def _sweep_z(use_ea: bool, params: DigitalTwinParams | None, a_lat: float) -> np.ndarray:
        p_lat = _build_graphene_defect_patch("sic3_only", a=a_lat, radius_A=6.2)
        p0, sp0, pin0 = p_lat["pos0"], p_lat["species"], p_lat["is_pinned"]
        si0 = int(np.where(sp0 == 1)[0][0])
        d0 = np.linalg.norm(p0[:, :2] - p0[si0, :2], axis=1)
        c_nbrs = np.where((sp0 == 0) & (d0 > 0.5) & (d0 < 1.8 * (a_lat / GRAPHENE_CC_A)))[0]
        c_nbrs_j = jnp.asarray(c_nbrs, dtype=jnp.int32)
        sp_j = jnp.asarray(sp0, dtype=jnp.int32)
        ni, nm = build_candidate_neighbors(p0, r_skin=3.2)
        ni_j, nm_j = jnp.asarray(ni, dtype=jnp.int32), jnp.asarray(nm, dtype=bool)
        p0_j = jnp.asarray(p0, dtype=jnp.float64)
        pin_j = jnp.asarray(pin0[:, None], dtype=jnp.float64)

        def _phys_e(x: jax.Array) -> jax.Array:
            return (
                compute_erhart_albe_energy(x, sp_j)
                if use_ea
                else compute_3d_energy_nbr(x, sp_j, ni_j, nm_j, params)
            )

        def _e_with_pin(x: jax.Array) -> jax.Array:
            return _phys_e(x) + 0.5 * 20.0 * jnp.sum(pin_j * (x - p0_j) ** 2)

        def _tot_z(x: jax.Array, zv_j: jax.Array) -> jax.Array:
            z_rel = x[si0, 2] - jnp.mean(x[c_nbrs_j, 2])
            return _e_with_pin(x) + 0.5 * 400.0 * (z_rel - zv_j) ** 2

        g_tot_z = jax.grad(_tot_z, argnums=0)

        @jax.jit
        def _solve_at_z(p_start_j: jax.Array, zv_j: jax.Array) -> jax.Array:
            x_rel, _ = jax.lax.scan(
                lambda x, _: (x + jnp.clip(-0.008 * g_tot_z(x, zv_j), -0.04, 0.04), None),
                p_start_j,
                None,
                length=350,
            )
            return _e_with_pin(x_rel)

        energies = []
        for zv in z_grid:
            p_start = p0.copy()
            p_start[si0, 2] = zv
            e_val = float(_solve_at_z(jnp.asarray(p_start, dtype=jnp.float64), jnp.array(zv, dtype=jnp.float64)))
            energies.append(e_val)
        arr = np.asarray(energies, dtype=np.float64)
        return arr - float(np.min(arr))

    profiles: dict[str, list[float]] = {}
    summary: list[dict[str, Any]] = []

    e_ea = _sweep_z(True, None, a_lat=1.468)
    idx_0 = len(z_grid) // 2
    profiles["erhart_albe"] = e_ea.tolist()
    summary.append(
        {
            "model": "erhart_albe",
            "barrier_eV": float(e_ea[idx_0]),
            "z_min_A": float(abs(z_grid[int(np.argmin(e_ea))])),
            "symmetry_max_diff_eV": float(np.max(np.abs(e_ea - e_ea[::-1]))),
        }
    )

    for cand in candidates:
        e_c = _sweep_z(False, cand["params"], a_lat=GRAPHENE_CC_A)
        profiles[cand["label"]] = e_c.tolist()
        summary.append(
            {
                "model": cand["label"],
                "barrier_eV": float(e_c[idx_0]),
                "z_min_A": float(abs(z_grid[int(np.argmin(e_c))])),
                "symmetry_max_diff_eV": float(np.max(np.abs(e_c - e_c[::-1]))),
            }
        )
    return {"z_grid_A": z_grid.tolist(), "profiles": profiles, "summary": summary}


def run_pillar4_ood_generalization(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    """Run all 4 OOD generalization tests across top discovered 3D & 2D contrast models."""
    ood1 = _ood1_uniaxial_tensile_fracture(candidates)
    ood2 = _ood2_high_temp_stability(candidates)
    ood3 = _ood3_unseen_defect_topologies(candidates)
    ood4 = _ood4_umbrella_inversion(candidates)
    return {"ood1_tensile": ood1, "ood2_high_temp": ood2, "ood3_defects": ood3, "ood4_umbrella": ood4}
