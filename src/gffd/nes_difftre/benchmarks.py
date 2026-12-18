"""Shared Phase 7 & Phase 8 evaluation engine for NES-DiffTRe vs. SimFree-Eq."""

from __future__ import annotations

import time
import tracemalloc
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from scipy.stats import ks_2samp, wasserstein_distance

from gffd.compute import GRAPHENE_CC_A, KB_EV_PER_K, init_jax
from gffd.nes_difftre.prior_replay import (
    EA_GRAPHENE_CC_A,
    compute_property_retention_report,
)
from gffd.nes_difftre.residual_potential import (
    ErhartAlbeResidualParams,
    build_padded_neighbor_list,
    compute_ea_residual_energy_nbr,
    extract_effective_curves,
)
from gffd.nes_difftre.subvolumes import build_manybody_twin_patch
from gffd.validation.pillars import (
    _build_graphene_defect_patch,
    _extract_md_observables,
    _extract_stem_observables,
)

_MD_KERNEL_CACHE: dict[tuple[int, int, int, int, int, int], Any] = {}
_TWIN_VG_CACHE: dict[tuple[int, int], Any] = {}


def _get_md_kernel(n_atoms: int, k_max: int, n_relax: int, n_eq: int, n_prod: int, sample_every: int):
    key = (n_atoms, k_max, n_relax, n_eq, n_prod, sample_every)
    if key in _MD_KERNEL_CACHE:
        return _MD_KERNEL_CACHE[key]

    @jax.jit
    def run_sim(
        pos0_j: jax.Array,
        sp_j: jax.Array,
        pin_w: jax.Array,
        ni_j: jax.Array,
        nm_j: jax.Array,
        theta_j: jax.Array,
        rng_key: jax.Array,
        kbt_j: jax.Array,
    ):
        par = ErhartAlbeResidualParams(theta=theta_j)

        def tot_e(xyz: jax.Array) -> jax.Array:
            return compute_ea_residual_energy_nbr(xyz, sp_j, ni_j, nm_j, par) + 0.5 * 5.0 * jnp.sum(
                pin_w * (xyz - pos0_j) ** 2
            )

        grad_fn = jax.grad(tot_e)

        def rel_step(x: jax.Array, _: None):
            return x + jnp.clip(-0.006 * grad_fn(x), -0.04, 0.04), None

        pos_rel, _ = jax.lax.scan(rel_step, pos0_j, None, length=n_relax)

        mob = 0.003
        sig = jnp.sqrt(2.0 * jnp.maximum(kbt_j, 1e-8) * mob)

        def md_step(x: jax.Array, k_i: jax.Array):
            f = -jnp.clip(grad_fn(x), -25.0, 25.0)
            eps = jax.random.normal(k_i, shape=x.shape, dtype=jnp.float64)
            x_next = x + mob * f + sig * eps
            return x_next, x_next

        keys = jax.random.split(rng_key, n_eq + n_prod)
        pos_eq, _ = jax.lax.scan(md_step, pos_rel, keys[:n_eq])
        _, traj = jax.lax.scan(md_step, pos_eq, keys[n_eq:])
        return pos_rel, traj[::sample_every]

    _MD_KERNEL_CACHE[key] = run_sim
    return run_sim


def _get_twin_vg_kernel(n_atoms: int, k_max: int):
    key = (n_atoms, k_max)
    if key in _TWIN_VG_CACHE:
        return _TWIN_VG_CACHE[key]

    @jax.jit
    def vg_fn(x: jax.Array, sp_j: jax.Array, ni_j: jax.Array, nm_j: jax.Array, theta_j: jax.Array):
        par = ErhartAlbeResidualParams(theta=theta_j)
        return jax.value_and_grad(lambda p: compute_ea_residual_energy_nbr(p, sp_j, ni_j, nm_j, par))(x)

    _TWIN_VG_CACHE[key] = vg_fn
    return vg_fn


def _relax_and_md_residual(
    pos0: np.ndarray,
    sp: np.ndarray,
    is_pin: np.ndarray,
    params: ErhartAlbeResidualParams,
    kbt_eV: float,
    n_relax: int = 350,
    n_eq: int = 350,
    n_prod: int = 550,
    sample_every: int = 10,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Relax a 3D patch and run Langevin MD under ErhartAlbeResidualParams."""
    init_jax()
    pos0_j = jnp.asarray(pos0, dtype=jnp.float64)
    sp_j = jnp.asarray(sp, dtype=jnp.int32)
    pin_w = jnp.asarray(is_pin[:, None], dtype=jnp.float64)
    ni, nm = build_padded_neighbor_list(pos0, r_skin=3.20, k_max=16)
    ni_j, nm_j = jnp.asarray(ni, dtype=jnp.int32), jnp.asarray(nm, dtype=bool)
    theta_j = jnp.asarray(params.theta, dtype=jnp.float64)

    run_sim = _get_md_kernel(len(pos0), ni.shape[1], n_relax, n_eq, n_prod, sample_every)
    pos_rel_j, traj_j = run_sim(
        pos0_j, sp_j, pin_w, ni_j, nm_j, theta_j, jax.random.PRNGKey(seed), jnp.array(kbt_eV, dtype=jnp.float64)
    )
    return np.asarray(pos_rel_j, dtype=np.float64).copy(), np.asarray(traj_j, dtype=np.float64).copy()


def _extract_patch_bond_indices(pos0: np.ndarray, sp: np.ndarray) -> tuple[list, list, list, list]:
    d0 = np.linalg.norm(pos0[:, :2][:, None, :] - pos0[:, :2][None, :, :], axis=-1)
    si3_bonds, si4_bonds, cc_ns_bonds, si3_trips = [], [], [], []
    near_si_c = set()
    for si in np.where(sp == 1)[0]:
        nbrs = np.where((sp == 0) & (d0[si] > 0.5) & (d0[si] < 2.25))[0]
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
        for nb in np.where((sp == 0) & (d0[ci] > 0.5) & (d0[ci] < 1.85))[0]:
            cc_ns_bonds.append((int(ci), int(nb)))
    return si3_bonds, si4_bonds, cc_ns_bonds, si3_trips


def evaluate_on_manybody_twin(
    params: ErhartAlbeResidualParams,
    twin_ds: dict[str, Any],
    ref_retention: dict[str, Any] | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate force/energy RMSE + forward 3D MD W1 + C2 retention on Many-Body Digital Twin."""
    init_jax()
    sp = twin_ds["species"]
    is_pin = twin_ds["is_pinned"]
    ni = twin_ds["nbr_idx"]
    nm = twin_ds["nbr_mask"]
    frames_3d = twin_ds["frames_3d"]
    e_true = twin_ds["energies_true_eV"]
    f_true = twin_ds["forces_true_eV_A"]

    sp_j = jnp.asarray(sp, dtype=jnp.int32)
    ni_j = jnp.asarray(ni, dtype=jnp.int32)
    nm_j = jnp.asarray(nm, dtype=bool)
    theta_j = jnp.asarray(params.theta, dtype=jnp.float64)

    vg_kernel = _get_twin_vg_kernel(len(sp), ni.shape[1])

    # Identify motif atom subsets on held-out frames
    pos_rel_true = twin_ds["pos_relaxed_3d"]
    d_rel = np.linalg.norm(pos_rel_true[:, None, :] - pos_rel_true[None, :, :], axis=-1)
    c3_core_mask = np.zeros(len(sp), dtype=bool)
    c4_core_mask = np.zeros(len(sp), dtype=bool)
    unseen_mask = np.zeros(len(sp), dtype=bool)
    for si in np.where(sp == 1)[0]:
        c_nbs = np.where((sp == 0) & (d_rel[si] > 0.5) & (d_rel[si] < 2.30))[0]
        si_nbs = np.where((sp == 1) & (d_rel[si] > 0.5) & (d_rel[si] < 2.80))[0]
        if len(si_nbs) >= 1 or len(c_nbs) == 2:
            unseen_mask[si] = True
            unseen_mask[c_nbs] = True
        elif len(c_nbs) == 3:
            c3_core_mask[si] = True
            c3_core_mask[c_nbs] = True
        elif len(c_nbs) == 4:
            c4_core_mask[si] = True
            c4_core_mask[c_nbs] = True

    free = ~is_pin
    e_pred_list, f_err_all, f_err_c3, f_err_c4, f_err_unseen = [], [], [], [], []
    val_idx = list(range(35, len(frames_3d)))
    for t in val_idx:
        ep, gp = vg_kernel(jnp.asarray(frames_3d[t], dtype=jnp.float64), sp_j, ni_j, nm_j, theta_j)
        fp = -np.asarray(gp, dtype=np.float64)
        e_pred_list.append(float(ep))
        df = fp - f_true[t]
        f_err_all.append(np.sum(df[free] ** 2, axis=-1))
        if np.any(c3_core_mask & free):
            f_err_c3.append(np.sum(df[c3_core_mask & free] ** 2, axis=-1))
        if np.any(c4_core_mask & free):
            f_err_c4.append(np.sum(df[c4_core_mask & free] ** 2, axis=-1))
        if np.any(unseen_mask & free):
            f_err_unseen.append(np.sum(df[unseen_mask & free] ** 2, axis=-1))

    e_pred_arr = np.asarray(e_pred_list)
    e_true_val = e_true[val_idx]
    e_rmse_per_atom = float(
        np.sqrt(np.mean(((e_pred_arr - np.mean(e_pred_arr)) - (e_true_val - np.mean(e_true_val))) ** 2)) / len(sp)
    )

    f_rmse_all = float(np.sqrt(np.mean(np.concatenate(f_err_all))))
    f_rmse_c3 = float(np.sqrt(np.mean(np.concatenate(f_err_c3)))) if f_err_c3 else float("nan")
    f_rmse_c4 = float(np.sqrt(np.mean(np.concatenate(f_err_c4)))) if f_err_c4 else float("nan")
    f_rmse_unseen = float(np.sqrt(np.mean(np.concatenate(f_err_unseen)))) if f_err_unseen else float("nan")

    # Forward 3D MD on Twin patch vs held-out Twin 2D val frames
    patch = build_manybody_twin_patch(seed=101)
    p0, sp_p, pin_p = patch["pos0"], patch["species"], patch["is_pinned"]
    si3_b, si4_b, cc_ns_b, si3_t = _extract_patch_bond_indices(p0, sp_p)
    pos_rel_m, traj_m = _relax_and_md_residual(
        p0,
        sp_p,
        pin_p,
        params,
        kbt_eV=float(twin_ds["truth_meta"]["kbt_eV"]),
        seed=seed,
    )
    md_obs = _extract_md_observables(
        traj_m, sp_p, si3_b, si4_b, cc_ns_b, si3_t, sigma_loc_A=float(twin_ds["truth_meta"]["sigma_loc_A"]), seed=seed
    )
    val_obs = _extract_stem_observables(twin_ds["val_frames"])

    w1_c3 = float(wasserstein_distance(val_obs["c3_bonds_2d_A"], md_obs["c3_bonds_2d_A"])) if len(val_obs["c3_bonds_2d_A"]) else float("nan")
    w1_c4 = float(wasserstein_distance(val_obs["c4_bonds_2d_A"], md_obs["c4_bonds_2d_A"])) if len(val_obs["c4_bonds_2d_A"]) else float("nan")
    w1_cc = float(wasserstein_distance(val_obs["cc_near_si_A"], md_obs["cc_near_si_A"])) if len(val_obs["cc_near_si_A"]) else float("nan")
    w1_ang = float(wasserstein_distance(val_obs["ang_c3_2d_deg"], md_obs["ang_c3_2d_deg"])) if len(val_obs["ang_c3_2d_deg"]) else float("nan")

    # Relaxed geometry metrics
    d_m = np.linalg.norm(pos_rel_m[:, None, :] - pos_rel_m[None, :, :], axis=-1)
    c4_3d_m = [float(np.mean(d_m[i, j])) for (i, j) in si4_b]
    cc_c4_m = []
    for si in np.where(sp_p == 1)[0]:
        nbs = np.where((sp_p == 0) & (d_m[si] > 0.5) & (d_m[si] < 2.30))[0]
        if len(nbs) == 4:
            for nb in nbs:
                c_nbs = np.where((sp_p == 0) & (d_m[nb] > 0.5) & (d_m[nb] < 1.85))[0]
                cc_c4_m.extend(d_m[nb, c_nbs].tolist())

    ret = compute_property_retention_report(params, ref_report=ref_retention, include_ood1=False)
    eff = extract_effective_curves(params)

    return {
        "force_rmse_all_eV_A": f_rmse_all,
        "force_rmse_sic3_eV_A": f_rmse_c3,
        "force_rmse_sic4_eV_A": f_rmse_c4,
        "force_rmse_unseen_eV_A": f_rmse_unseen,
        "energy_rmse_per_atom_eV": e_rmse_per_atom,
        "w1_c3_2d_A": w1_c3,
        "w1_c4_2d_A": w1_c4,
        "w1_cc_near_si_A": w1_cc,
        "w1_ang_c3_deg": w1_ang,
        "md_c3_2d_med_A": float(np.median(md_obs["c3_bonds_2d_A"])),
        "md_c4_2d_med_A": float(np.median(md_obs["c4_bonds_2d_A"])),
        "md_z_sic3_A": float(md_obs["z_sic3_3d_A"]),
        "relaxed_sic4_3d_A": float(np.mean(c4_3d_m)) if c4_3d_m else float("nan"),
        "relaxed_cc_near_sic4_A": float(np.mean(cc_c4_m)) if cc_c4_m else float("nan"),
        "eff_sic3_r0_A": eff["scalars"]["sic3"]["r0_A"],
        "eff_sic3_k_eV_A2": eff["scalars"]["sic3"]["k_eV_A2"],
        "eff_sic4_r0_A": eff["scalars"]["sic4"]["r0_A"],
        "c2_max_drift_pct": float(ret["max_drift_pct"]),
        "c2_passes_5pct": bool(ret["passes_5pct_gate"]),
    }


def evaluate_on_real_stem_heldout(
    params: ErhartAlbeResidualParams,
    stem_val: dict[int, dict[str, np.ndarray]],
    a_lat: float = GRAPHENE_CC_A,
    kbt_eff_eV: float = 0.1052,
    sigma_loc_A: float = 0.038,
    seed: int = 42,
    output_length_scale: float = 1.0,
) -> dict[str, Any]:
    """Run forward 3D Langevin MD on Si-C3/Si-C4 patch & compare against held-out STEM 35..49."""
    obs_stem = _extract_stem_observables(stem_val)
    patch = _build_graphene_defect_patch("sic3_sic4", a=a_lat)
    pos0, sp, is_pin = patch["pos0"], patch["species"], patch["is_pinned"]
    si3_b, si4_b, cc_ns_b, si3_t = _extract_patch_bond_indices(pos0, sp)

    pos_rel, traj = _relax_and_md_residual(pos0, sp, is_pin, params, kbt_eV=kbt_eff_eV, seed=seed)
    if output_length_scale != 1.0:
        pos_rel = pos_rel * float(output_length_scale)
        traj = traj * float(output_length_scale)
    md_obs = _extract_md_observables(traj, sp, si3_b, si4_b, cc_ns_b, si3_t, sigma_loc_A=sigma_loc_A, seed=seed)

    w1_c3 = float(wasserstein_distance(obs_stem["c3_bonds_2d_A"], md_obs["c3_bonds_2d_A"]))
    ks_c3 = float(ks_2samp(obs_stem["c3_bonds_2d_A"], md_obs["c3_bonds_2d_A"]).statistic)
    w1_c4 = float(wasserstein_distance(obs_stem["c4_bonds_2d_A"], md_obs["c4_bonds_2d_A"]))
    w1_cc = float(wasserstein_distance(obs_stem["cc_near_si_A"], md_obs["cc_near_si_A"]))
    w1_ang = float(wasserstein_distance(obs_stem["ang_c3_2d_deg"], md_obs["ang_c3_2d_deg"]))

    # Relaxed Si-C4 z
    d_rel = np.linalg.norm(pos_rel[:, None, :] - pos_rel[None, :, :], axis=-1)
    z_c4 = 0.0
    for si in np.where(sp == 1)[0]:
        nbs = np.where((sp == 0) & (d_rel[si] > 0.5) & (d_rel[si] < 2.25))[0]
        if len(nbs) == 4:
            z_c4 = float(abs(pos_rel[si, 2] - np.mean(pos_rel[nbs, 2])))

    return {
        "metrics": {
            "md_c3_2d_med_A": float(np.median(md_obs["c3_bonds_2d_A"])),
            "md_c3_2d_std_A": float(np.std(md_obs["c3_bonds_2d_A"])),
            "md_c4_2d_med_A": float(np.median(md_obs["c4_bonds_2d_A"])),
            "md_cc_ns_med_A": float(np.median(md_obs["cc_near_si_A"])),
            "md_ang_c3_med_deg": float(np.median(md_obs["ang_c3_2d_deg"])),
            "md_z_sic3_A": float(md_obs["z_sic3_3d_A"]),
            "md_z_sic4_A": z_c4,
            "md_d_sic3_3d_A": float(md_obs["d_sic3_3d_A"]),
            "w1_c3_2d_A": w1_c3,
            "ks_c3_2d": ks_c3,
            "w1_c4_2d_A": w1_c4,
            "w1_cc_near_si_A": w1_cc,
            "w1_ang_deg": w1_ang,
        },
        "distributions": {
            "c3_bonds_2d_A": md_obs["c3_bonds_2d_A"],
            "c4_bonds_2d_A": md_obs["c4_bonds_2d_A"],
            "cc_near_si_A": md_obs["cc_near_si_A"],
            "ang_c3_2d_deg": md_obs["ang_c3_2d_deg"],
        },
        "stem_heldout": {
            "c3_2d_med_A": float(np.median(obs_stem["c3_bonds_2d_A"])),
            "c4_2d_med_A": float(np.median(obs_stem["c4_bonds_2d_A"])),
            "cc_ns_med_A": float(np.median(obs_stem["cc_near_si_A"])),
            "ang_c3_med_deg": float(np.median(obs_stem["ang_c3_2d_deg"])),
            "c3_bonds_2d_A": obs_stem["c3_bonds_2d_A"],
            "c4_bonds_2d_A": obs_stem["c4_bonds_2d_A"],
            "cc_near_si_A": obs_stem["cc_near_si_A"],
            "ang_c3_2d_deg": obs_stem["ang_c3_2d_deg"],
        },
    }


def run_comprehensive_ood_suite(
    models: dict[str, ErhartAlbeResidualParams],
    stem_val: dict[int, dict[str, np.ndarray]] | None = None,
    a_lat_map: dict[str, float] | None = None,
    output_length_scale_map: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Run all Phase 8 OOD dimensions: Uniaxial/Biaxial 0..28%, T=300..4000K, Defects, Umbrella, 100kV Impulse, Teff sweep."""
    init_jax()
    a_map = a_lat_map or {}
    ls_map = output_length_scale_map or {}

    # 1. OOD 1: Uniaxial AND Biaxial Strain-to-Fracture (0% -> 28%)
    strains = np.linspace(0.0, 0.28, 15)
    ood1_rows, ood1_curves = [], {}
    for mode_s in ("uniaxial", "biaxial"):
        ood1_curves[mode_s] = {"strains": strains.tolist(), "models": {}}
        for lbl, par in models.items():
            a_lat = a_map.get(lbl, EA_GRAPHENE_CC_A if lbl == "erhart_albe" else GRAPHENE_CC_A)
            patch = _build_graphene_defect_patch("sic3_only", a=a_lat, radius_A=6.2)
            p0, sp, pin = patch["pos0"], patch["species"], patch["is_pinned"]
            ni, nm = build_padded_neighbor_list(p0, r_skin=3.20, k_max=16)
            ni_j, nm_j = jnp.asarray(ni, dtype=jnp.int32), jnp.asarray(nm, dtype=bool)
            sp_j = jnp.asarray(sp, dtype=jnp.int32)
            pin_w = jnp.asarray(pin[:, None], dtype=jnp.float64)

            g_phys = jax.jit(
                jax.grad(
                    lambda x, sj=sp_j, nj=ni_j, mj=nm_j, prm=par: compute_ea_residual_energy_nbr(
                        x, sj, nj, mj, prm
                    )
                )
            )
            g_tot = jax.jit(
                jax.grad(
                    lambda x, pr, sj=sp_j, nj=ni_j, mj=nm_j, prm=par, pw=pin_w: compute_ea_residual_energy_nbr(
                        x, sj, nj, mj, prm
                    )
                    + 0.5 * 25.0 * jnp.sum(pw * (x - pr) ** 2)
                )
            )

            @jax.jit
            def _rel(x0, pr, gt=g_tot, gp=g_phys):
                xr, _ = jax.lax.scan(
                    lambda x, _: (x + jnp.clip(-0.006 * gt(x, pr), -0.04, 0.04), None), x0, None, length=180
                )
                return xr, gp(xr)

            p_cur = np.asarray(_rel(jnp.asarray(p0), jnp.asarray(p0))[0]).copy()
            f_curve = []
            for eps in strains:
                pr = p0.copy()
                if mode_s == "uniaxial":
                    pr[:, 0] *= 1.0 + eps
                    p_in = p_cur.copy()
                    p_in[pin, 0] = pr[pin, 0]
                else:
                    pr[:, :2] *= 1.0 + eps
                    p_in = p_cur.copy()
                    p_in[pin, :2] = pr[pin, :2]
                xr, gv = _rel(jnp.asarray(p_in), jnp.asarray(pr))
                p_cur = np.asarray(xr).copy()
                g_np = np.asarray(gv)
                p_right = pin & (pr[:, 0] > 0.0)
                f_t = float(np.sum(np.abs(g_np[p_right, 0])) / 4.0)
                f_curve.append(f_t)
            pk = int(np.argmax(f_curve))
            ood1_curves[mode_s]["models"][lbl] = f_curve
            ood1_rows.append(
                {
                    "mode": mode_s,
                    "model": lbl,
                    "peak_force_eV_A": float(f_curve[pk]),
                    "critical_strain": float(strains[pk]),
                }
            )

    # 2. OOD 2: Extreme Temperature Sweep (300 -> 4000 K) + Thermal Expansion + Rippling
    temps_k = [300.0, 1000.0, 2000.0, 3000.0, 4000.0]
    ood2_rows = []
    for lbl, par in models.items():
        a_lat = a_map.get(lbl, EA_GRAPHENE_CC_A if lbl == "erhart_albe" else GRAPHENE_CC_A)
        patch = _build_graphene_defect_patch("sic3_only", a=a_lat)
        p0, sp, pin = patch["pos0"], patch["species"], patch["is_pinned"]
        si_idx = int(np.where(sp == 1)[0][0])
        d0 = np.linalg.norm(p0[:, :2] - p0[si_idx, :2], axis=1)
        nbrs = np.where((sp == 0) & (d0 > 0.5) & (d0 < 1.9))[0]
        pairs = np.array([(si_idx, int(nb)) for nb in nbrs], dtype=np.int32)
        c_int = np.where((sp == 0) & (~pin))[0]

        ls = float(ls_map.get(lbl, 1.0))
        lind_l, maxb_l, zrms_l, exp_l, intact_l = [], [], [], [], []
        mean_b_300 = None
        for t_k in temps_k:
            _, traj = _relax_and_md_residual(
                p0, sp, pin, par, kbt_eV=KB_EV_PER_K * t_k, n_relax=200, n_eq=200, n_prod=300, sample_every=6
            )
            fin = bool(np.all(np.isfinite(traj)))
            if fin:
                bl = np.linalg.norm(traj[:, pairs[:, 0], :] - traj[:, pairs[:, 1], :], axis=-1)
                mb = float(np.mean(bl))
                if mean_b_300 is None:
                    mean_b_300 = mb
                lind = float(np.std(bl) / max(mb, 1e-6))
                maxb = float(np.max(bl)) * ls
                zrms = float(np.sqrt(np.mean(traj[:, c_int, 2] ** 2))) * ls
                texp = float((mb - mean_b_300) / max(mean_b_300, 1e-6))
                ok = bool(float(np.max(bl)) < 2.70)
            else:
                lind = maxb = zrms = texp = float("nan")
                ok = False
            lind_l.append(lind); maxb_l.append(maxb); zrms_l.append(zrms); exp_l.append(texp); intact_l.append(ok)
        ood2_rows.append(
            {
                "model": lbl,
                "temps_K": temps_k,
                "lindemann": lind_l,
                "max_bond_A": maxb_l,
                "c_z_rms_A": zrms_l,
                "thermal_expansion": exp_l,
                "all_intact": bool(all(intact_l)),
            }
        )

    # 3. OOD 3: Unseen Defect Topologies (Si-C4, Si-C2, Si-Si, Bulk Graphene)
    ood3_rows = []
    for lbl, par in models.items():
        a_lat = a_map.get(lbl, EA_GRAPHENE_CC_A if lbl == "erhart_albe" else GRAPHENE_CC_A)
        ls = float(ls_map.get(lbl, 1.0))
        row: dict[str, Any] = {"model": lbl}
        for kind, key_p in [("sic4_only", "sic4"), ("sic2_edge", "sic2"), ("sisi_dimer", "sisi")]:
            pk = _build_graphene_defect_patch(kind, a=a_lat)
            pr, _ = _relax_and_md_residual(pk["pos0"], pk["species"], pk["is_pinned"], par, kbt_eV=0.0, n_relax=350, n_eq=1, n_prod=1)
            sis = np.where(pk["species"] == 1)[0]
            if kind == "sisi_dimer" and len(sis) >= 2:
                row["sisi_dimer_r_A"] = float(np.linalg.norm(pr[sis[0]] - pr[sis[1]])) * ls
                row["sisi_dimer_dz_A"] = float(abs(pr[sis[0], 2] - pr[sis[1], 2])) * ls
            else:
                si = int(sis[0])
                d = np.linalg.norm(pr - pr[si], axis=1)
                nbs = np.where((pk["species"] == 0) & (d > 0.5) & (d < 2.30))[0]
                row[f"{key_p}_r_A"] = float(np.mean(d[nbs])) * ls if len(nbs) else float("nan")
                row[f"{key_p}_z_A"] = float(abs(pr[si, 2] - np.mean(pr[nbs, 2]))) * ls if len(nbs) else float("nan")
        ret = compute_property_retention_report(par, include_ood1=False)
        row["bulk_a0_A"] = float(ret["properties"]["a0_cc_A"]) * ls
        row["bulk_e2d_N_m"] = ret["properties"]["e2d_N_m"]
        row["bulk_nu"] = ret["properties"]["nu"]
        row["e_vac_eV"] = ret["properties"]["e_vac_eV"]
        ood3_rows.append(row)

    # 4. OOD 4: Symmetric Si-C3 Umbrella Inversion Double-Well
    z_grid = np.linspace(-1.05, 1.05, 23)
    ood4_profiles, ood4_rows = {}, []
    for lbl, par in models.items():
        a_lat = a_map.get(lbl, EA_GRAPHENE_CC_A if lbl == "erhart_albe" else GRAPHENE_CC_A)
        pl = _build_graphene_defect_patch("sic3_only", a=a_lat, radius_A=6.2)
        p0, sp0, pin0 = pl["pos0"], pl["species"], pl["is_pinned"]
        si0 = int(np.where(sp0 == 1)[0][0])
        d0 = np.linalg.norm(p0[:, :2] - p0[si0, :2], axis=1)
        c_nbs = np.where((sp0 == 0) & (d0 > 0.5) & (d0 < 1.9 * (a_lat / GRAPHENE_CC_A)))[0]
        c_nbs_j = jnp.asarray(c_nbs, dtype=jnp.int32)
        sp_j = jnp.asarray(sp0, dtype=jnp.int32)
        ni, nm = build_padded_neighbor_list(p0, r_skin=3.20, k_max=16)
        ni_j, nm_j = jnp.asarray(ni, dtype=jnp.int32), jnp.asarray(nm, dtype=bool)
        p0_j = jnp.asarray(p0, dtype=jnp.float64)
        pin_j = jnp.asarray(pin0[:, None], dtype=jnp.float64)

        def _e_pin(x, sj=sp_j, nj=ni_j, mj=nm_j, prm=par, pj=pin_j, p0j=p0_j):
            return compute_ea_residual_energy_nbr(x, sj, nj, mj, prm) + 0.5 * 20.0 * jnp.sum(pj * (x - p0j) ** 2)

        def _e_z(x, zv, s0=si0, cn=c_nbs_j, ep=_e_pin):
            zr = x[s0, 2] - jnp.mean(x[cn, 2])
            return ep(x) + 0.5 * 400.0 * (zr - zv) ** 2

        g_z = jax.grad(_e_z, argnums=0)

        @jax.jit
        def _solve(xs, zv, gz=g_z, ep=_e_pin):
            xr, _ = jax.lax.scan(lambda x, _: (x + jnp.clip(-0.006 * gz(x, zv), -0.04, 0.04), None), xs, None, length=320)
            return ep(xr)

        es = []
        for zv in z_grid:
            ps = p0.copy()
            ps[si0, 2] = zv
            es.append(float(_solve(jnp.asarray(ps), jnp.array(zv))))
        arr = np.asarray(es, dtype=np.float64)
        arr -= float(np.min(arr))
        ood4_profiles[lbl] = arr.tolist()
        ls = float(ls_map.get(lbl, 1.0))
        ood4_rows.append(
            {
                "model": lbl,
                "barrier_eV": float(arr[len(z_grid) // 2]),
                "z_min_A": float(abs(z_grid[int(np.argmin(arr))])) * ls,
                "symmetry_max_diff_eV": float(np.max(np.abs(arr - arr[::-1]))),
            }
        )

    # 5. OOD 5: 100 kV Athermal Beam-Impulse MD (impulsive z-kick on Si & C)
    impulse_rows = []
    conv = 0.0096485332
    si_energies_eV = [2.0, 4.0, 6.0, 8.5]
    c_energies_eV = [4.0, 8.0, 12.0, 16.0, 19.9]
    for lbl, par in models.items():
        a_lat = a_map.get(lbl, EA_GRAPHENE_CC_A if lbl == "erhart_albe" else GRAPHENE_CC_A)
        pl = _build_graphene_defect_patch("sic3_only", a=a_lat, radius_A=6.8)
        p0, sp0, pin0 = pl["pos0"], pl["species"], pl["is_pinned"]
        si0 = int(np.where(sp0 == 1)[0][0])
        d0 = np.linalg.norm(p0[:, :2] - p0[si0, :2], axis=1)
        c_nb = int(np.where((sp0 == 0) & (d0 > 0.5) & (d0 < 1.9))[0][0])
        c_far = int(np.where((sp0 == 0) & (~pin0) & (d0 > 2.4) & (d0 < 3.6))[0][0])

        ni, nm = build_padded_neighbor_list(p0, r_skin=3.40, k_max=16)
        ni_j, nm_j = jnp.asarray(ni, dtype=jnp.int32), jnp.asarray(nm, dtype=bool)
        sp_j = jnp.asarray(sp0, dtype=jnp.int32)
        pin_w = jnp.asarray(pin0[:, None], dtype=jnp.float64)

        pos_rel, _ = _relax_and_md_residual(p0, sp0, pin0, par, kbt_eV=0.0, n_relax=250, n_eq=1, n_prod=1)
        p_rel_j = jnp.asarray(pos_rel, dtype=jnp.float64)
        mass = jnp.where(sp_j == 0, 12.011, 28.085)[:, None]
        g_fn = jax.jit(
            jax.grad(
                lambda x, sj=sp_j, nj=ni_j, mj=nm_j, prm=par, pw=pin_w, prj=p_rel_j: compute_ea_residual_energy_nbr(
                    x, sj, nj, mj, prm
                )
                + 0.5 * 5.0 * jnp.sum(pw * (x - prj) ** 2)
            )
        )

        @jax.jit
        def _impulse_verlet(x_init, v_init, gf=g_fn, ms=mass):
            dt = 0.25

            def step(carry, _):
                x, v = carry
                acc = -jnp.clip(gf(x), -40.0, 40.0) * conv / ms
                v = v + 0.5 * dt * acc
                x = x + dt * v
                acc2 = -jnp.clip(gf(x), -40.0, 40.0) * conv / ms
                v = (v + 0.5 * dt * acc2) * 0.996
                return (x, v), None

            (xf, _), _ = jax.lax.scan(step, (x_init, v_init), None, length=400)
            return xf

        def _kick_outcome(
            atom_idx: int, e_kick_eV: float, m_amu: float, pr_arr=pos_rel, pr_j=p_rel_j, iv=_impulse_verlet
        ) -> tuple[float, bool]:
            v0 = np.zeros_like(pr_arr)
            # v_z = sqrt(2 * E_k * conv / m) in A/fs
            v0[atom_idx, 2] = float(np.sqrt(2.0 * e_kick_eV * conv / m_amu))
            xf = np.asarray(iv(pr_j, jnp.asarray(v0)))
            disp = float(np.linalg.norm(xf[atom_idx] - pr_arr[atom_idx]))
            sputtered = bool(abs(xf[atom_idx, 2]) > 2.2 or disp > 1.8)
            return disp, sputtered

        si_res = [_kick_outcome(si0, e_k, 28.085) for e_k in si_energies_eV]
        c_res = [_kick_outcome(c_far, e_k, 12.011) for e_k in c_energies_eV]
        c_near_res = [_kick_outcome(c_nb, e_k, 12.011) for e_k in c_energies_eV]
        impulse_rows.append(
            {
                "model": lbl,
                "si_energies_eV": si_energies_eV,
                "si_disps_A": [r[0] for r in si_res],
                "si_sputtered": [r[1] for r in si_res],
                "c_energies_eV": c_energies_eV,
                "c_bulk_disps_A": [r[0] for r in c_res],
                "c_bulk_sputtered": [r[1] for r in c_res],
                "c_near_si_sputtered": [r[1] for r in c_near_res],
            }
        )

    # 6. OOD 6: T_eff sensitivity sweep on held-out STEM (600, 900, 1221, 1600 K)
    teff_rows = []
    if stem_val is not None:
        for t_k in [600.0, 900.0, 1221.0, 1600.0]:
            kbt = KB_EV_PER_K * t_k
            for lbl, par in models.items():
                a_lat = a_map.get(lbl, EA_GRAPHENE_CC_A if lbl == "erhart_albe" else GRAPHENE_CC_A)
                ls = float(ls_map.get(lbl, 1.0))
                res = evaluate_on_real_stem_heldout(
                    par, stem_val, a_lat=a_lat, kbt_eff_eV=kbt, seed=42, output_length_scale=ls
                )
                teff_rows.append(
                    {
                        "model": lbl,
                        "temp_K": t_k,
                        "kbt_eV": kbt,
                        **res["metrics"],
                    }
                )

    return {
        "ood1_tensile": {"rows": ood1_rows, "curves": ood1_curves},
        "ood2_high_temp": {"temps_K": temps_k, "rows": ood2_rows},
        "ood3_defects": {"rows": ood3_rows},
        "ood4_umbrella": {"z_grid_A": z_grid.tolist(), "profiles": ood4_profiles, "rows": ood4_rows},
        "ood5_beam_impulse": {"rows": impulse_rows},
        "ood6_teff_sweep": {"rows": teff_rows},
    }


def run_scaling_benchmark(
    params: ErhartAlbeResidualParams,
    sizes: tuple[int, ...] = (48, 128, 300, 720, 1700),
) -> list[dict[str, Any]]:
    """Measure ms/eval and peak Python allocation scaling from N = 48 to 1,700 atoms."""
    init_jax()
    rows = []
    grid_dims = [(4, 6), (8, 8), (12, 12), (18, 20), (28, 30)]
    for target_n, (nx, ny) in zip(sizes, grid_dims, strict=True):
        a = GRAPHENE_CC_A
        a1 = np.array([np.sqrt(3.0) * a, 0.0, 0.0])
        a2 = np.array([0.5 * np.sqrt(3.0) * a, 1.5 * a, 0.0])
        pts = [ix * a1 + iy * a2 + np.array([0.0, b, 0.0]) for ix in range(nx) for iy in range(ny) for b in (0.0, a)]
        pos = np.array(pts[:target_n], dtype=np.float64)
        sp = np.zeros(len(pos), dtype=np.int32)
        sp[0] = 1
        ni, nm = build_padded_neighbor_list(pos, r_skin=3.10, k_max=16)

        pos_j = jnp.asarray(pos)
        sp_j = jnp.asarray(sp)
        ni_j = jnp.asarray(ni)
        nm_j = jnp.asarray(nm)

        vg = jax.jit(
            jax.value_and_grad(
                lambda x, sj=sp_j, nj=ni_j, mj=nm_j: compute_ea_residual_energy_nbr(x, sj, nj, mj, params)
            )
        )
        # Warm compile
        _ = vg(pos_j)[1].block_until_ready()

        tracemalloc.start()
        t0 = time.perf_counter()
        n_reps = 20 if len(pos) <= 400 else 10
        for _ in range(n_reps):
            _e, g = vg(pos_j)
            g.block_until_ready()
        dt_ms = 1000.0 * (time.perf_counter() - t0) / n_reps
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        rows.append(
            {
                "n_atoms": len(pos),
                "ms_per_eval": float(dt_ms),
                "peak_python_mb": float(peak_bytes / (1024.0 * 1024.0)),
            }
        )
    return rows


def run_halo_c_sensitivity_audit(stem_train: dict[int, dict[str, np.ndarray]], stem_val: dict[int, dict[str, np.ndarray]]) -> dict[str, Any]:
    """Audit sensitivity of Si-C3 / Si-C4 distances to raw HAADF halo-C masking."""
    # Check fraction of Si_C3 / Si_C4 sites vs undercoordinated Si_C2 / Si_C1 across train & val
    def _audit(frames: dict[int, dict[str, np.ndarray]]) -> dict[str, Any]:
        c3_d, c4_d = [], []
        n_undercoord = 0
        n_interior = 0
        for rec in frames.values():
            pos, sp, mids = rec["pos_A"], rec["species"], rec["motif_id"]
            c_pos = pos[sp == 0]
            for i in np.where(sp == 1)[0]:
                if mids[i] in (12, 13):
                    n_undercoord += 1
                elif mids[i] in (10, 11):
                    n_interior += 1
                    dd = np.linalg.norm(c_pos - pos[i], axis=1)
                    dd = dd[(dd > 0.7) & (dd < 2.15)]
                    if mids[i] == 10:
                        c3_d.extend(dd.tolist())
                    else:
                        c4_d.extend(dd.tolist())
        return {
            "n_interior_sic3_sic4": n_interior,
            "n_undercoord_sic1_sic2": n_undercoord,
            "sic3_median_A": float(np.median(c3_d)) if c3_d else float("nan"),
            "sic4_median_A": float(np.median(c4_d)) if c4_d else float("nan"),
        }

    return {"train_0_34": _audit(stem_train), "val_35_49": _audit(stem_val)}
