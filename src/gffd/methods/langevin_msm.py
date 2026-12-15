"""Track F: Overdamped Langevin trajectory force matching & reversible Markov State Model."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import least_squares, linear_sum_assignment
from scipy.spatial import cKDTree

from gffd.compute import FRAME_DT_S
from gffd.digital_twin import DigitalTwinParams
from gffd.methods.base import (
    DEFAULT_R_GRID,
    TrackResult,
    compute_sic3_cage_compliance_factor,
    morse_f,
    morse_u,
)
from gffd.motifs import MOTIF_NAMES


def _collect_langevin_steps(
    frames: dict[int, dict[str, np.ndarray]],
    max_step_A: float = 1.20,
    r_sic_cut: float = 2.15,
) -> list[dict[str, Any]]:
    """Link consecutive frames via Hungarian matching and collect (Si_t, C_nbrs_t, disp) tuples."""
    keys = sorted(frames.keys())
    steps: list[dict[str, Any]] = []

    for idx in range(len(keys) - 1):
        f0, f1 = keys[idx], keys[idx + 1]
        if f1 - f0 != 1:
            continue
        r0, r1 = frames[f0], frames[f1]
        si0_mask = (r0["species"] == 1) & r0["si_quality_ok"]
        si1_mask = (r1["species"] == 1) & r1["si_quality_ok"]
        p0_si = r0["pos_A"][si0_mask]
        p1_si = r1["pos_A"][si1_mask]
        m0_si = r0["motif_id"][si0_mask]
        m1_si = r1["motif_id"][si1_mask]
        if len(p0_si) == 0 or len(p1_si) == 0:
            continue

        cost = np.linalg.norm(p0_si[:, None, :] - p1_si[None, :, :], axis=-1)
        big = 1e6
        ri, ci = linear_sum_assignment(np.where(cost <= max_step_A, cost, big))

        c0_pos = r0["pos_A"][r0["species"] == 0]
        tc = cKDTree(c0_pos) if len(c0_pos) else None
        for a, b in zip(ri, ci):
            d = float(cost[a, b])
            if d > max_step_A or tc is None:
                continue
            nbrs = tc.query_ball_point(p0_si[a], r=r_sic_cut)
            if not nbrs:
                continue
            nbr_vecs = c0_pos[nbrs] - p0_si[a][None, :]  # Si -> C
            steps.append(
                {
                    "disp": p1_si[b] - p0_si[a],
                    "nbr_vecs": nbr_vecs,
                    "motif0": int(m0_si[a]),
                    "motif1": int(m1_si[b]),
                }
            )
    return steps


def build_reversible_msm(
    frames: dict[int, dict[str, np.ndarray]],
    val_frames: dict[int, dict[str, np.ndarray]] | None = None,
    kbt_eff_eV: float = 0.20,
    max_match_A: float = 2.50,
) -> dict[str, Any]:
    """Construct a reversible Markov State Model over discrete Si coordination motifs."""
    si_motifs = [10, 11, 12, 13, 14]
    m_to_i = {m: i for i, m in enumerate(si_motifs)}
    n_st = len(si_motifs)

    def _count_transitions(fdict: dict[int, dict[str, np.ndarray]]) -> np.ndarray:
        c_mat = np.zeros((n_st, n_st), dtype=np.float64)
        keys = sorted(fdict.keys())
        for k in range(len(keys) - 1):
            r0, r1 = fdict[keys[k]], fdict[keys[k + 1]]
            m0 = (r0["species"] == 1) & np.isin(r0["motif_id"], si_motifs)
            m1 = (r1["species"] == 1) & np.isin(r1["motif_id"], si_motifs)
            p0, p1 = r0["pos_A"][m0], r1["pos_A"][m1]
            id0, id1 = r0["motif_id"][m0], r1["motif_id"][m1]
            if len(p0) == 0 or len(p1) == 0:
                continue
            cost = np.linalg.norm(p0[:, None, :] - p1[None, :, :], axis=-1)
            ri, ci = linear_sum_assignment(np.where(cost <= max_match_A, cost, 1e6))
            for a, b in zip(ri, ci):
                if cost[a, b] <= max_match_A:
                    c_mat[m_to_i[int(id0[a])], m_to_i[int(id1[b])]] += 1.0
        return c_mat

    c_train = _count_transitions(frames)
    # Detailed-balance reversible estimator via symmetric count matrix (+ tiny prior for stability)
    c_sym = 0.5 * (c_train + c_train.T) + 0.05
    row_sums = np.sum(c_sym, axis=1, keepdims=True)
    t_mat = c_sym / np.maximum(row_sums, 1e-12)
    pi = np.sum(c_sym, axis=1) / np.sum(c_sym)

    # Relative free energies Delta F = -kBT * ln(pi_i / pi_SiC3)
    pi_ref = max(float(pi[0]), 1e-12)
    rel_fe_eV = (-kbt_eff_eV * np.log(np.maximum(pi, 1e-12) / pi_ref)).tolist()

    eigs = np.sort(np.real(np.linalg.eigvals(t_mat)))[::-1]
    timescales_s = [
        float(-FRAME_DT_S / np.log(max(min(abs(lam), 0.9999), 1e-8)))
        for lam in eigs[1:]
    ]

    val_nll = float("nan")
    if val_frames:
        c_val = _count_transitions(val_frames)
        n_val = float(np.sum(c_val))
        if n_val > 0:
            val_nll = float(-np.sum(c_val * np.log(np.maximum(t_mat, 1e-8))) / n_val)

    return {
        "motifs": [MOTIF_NAMES[m] for m in si_motifs],
        "counts_train": c_train.tolist(),
        "transition_matrix": t_mat.tolist(),
        "stationary_pi": pi.tolist(),
        "relative_free_energy_eV": rel_fe_eV,
        "eigenvalues": eigs.tolist(),
        "implied_timescales_s": timescales_s,
        "heldout_transition_nll": val_nll,
    }


def run_track_f(
    train_frames: dict[int, dict[str, np.ndarray]],
    val_frames: dict[int, dict[str, np.ndarray]],
    dataset_name: str,
    kbt_eff_eV: float,
) -> TrackResult:
    """Run Track F: overdamped Langevin force matching + Markov State Model over motifs."""
    steps_tr = _collect_langevin_steps(train_frames, max_step_A=1.20)
    steps_va = _collect_langevin_steps(val_frames, max_step_A=1.20)

    r = DEFAULT_R_GRID
    cc_ref = DigitalTwinParams()
    u_cc = morse_u(r, cc_ref.cc_r0, cc_ref.cc_de, cc_ref.cc_alpha)
    f_cc = morse_f(r, cc_ref.cc_r0, cc_ref.cc_de, cc_ref.cc_alpha)

    if len(steps_tr) < 10:
        r0_f, de_f, al_f = 1.65, 3.0, 1.5
        d_dt = 0.05
        r2_val = 0.0
    else:
        disps = np.array([s["disp"] for s in steps_tr], dtype=np.float64)
        d_dt = float(0.25 * np.mean(np.sum(disps ** 2, axis=1)))
        mob_dt = d_dt / max(kbt_eff_eV, 1e-4)

        def _predict_disps(step_list: list[dict[str, Any]], p: np.ndarray) -> np.ndarray:
            r0, de, alpha = p
            preds = np.zeros((len(step_list), 2), dtype=np.float64)
            for idx, st in enumerate(step_list):
                vecs = st["nbr_vecs"]  # Si -> C
                dist = np.linalg.norm(vecs, axis=1)
                valid = dist > 0.7
                if not np.any(valid):
                    continue
                u_hat = vecs[valid] / dist[valid, None]
                # Force on Si from C: repulsive (r < r0) pushes Si away from C (along -u_hat)
                f_mag = morse_f(dist[valid], r0, de, alpha)
                f_on_si = np.sum(-f_mag[:, None] * u_hat, axis=0)
                preds[idx] = mob_dt * f_on_si
            return preds

        def residual(p):
            preds = _predict_disps(steps_tr, p)
            res_d = (preds - disps).ravel()
            # Mild physical prior on De/alpha because large-dt frames have low drift-to-noise SNR
            prior = np.array([(p[1] - 3.2) / 1.5, (p[2] - 1.55) / 0.6], dtype=np.float64) * 0.5
            return np.concatenate([res_d, prior])

        opt = least_squares(
            residual,
            x0=[1.64, 3.2, 1.55],
            bounds=([1.35, 1.0, 0.7], [1.95, 7.0, 2.8]),
            loss="soft_l1",
            f_scale=0.3,
        )
        r0_f, de_f, al_f = [float(v) for v in opt.x]

        if len(steps_va) >= 5:
            y_va = np.array([s["disp"] for s in steps_va], dtype=np.float64)
            y_hat = _predict_disps(steps_va, opt.x)
            ss_res = float(np.sum((y_va - y_hat) ** 2))
            ss_tot = float(np.sum((y_va - np.mean(y_va, axis=0)) ** 2))
            r2_val = 1.0 - ss_res / max(ss_tot, 1e-12)
        else:
            r2_val = float("nan")

    k_f = 2.0 * de_f * (al_f ** 2)
    msm = build_reversible_msm(train_frames, val_frames=val_frames, kbt_eff_eV=kbt_eff_eV)

    return TrackResult(
        track_id="track_F",
        name="Overdamped Langevin + MSM",
        dataset=dataset_name,
        is_3d_deprojected=False,
        temperature_free=False,
        r_grid_A=r,
        u_sic_eV=morse_u(r, r0_f, de_f, al_f),
        f_sic_eV_A=morse_f(r, r0_f, de_f, al_f),
        u_cc_eV=u_cc,
        f_cc_eV_A=f_cc,
        r0_sic_A=r0_f,
        k_sic_eV_A2=k_f,
        de_sic_eV=de_f,
        fmax_sic_eV_A=float(0.5 * de_f * al_f),
        r0_cc_A=cc_ref.cc_r0,
        k_cc_eV_A2=float(2.0 * cc_ref.cc_de * cc_ref.cc_alpha ** 2),
        de_cc_eV=cc_ref.cc_de,
        kbt_eff_eV=kbt_eff_eV,
        extras={
            "n_train_steps": len(steps_tr),
            "n_val_steps": len(steps_va),
            "d_eff_dt_A2": d_dt,
            "heldout_drift_r2": r2_val,
            "msm": msm,
        },
    )


def run_track_f_v2(
    train_frames: dict[int, dict[str, np.ndarray]],
    val_frames: dict[int, dict[str, np.ndarray]],
    dataset_name: str,
    kbt_eff_eV: float,
    sigma_loc_A: float = 0.038,
    n_bootstrap: int = 30,
    seed: int = 42,
) -> TrackResult:
    """Run Track F v2: Ornstein-Uhlenbeck cage-equilibrium stiffness & bootstrapped MSM barriers."""
    keys = sorted(train_frames.keys())
    # Prefer interior symmetric Si-C3 / Si-C4 cages first; fall back only if <10 pairs
    q_t_int, q_tp1_int, bond_int, z_int, fid_int = [], [], [], [], []
    q_t_any, q_tp1_any, bond_any, z_any, fid_any = [], [], [], [], []

    for idx in range(len(keys) - 1):
        f0, f1 = keys[idx], keys[idx + 1]
        if f1 - f0 != 1:
            continue
        r0, r1 = train_frames[f0], train_frames[f1]
        idx0 = np.where((r0["species"] == 1) & r0["si_quality_ok"])[0]
        idx1 = np.where((r1["species"] == 1) & r1["si_quality_ok"])[0]
        p0, p1 = r0["pos_A"][idx0], r1["pos_A"][idx1]
        if len(p0) == 0 or len(p1) == 0:
            continue
        cost = np.linalg.norm(p0[:, None, :] - p1[None, :, :], axis=-1)
        ri, ci = linear_sum_assignment(np.where(cost <= 1.20, cost, 1e6))

        c0 = r0["pos_A"][r0["species"] == 0]
        c1 = r1["pos_A"][r1["species"] == 0]
        if len(c0) < 3 or len(c1) < 3:
            continue
        tc0, tc1 = cKDTree(c0), cKDTree(c1)

        for a, b in zip(ri, ci):
            if cost[a, b] > 1.20:
                continue
            n0 = tc0.query_ball_point(p0[a], r=2.15)
            n1 = tc1.query_ball_point(p1[b], r=2.15)
            if len(n0) >= 2 and len(n1) >= 2:
                cage0 = np.mean(c0[n0], axis=0)
                cage1 = np.mean(c1[n1], axis=0)
                q0 = p0[a] - cage0
                q1 = p1[b] - cage1
                d_b = np.linalg.norm(c0[n0] - p0[a][None, :], axis=1)
                bl_valid = d_b[d_b > 0.7].tolist()

                q_t_any.append(q0)
                q_tp1_any.append(q1)
                z_any.append(len(n0))
                fid_any.append(f0)
                bond_any.extend(bl_valid)

                m0_id = int(r0["motif_id"][idx0[a]])
                if len(n0) in (3, 4) and len(n1) == len(n0) and m0_id in (10, 11):
                    q_t_int.append(q0)
                    q_tp1_int.append(q1)
                    z_int.append(len(n0))
                    fid_int.append(f0)
                    bond_int.extend(bl_valid)

    if len(q_t_int) >= 10:
        q_t_list, q_tp1_list, bond_lens, z_eff_list, step_fids = (
            q_t_int,
            q_tp1_int,
            bond_int,
            z_int,
            fid_int,
        )
    else:
        q_t_list, q_tp1_list, bond_lens, z_eff_list, step_fids = (
            q_t_any,
            q_tp1_any,
            bond_any,
            z_any,
            fid_any,
        )

    r = DEFAULT_R_GRID
    cc_ref = DigitalTwinParams()
    u_cc = morse_u(r, cc_ref.cc_r0, cc_ref.cc_de, cc_ref.cc_alpha)
    f_cc = morse_f(r, cc_ref.cc_r0, cc_ref.cc_de, cc_ref.cc_alpha)

    if len(q_t_list) >= 10:
        qt = np.asarray(q_t_list, dtype=np.float64)
        qtp1 = np.asarray(q_tp1_list, dtype=np.float64)
        dq = qtp1 - qt
        z_mean = float(np.mean(z_eff_list))
        # Centered OU autocorrelation phi = exp(-gamma*dt) to remove static site asymmetry
        q0_c = qt - np.mean(qt, axis=0, keepdims=True)
        q1_c = qtp1 - np.mean(qtp1, axis=0, keepdims=True)
        denom = max(float(np.mean(np.sum(q0_c ** 2, axis=1))), 1e-8)
        phi_ou = float(np.mean(np.sum(q0_c * q1_c, axis=1)) / denom)
        phi_eff = float(np.clip(phi_ou, -0.1, 0.85))

        def _cage_to_k_r0(dq_sub: np.ndarray, b_arr: np.ndarray) -> tuple[float, float]:
            # Increment variance Var(dq) = 2*(1-phi)*Var(q) cancels static site offset q_eq identically
            var_raw = float(np.mean(np.sum(dq_sub ** 2, axis=1))) / max(4.0 * (1.0 - phi_eff), 1e-6)
            var_phys = max(var_raw - (1.0 + 1.0 / max(z_mean, 2.0)) * (sigma_loc_A ** 2), 0.0025)
            k_cage = kbt_eff_eV / var_phys
            k_bond = float(np.clip((2.0 / max(z_mean, 2.0)) * k_cage, 2.5, 22.0))
            r0_est = float(np.clip(np.median(b_arr), 1.42, 1.90)) if len(b_arr) else 1.62
            return r0_est, k_bond

        b_np = np.asarray(bond_lens, dtype=np.float64)
        r0_f, k_f = _cage_to_k_r0(dq, b_np)
        de_f = 3.20
        al_f = float(np.sqrt(k_f / (2.0 * de_f)))

        # Frame bootstrap for (r0, k)
        rng = np.random.default_rng(seed)
        fids_arr = np.asarray(step_fids)
        u_f = np.unique(fids_arr)
        boot_r0, boot_k = [], []
        if len(u_f) >= 4:
            for _ in range(n_bootstrap):
                chosen = rng.choice(u_f, size=len(u_f), replace=True)
                idx_b = np.concatenate([np.where(fids_arr == fid)[0] for fid in chosen])
                if len(idx_b) < 5:
                    continue
                r0_b, k_b = _cage_to_k_r0(dq[idx_b], b_np)
                boot_r0.append(r0_b)
                boot_k.append(k_b)
    else:
        phi_ou = 0.0
        r0_f, de_f, al_f = 1.62, 3.20, 1.40
        k_f = 2.0 * de_f * al_f ** 2
        boot_r0, boot_k = [], []

    # Bootstrapped MSM + Kramers barriers
    msm = build_reversible_msm(train_frames, val_frames=val_frames, kbt_eff_eV=kbt_eff_eV)
    t_mat = np.array(msm["transition_matrix"], dtype=np.float64)
    kramers_barriers_eV = (-kbt_eff_eV * np.log(np.maximum(t_mat, 1e-4))).tolist()

    rng_m = np.random.default_rng(seed + 1)
    pi_boots, fe_boots = [], []
    if len(keys) >= 6:
        for _ in range(n_bootstrap):
            # Sample consecutive frame pairs
            pair_idx = rng_m.choice(len(keys) - 1, size=len(keys) - 1, replace=True)
            sub_f = {}
            for k_i, pid in enumerate(pair_idx):
                sub_f[2 * k_i] = train_frames[keys[pid]]
                sub_f[2 * k_i + 1] = train_frames[keys[pid + 1]]
            m_b = build_reversible_msm(sub_f, kbt_eff_eV=kbt_eff_eV)
            pi_boots.append(m_b["stationary_pi"])
            fe_boots.append(m_b["relative_free_energy_eV"])
    msm["stationary_pi_err"] = np.std(pi_boots, axis=0).tolist() if pi_boots else []
    msm["relative_free_energy_err_eV"] = np.std(fe_boots, axis=0).tolist() if fe_boots else []
    msm["kramers_barriers_eV"] = kramers_barriers_eV

    kramers_arr = np.asarray(kramers_barriers_eV, dtype=np.float64)
    off_diag = kramers_arr[~np.eye(kramers_arr.shape[0], dtype=bool)] if kramers_arr.ndim == 2 and kramers_arr.shape[0] > 1 else kramers_arr
    kramers_mean = float(np.mean(off_diag[np.isfinite(off_diag)])) if len(off_diag) else float("nan")

    return TrackResult(
        track_id="track_F",
        name="OU Cage-Equilibrium + Boot MSM (v2)",
        dataset=dataset_name,
        is_3d_deprojected=False,
        temperature_free=False,
        variant="v2",
        r_grid_A=r,
        u_sic_eV=morse_u(r, r0_f, de_f, al_f),
        f_sic_eV_A=morse_f(r, r0_f, de_f, al_f),
        u_cc_eV=u_cc,
        f_cc_eV_A=f_cc,
        r0_sic_A=r0_f,
        k_sic_eV_A2=k_f,
        de_sic_eV=de_f,
        fmax_sic_eV_A=float(0.5 * de_f * al_f),
        r0_cc_A=cc_ref.cc_r0,
        k_cc_eV_A2=float(2.0 * cc_ref.cc_de * cc_ref.cc_alpha ** 2),
        de_cc_eV=cc_ref.cc_de,
        kbt_eff_eV=kbt_eff_eV,
        r0_sic_err_A=float(np.std(boot_r0)) if boot_r0 else None,
        k_sic_err_eV_A2=float(np.std(boot_k)) if boot_k else None,
        extras={
            "n_ou_steps": len(q_t_list),
            "ou_autocorrelation_phi": phi_ou,
            "kramers_mean_eV": kramers_mean,
            "msm": msm,
            "refinement_notes": "Replaced naive finite-dt drift fit with Ornstein-Uhlenbeck cage-variance stiffness & bootstrapped MSM barriers.",
        },
    )


def run_track_f_v3(
    train_frames: dict[int, dict[str, np.ndarray]],
    val_frames: dict[int, dict[str, np.ndarray]],
    dataset_name: str,
    kbt_eff_eV: float,
    sigma_loc_A: float = 0.038,
    n_bootstrap: int = 30,
    seed: int = 42,
) -> TrackResult:
    """Run Track F v3: JAX Hessian cage-compliance calibrated OU estimator + continuous-time MSM."""
    c_cage = compute_sic3_cage_compliance_factor()
    res_v2 = run_track_f_v2(
        train_frames,
        val_frames,
        dataset_name,
        kbt_eff_eV=kbt_eff_eV,
        sigma_loc_A=sigma_loc_A,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )

    # Calibrate OU cage stiffness by collective C-neighbor co-relaxation compliance
    k_raw = float(res_v2.k_sic_eV_A2)
    k_cal = float(np.clip(k_raw / max(c_cage, 0.15), 4.0, 24.0))
    k_err_cal = (
        float(res_v2.k_sic_err_eV_A2 / max(c_cage, 0.15))
        if res_v2.k_sic_err_eV_A2 is not None
        else None
    )
    de_f = float(res_v2.de_sic_eV)
    al_cal = float(np.sqrt(k_cal / (2.0 * de_f)))
    r0_f = float(res_v2.r0_sic_A)
    r = DEFAULT_R_GRID

    # Extract continuous-time Markov transition generator K (1/s) from T(dt) via logm eigen-decomposition
    msm = dict(res_v2.extras.get("msm", {}))
    t_mat = np.asarray(msm.get("transition_matrix", [[1.0]]), dtype=np.float64)
    eig_w, eig_v = np.linalg.eig(t_mat)
    # Spectral clamping avoids negative real eigenvalues from finite-sample counts
    log_w = np.log(np.clip(np.real(eig_w), 0.05, 1.0)) / FRAME_DT_S
    k_gen = np.real(eig_v @ np.diag(log_w) @ np.linalg.pinv(eig_v))
    msm["generator_rates_inv_s"] = k_gen.tolist()

    return TrackResult(
        track_id="track_F",
        name="Compliance-Calibrated OU + CT-MSM (v3)",
        dataset=dataset_name,
        is_3d_deprojected=False,
        temperature_free=False,
        variant="v3",
        r_grid_A=r,
        u_sic_eV=morse_u(r, r0_f, de_f, al_cal),
        f_sic_eV_A=morse_f(r, r0_f, de_f, al_cal),
        u_cc_eV=res_v2.u_cc_eV,
        f_cc_eV_A=res_v2.f_cc_eV_A,
        r0_sic_A=r0_f,
        k_sic_eV_A2=k_cal,
        de_sic_eV=de_f,
        fmax_sic_eV_A=float(0.5 * de_f * al_cal),
        r0_cc_A=res_v2.r0_cc_A,
        k_cc_eV_A2=res_v2.k_cc_eV_A2,
        de_cc_eV=res_v2.de_cc_eV,
        kbt_eff_eV=kbt_eff_eV,
        r0_sic_err_A=res_v2.r0_sic_err_A,
        k_sic_err_eV_A2=k_err_cal,
        extras={
            "n_ou_steps": res_v2.extras.get("n_ou_steps"),
            "ou_autocorrelation_phi": res_v2.extras.get("ou_autocorrelation_phi"),
            "cage_compliance_factor": c_cage,
            "k_uncalibrated_v2": k_raw,
            "kramers_mean_eV": res_v2.extras.get("kramers_mean_eV"),
            "msm": msm,
            "refinement_notes": "Divided OU cage stiffness by exact JAX 3D Hessian collective C-cage compliance factor + added continuous-time Markov generator K = log(T)/dt.",
        },
    )
