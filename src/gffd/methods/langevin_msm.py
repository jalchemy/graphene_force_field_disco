"""Track F: Overdamped Langevin trajectory force matching & reversible Markov State Model."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import least_squares, linear_sum_assignment
from scipy.spatial import cKDTree

from gffd.compute import FRAME_DT_S
from gffd.digital_twin import DigitalTwinParams
from gffd.methods.base import DEFAULT_R_GRID, TrackResult, morse_f, morse_u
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
