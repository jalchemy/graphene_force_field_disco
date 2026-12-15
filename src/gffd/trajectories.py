"""Multi-frame drift-registered atom tracking, MSD, and motif transition dynamics."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from gffd.compute import FRAME_DT_S
from gffd.motifs import MOTIF_NAMES


def track_si_trajectories(
    frame_records: dict[int, dict[str, np.ndarray]],
    motif_ids_by_frame: dict[int, np.ndarray],
    max_match_dist_A: float = 2.5,
    jump_threshold_A: float = 0.60,
) -> dict[str, Any]:
    """Track Si atoms across consecutive drift-registered frames using Hungarian assignment."""
    frames = sorted(frame_records.keys())
    si_motifs = [10, 11, 12, 13, 14, 15]
    motif_to_idx = {m: i for i, m in enumerate(si_motifs)}
    trans_matrix = np.zeros((len(si_motifs), len(si_motifs)), dtype=np.int64)

    # Track storage: each track is list of (frame, pos_A, motif_id)
    active_tracks: list[list[tuple[int, np.ndarray, int]]] = []
    finished_tracks: list[list[tuple[int, np.ndarray, int]]] = []
    step_displacements: list[float] = []

    def _get_si(fidx: int):
        rec = frame_records[fidx]
        m = rec["species"] == 1
        return rec["pos_A"][m], motif_ids_by_frame[fidx][m]

    p0, m0 = _get_si(frames[0])
    for pos, mid in zip(p0, m0):
        active_tracks.append([(frames[0], pos, int(mid))])

    for fidx in frames[1:]:
        p_curr, m_curr = _get_si(fidx)
        if not active_tracks:
            for pos, mid in zip(p_curr, m_curr):
                active_tracks.append([(fidx, pos, int(mid))])
            continue
        if len(p_curr) == 0:
            finished_tracks.extend(active_tracks)
            active_tracks = []
            continue

        prev_pos = np.array([tr[-1][1] for tr in active_tracks])
        cost = np.linalg.norm(prev_pos[:, None, :] - p_curr[None, :, :], axis=-1)
        # Penalize impossibly large jumps with a large dummy cost
        big = 1e6
        cost_masked = np.where(cost <= max_match_dist_A, cost, big)
        row_ind, col_ind = linear_sum_assignment(cost_masked)

        matched_tracks = set()
        matched_curr = set()
        for r, c in zip(row_ind, col_ind):
            d = float(cost[r, c])
            if d <= max_match_dist_A:
                matched_tracks.add(int(r))
                matched_curr.add(int(c))
                prev_m = active_tracks[r][-1][2]
                curr_m = int(m_curr[c])
                trans_matrix[motif_to_idx[prev_m], motif_to_idx[curr_m]] += 1
                step_displacements.append(d)
                active_tracks[r].append((fidx, p_curr[c], curr_m))

        new_active = []
        for r, tr in enumerate(active_tracks):
            if r in matched_tracks:
                new_active.append(tr)
            else:
                finished_tracks.append(tr)
        for c in range(len(p_curr)):
            if c not in matched_curr:
                new_active.append([(fidx, p_curr[c], int(m_curr[c]))])
        active_tracks = new_active

    all_tracks = finished_tracks + active_tracks
    track_lengths = np.array([len(tr) for tr in all_tracks], dtype=np.int32)
    steps_arr = np.asarray(step_displacements, dtype=np.float64)

    # Mean squared displacement across lag k=1..10 frames
    max_lag = min(10, len(frames) - 1)
    msd_lags = []
    for lag in range(1, max_lag + 1):
        sq_disp = []
        for tr in all_tracks:
            if len(tr) <= lag:
                continue
            for idx in range(len(tr) - lag):
                if tr[idx + lag][0] - tr[idx][0] == lag:
                    sq_disp.append(float(np.sum((tr[idx + lag][1] - tr[idx][1]) ** 2)))
        msd_lags.append(
            {
                "lag_frames": lag,
                "lag_seconds": float(lag * FRAME_DT_S),
                "n_pairs": len(sq_disp),
                "msd_A2": float(np.mean(sq_disp)) if sq_disp else float("nan"),
            }
        )

    n_jitter = int(np.sum(steps_arr < jump_threshold_A))
    n_jump = int(np.sum(steps_arr >= jump_threshold_A))

    return {
        "n_tracks_total": len(all_tracks),
        "track_length_median": float(np.median(track_lengths)) if len(track_lengths) else 0.0,
        "track_length_max": int(np.max(track_lengths)) if len(track_lengths) else 0,
        "n_matched_steps": len(steps_arr),
        "step_disp_median_A": float(np.median(steps_arr)) if len(steps_arr) else float("nan"),
        "step_disp_mean_A": float(np.mean(steps_arr)) if len(steps_arr) else float("nan"),
        "step_disp_p90_A": float(np.quantile(steps_arr, 0.90)) if len(steps_arr) else float("nan"),
        "step_displacements_A": steps_arr.tolist(),
        "n_quasi_static_jitter_steps": n_jitter,
        "n_discrete_jump_steps": n_jump,
        "jump_fraction": float(n_jump / max(len(steps_arr), 1)),
        "jump_threshold_A": jump_threshold_A,
        "msd_curve": msd_lags,
        "transition_motifs": [MOTIF_NAMES[m] for m in si_motifs],
        "transition_counts": trans_matrix.tolist(),
    }
