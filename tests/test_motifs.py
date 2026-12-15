"""Tests for graphene bonding graph and motif classification."""

import numpy as np

from gffd.motifs import MOTIF_NAMES, classify_frame_motifs


def _make_honeycomb(nx=6, ny=6, a=1.42):
    a1 = np.array([np.sqrt(3.0) * a, 0.0])
    a2 = np.array([0.5 * np.sqrt(3.0) * a, 1.5 * a])
    pts = []
    for ix in range(nx):
        for iy in range(ny):
            o = ix * a1 + iy * a2
            pts.append(o)
            pts.append(o + np.array([0.0, a]))
    pos = np.array(pts, dtype=np.float64)
    pos -= pos.mean(axis=0)
    return pos


def test_pristine_interior_classified_as_bulk_sp2():
    pos = _make_honeycomb(7, 7)
    sp = np.zeros(len(pos), dtype=np.int32)
    out = classify_frame_motifs(pos, sp)
    r = np.linalg.norm(pos, axis=1)
    interior = r < 4.5
    assert np.all(out["motif_ids"][interior] == 0)
    assert np.all(out["cn_c"][interior] == 3)
    assert out["ring_counts"].get(6, 0) >= 10


def test_substitutional_si_c3_and_divacancy_si_c4_classified():
    pos = _make_honeycomb(7, 7)
    sp = np.zeros(len(pos), dtype=np.int32)

    # Interior Si-C3 site
    center_idx = int(np.argmin(np.linalg.norm(pos - np.array([-2.0, -2.0]), axis=1)))
    sp[center_idx] = 1

    # Interior Si-C4 divacancy site
    c4_a = int(np.argmin(np.linalg.norm(pos - np.array([3.0, 2.0]), axis=1)))
    d_a = np.linalg.norm(pos - pos[c4_a], axis=1)
    c4_b = int(np.where((d_a > 0.5) & (d_a < 1.6))[0][0])
    mid = 0.5 * (pos[c4_a] + pos[c4_b])
    pos[c4_a] = mid
    sp[c4_a] = 1
    d_mid = np.linalg.norm(pos - mid, axis=1)
    for nb in np.where((d_mid > 1.0) & (d_mid < 2.2))[0]:
        if nb not in (c4_a, c4_b):
            pos[nb] = mid + 0.90 * (pos[nb] - mid)

    keep = np.ones(len(pos), dtype=bool)
    keep[c4_b] = False
    pos = pos[keep]
    sp = sp[keep]

    out = classify_frame_motifs(pos, sp)
    si_motifs = {MOTIF_NAMES[int(m)] for m in out["motif_ids"][sp == 1]}
    assert "Si_C3_interior" in si_motifs
    assert "Si_C4_interior" in si_motifs
