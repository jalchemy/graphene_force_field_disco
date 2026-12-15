"""Bond-graph construction, motif classification, and hole-corrected 2D partial RDFs."""

from __future__ import annotations

from collections import Counter
from typing import Any

import networkx as nx
import numpy as np
from scipy.ndimage import binary_dilation
from scipy.spatial import cKDTree

MOTIF_NAMES: dict[int, str] = {
    0: "C_bulk_sp2",
    1: "C_near_Si",
    2: "C_defect_ring",
    3: "C_edge_or_other",
    10: "Si_C3_interior",
    11: "Si_C4_interior",
    12: "Si_C2_edge",
    13: "Si_C1_edge",
    14: "Si_dimer_cluster",
    15: "Si_isolated_or_noisy",
}


def build_bond_graph(
    pos_A: np.ndarray,
    species: np.ndarray,
    r_min: float = 0.70,
    r_cc: float = 1.85,
    r_sic: float = 2.15,
    r_sisi: float = 2.65,
) -> nx.Graph:
    """Construct an undirected atomic bonding graph from 2D/3D Angstrom coordinates."""
    g = nx.Graph()
    for i in range(len(pos_A)):
        g.add_node(int(i), species=int(species[i]), pos=pos_A[i])

    max_cut = max(r_cc, r_sic, r_sisi)
    tree = cKDTree(pos_A)
    pairs = tree.query_pairs(r=max_cut, output_type="ndarray")
    if len(pairs) == 0:
        return g

    diffs = pos_A[pairs[:, 1]] - pos_A[pairs[:, 0]]
    dists = np.linalg.norm(diffs, axis=1)

    for (i, j), d in zip(pairs, dists):
        if d < r_min:
            continue
        si, sj = int(species[i]), int(species[j])
        if si == 0 and sj == 0:
            cut = r_cc
        elif si != sj:
            cut = r_sic
        else:
            cut = r_sisi
        if d <= cut:
            g.add_edge(int(i), int(j), dist=float(d))
    return g


def _find_planar_rings(
    graph: nx.Graph,
    pos_A: np.ndarray,
    max_ring_size: int = 10,
) -> list[list[int]]:
    """Find all interior atomic rings (up to `max_ring_size`) in O(E) via planar half-edge walking."""
    if graph.number_of_edges() == 0:
        return []

    # Sort each vertex's neighbors counterclockwise by 2D angle
    cw_prev: dict[tuple[int, int], int] = {}
    for v in graph.nodes():
        nbrs = list(graph.neighbors(v))
        if len(nbrs) < 2:
            continue
        ang = np.arctan2(pos_A[nbrs, 1] - pos_A[v, 1], pos_A[nbrs, 0] - pos_A[v, 0])
        order = np.argsort(ang)
        sorted_nbrs = [nbrs[idx] for idx in order]
        k = len(sorted_nbrs)
        for idx, u in enumerate(sorted_nbrs):
            # Arriving along (u -> v), turn sharpest right (previous CCW neighbor) to trace CCW interior face
            cw_prev[(u, v)] = sorted_nbrs[(idx - 1) % k]

    visited: set[tuple[int, int]] = set()
    rings: list[list[int]] = []
    for u, v in graph.edges():
        for start_edge in ((u, v), (v, u)):
            if start_edge in visited or start_edge not in cw_prev:
                continue
            face: list[int] = []
            curr = start_edge
            ok = True
            while curr not in visited:
                visited.add(curr)
                face.append(curr[0])
                nxt_v = cw_prev.get(curr)
                if nxt_v is None:
                    ok = False
                    break
                curr = (curr[1], nxt_v)
                if len(face) > max_ring_size + 2:
                    ok = False
                    break
            if ok and curr == start_edge and 3 <= len(face) <= max_ring_size:
                # Positive shoelace area distinguishes interior faces from outer/hole boundaries
                pts = pos_A[face, :2]
                x, y = pts[:, 0], pts[:, 1]
                area2 = float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
                if area2 > 0.0:
                    rings.append(face)
    return rings


def classify_frame_motifs(
    pos_A: np.ndarray,
    species: np.ndarray,
    si_quality_ok: np.ndarray | None = None,
    r_cc: float = 1.85,
    r_sic: float = 2.15,
    r_sisi: float = 2.65,
    second_shell_min: float = 2.15,
    second_shell_max: float = 3.55,
) -> dict[str, Any]:
    """Classify every C and Si atom in a frame into chemically distinct structural motifs."""
    n = len(pos_A)
    if si_quality_ok is None:
        si_quality_ok = np.ones(n, dtype=bool)

    graph = build_bond_graph(pos_A, species, r_cc=r_cc, r_sic=r_sic, r_sisi=r_sisi)
    cycles = _find_planar_rings(graph, pos_A, max_ring_size=10)
    non_hex_nodes: set[int] = set()
    ring_size_counts: Counter[int] = Counter()
    for cyc in cycles:
        sz = len(cyc)
        if 3 <= sz <= 10:
            ring_size_counts[sz] += 1
        if sz in (4, 5, 7, 8):
            non_hex_nodes.update(cyc)

    # Precompute C-atom KDTree for 2nd-shell interior vs edge check around Si
    c_mask = species == 0
    c_pos = pos_A[c_mask]
    c_tree = cKDTree(c_pos) if len(c_pos) else None

    motif_ids = np.zeros(n, dtype=np.int32)
    cn_c = np.zeros(n, dtype=np.int32)
    cn_si = np.zeros(n, dtype=np.int32)

    for i in range(n):
        nbrs = list(graph.neighbors(i))
        nc = sum(1 for nb in nbrs if species[nb] == 0)
        nsi = sum(1 for nb in nbrs if species[nb] == 1)
        cn_c[i] = nc
        cn_si[i] = nsi

        if species[i] == 0:
            if nsi >= 1:
                motif_ids[i] = 1  # C_near_Si
            elif (nc + nsi) == 3 and (i not in non_hex_nodes):
                motif_ids[i] = 0  # C_bulk_sp2
            elif (nc + nsi) == 3 and (i in non_hex_nodes):
                motif_ids[i] = 2  # C_defect_ring
            else:
                motif_ids[i] = 3  # C_edge_or_other
        else:
            if not si_quality_ok[i] or nc == 0 or nc >= 5:
                motif_ids[i] = 15  # Si_isolated_or_noisy
            elif nsi >= 1:
                motif_ids[i] = 14  # Si_dimer_cluster
            elif nc == 4:
                motif_ids[i] = 11  # Si_C4_interior
            elif nc == 3:
                # Verify interior vs edge via 2nd-shell C neighbor count
                n2 = 0
                if c_tree is not None:
                    n_lt_max = len(c_tree.query_ball_point(pos_A[i], r=second_shell_max))
                    n_lt_min = len(c_tree.query_ball_point(pos_A[i], r=second_shell_min))
                    n2 = n_lt_max - n_lt_min
                motif_ids[i] = 10 if n2 >= 5 else 12
            elif nc == 2:
                motif_ids[i] = 12  # Si_C2_edge
            elif nc == 1:
                motif_ids[i] = 13  # Si_C1_edge
            else:
                motif_ids[i] = 15

    # Extract Si-C and C-C bond lengths & C-Si-C angles by Si motif
    sic_bonds_by_motif: dict[str, list[float]] = {
        "Si_C3_interior": [],
        "Si_C4_interior": [],
        "Si_C2_edge": [],
        "Si_C1_edge": [],
    }
    csc_angles_by_motif: dict[str, list[float]] = {
        "Si_C3_interior": [],
        "Si_C4_interior": [],
        "Si_C2_edge": [],
    }
    cc_bulk_bonds: list[float] = []
    cc_near_si_bonds: list[float] = []

    for u, v, data in graph.edges(data=True):
        d = data["dist"]
        su, sv = int(species[u]), int(species[v])
        if su == 0 and sv == 0:
            if motif_ids[u] == 0 and motif_ids[v] == 0:
                cc_bulk_bonds.append(d)
            elif motif_ids[u] == 1 or motif_ids[v] == 1:
                cc_near_si_bonds.append(d)

    for i in np.where(species == 1)[0]:
        m_name = MOTIF_NAMES[int(motif_ids[i])]
        c_nbrs = [nb for nb in graph.neighbors(int(i)) if species[nb] == 0]
        if m_name in sic_bonds_by_motif:
            for nb in c_nbrs:
                sic_bonds_by_motif[m_name].append(float(graph[int(i)][nb]["dist"]))
        if m_name in csc_angles_by_motif and len(c_nbrs) >= 2:
            vecs = pos_A[c_nbrs] - pos_A[i]
            vecs = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)
            for a in range(len(c_nbrs)):
                for b in range(a + 1, len(c_nbrs)):
                    cos_t = float(np.clip(np.dot(vecs[a], vecs[b]), -1.0, 1.0))
                    csc_angles_by_motif[m_name].append(float(np.degrees(np.arccos(cos_t))))

    return {
        "motif_ids": motif_ids,
        "cn_c": cn_c,
        "cn_si": cn_si,
        "ring_counts": dict(ring_size_counts),
        "sic_bonds_by_motif": sic_bonds_by_motif,
        "csc_angles_by_motif": csc_angles_by_motif,
        "cc_bulk_bonds": cc_bulk_bonds,
        "cc_near_si_bonds": cc_near_si_bonds,
    }


def _estimate_occupied_sheet_area_and_overlap(
    pos_A: np.ndarray,
    r_centers: np.ndarray,
    grid_step_A: float = 0.4,
    atom_radius_A: float = 2.0,
) -> tuple[float, np.ndarray]:
    """Estimate occupied graphene sheet area and radial mask self-overlap correction f(r)
    using FFT autocorrelation of the 2D occupied-sheet mask (handles holes + FOV edges).
    """
    xy_min = pos_A.min(axis=0) - atom_radius_A - 1.0
    xy_max = pos_A.max(axis=0) + atom_radius_A + 1.0
    nx_g = int(np.ceil((xy_max[0] - xy_min[0]) / grid_step_A)) + 1
    ny_g = int(np.ceil((xy_max[1] - xy_min[1]) / grid_step_A)) + 1

    mask = np.zeros((nx_g, ny_g), dtype=bool)
    ix = np.clip(np.rint((pos_A[:, 0] - xy_min[0]) / grid_step_A).astype(int), 0, nx_g - 1)
    iy = np.clip(np.rint((pos_A[:, 1] - xy_min[1]) / grid_step_A).astype(int), 0, ny_g - 1)
    mask[ix, iy] = True

    rad_px = int(np.ceil(atom_radius_A / grid_step_A))
    yy, xx = np.mgrid[-rad_px : rad_px + 1, -rad_px : rad_px + 1]
    struct = (xx ** 2 + yy ** 2) <= (atom_radius_A / grid_step_A) ** 2
    occ = binary_dilation(mask, structure=struct).astype(np.float64)

    area_A2 = float(np.sum(occ) * (grid_step_A ** 2))
    # FFT autocorrelation of occ gives area overlap at displacement (dx, dy)
    pad_x, pad_y = 2 * nx_g, 2 * ny_g
    f_occ = np.fft.rfft2(occ, s=(pad_x, pad_y))
    ac = np.fft.irfft2(f_occ * np.conj(f_occ), s=(pad_x, pad_y))
    ac = np.fft.fftshift(ac) / max(np.sum(occ), 1.0)

    cx, cy = pad_x // 2, pad_y // 2
    dx = (np.arange(pad_x) - cx) * grid_step_A
    dy = (np.arange(pad_y) - cy) * grid_step_A
    rr = np.hypot(dx[:, None], dy[None, :])

    dr = r_centers[1] - r_centers[0] if len(r_centers) > 1 else 0.2
    r_start = r_centers[0] - 0.5 * dr
    bin_idx = np.floor((rr - r_start) / dr).astype(np.int64)
    valid = (bin_idx >= 0) & (bin_idx < len(r_centers))
    b_flat = bin_idx[valid]
    ac_flat = ac[valid]
    sum_ac = np.bincount(b_flat, weights=ac_flat, minlength=len(r_centers))
    cnt_ac = np.bincount(b_flat, minlength=len(r_centers))
    f_overlap = np.where(cnt_ac > 0, np.maximum(sum_ac / np.maximum(cnt_ac, 1), 0.05), 1.0)

    return area_A2, f_overlap


def compute_partial_rdf_2d(
    frames_pos_A: list[np.ndarray],
    frames_species: list[np.ndarray],
    r_min: float = 0.5,
    r_max: float = 9.0,
    dr: float = 0.04,
    si_quality_masks: list[np.ndarray] | None = None,
    grid_step_A: float = 0.6,
) -> dict[str, np.ndarray]:
    """Compute hole- and boundary-corrected 2D partial RDFs g_CC(r), g_SiC(r), g_SiSi(r)."""
    edges = np.arange(r_min, r_max + dr, dr)
    r_centers = 0.5 * (edges[:-1] + edges[1:])
    shell_area = 2.0 * np.pi * r_centers * dr

    counts_cc = np.zeros_like(r_centers)
    counts_sic = np.zeros_like(r_centers)
    counts_sisi = np.zeros_like(r_centers)

    norm_cc = np.zeros_like(r_centers)
    norm_sic = np.zeros_like(r_centers)
    norm_sisi = np.zeros_like(r_centers)

    for idx, (pos, sp) in enumerate(zip(frames_pos_A, frames_species)):
        q_ok = si_quality_masks[idx] if si_quality_masks is not None else np.ones(len(sp), dtype=bool)
        c_pos = pos[sp == 0]
        si_pos = pos[(sp == 1) & q_ok]
        area_A2, f_ov = _estimate_occupied_sheet_area_and_overlap(
            pos[:, :2], r_centers, grid_step_A=grid_step_A
        )

        if len(c_pos) >= 2:
            tc = cKDTree(c_pos)
            pc = tc.query_pairs(r=r_max, output_type="ndarray")
            if len(pc):
                dc = np.linalg.norm(c_pos[pc[:, 1]] - c_pos[pc[:, 0]], axis=1)
                h_cc, _ = np.histogram(dc, bins=edges)
                # Each undirected pair contributes 2 ordered pairs
                counts_cc += 2.0 * h_cc
            rho_c = len(c_pos) / max(area_A2, 1.0)
            norm_cc += len(c_pos) * rho_c * shell_area * f_ov

        if len(si_pos) >= 1 and len(c_pos) >= 1:
            tc = cKDTree(c_pos)
            dists_sic = []
            for s in si_pos:
                nbrs = tc.query_ball_point(s, r=r_max)
                if nbrs:
                    dists_sic.append(np.linalg.norm(c_pos[nbrs] - s[None, :], axis=1))
            if dists_sic:
                h_sic, _ = np.histogram(np.concatenate(dists_sic), bins=edges)
                counts_sic += h_sic
            rho_c = len(c_pos) / max(area_A2, 1.0)
            norm_sic += len(si_pos) * rho_c * shell_area * f_ov

        if len(si_pos) >= 2:
            ts = cKDTree(si_pos)
            ps = ts.query_pairs(r=r_max, output_type="ndarray")
            if len(ps):
                ds = np.linalg.norm(si_pos[ps[:, 1]] - si_pos[ps[:, 0]], axis=1)
                h_ss, _ = np.histogram(ds, bins=edges)
                counts_sisi += 2.0 * h_ss
            rho_si = len(si_pos) / max(area_A2, 1.0)
            norm_sisi += len(si_pos) * rho_si * shell_area * f_ov

    g_cc = np.divide(counts_cc, norm_cc, out=np.zeros_like(counts_cc), where=norm_cc > 0)
    g_sic = np.divide(counts_sic, norm_sic, out=np.zeros_like(counts_sic), where=norm_sic > 0)
    g_sisi = np.divide(counts_sisi, norm_sisi, out=np.zeros_like(counts_sisi), where=norm_sisi > 0)

    return {
        "r_A": r_centers,
        "edges_A": edges,
        "g_cc": g_cc,
        "g_sic": g_sic,
        "g_sisi": g_sisi,
        "counts_cc": counts_cc,
        "counts_sic": counts_sic,
        "counts_sisi": counts_sisi,
    }


def summarize_motif_statistics(
    frame_records: dict[int, dict[str, np.ndarray]],
    train_frames: tuple[int, ...] = tuple(range(35)),
    val_frames: tuple[int, ...] = tuple(range(35, 50)),
) -> tuple[dict[int, np.ndarray], dict[str, Any]]:
    """Run motif classification across all frames and compute split-aware structural summaries."""
    motif_ids_by_frame: dict[int, np.ndarray] = {}
    motif_counts_all: Counter[str] = Counter()
    ring_counts_all: Counter[int] = Counter()

    sic_bonds_pool: dict[str, list[float]] = {
        "Si_C3_interior": [],
        "Si_C4_interior": [],
        "Si_C2_edge": [],
        "Si_C1_edge": [],
    }
    csc_angles_pool: dict[str, list[float]] = {
        "Si_C3_interior": [],
        "Si_C4_interior": [],
        "Si_C2_edge": [],
    }
    cc_bulk_pool: list[float] = []
    cc_near_si_pool: list[float] = []

    for fidx in sorted(frame_records.keys()):
        rec = frame_records[fidx]
        res = classify_frame_motifs(
            rec["pos_A"],
            rec["species"],
            si_quality_ok=rec["si_quality_ok"],
        )
        motif_ids_by_frame[fidx] = res["motif_ids"]
        for mid, cnt in zip(*np.unique(res["motif_ids"], return_counts=True)):
            motif_counts_all[MOTIF_NAMES[int(mid)]] += int(cnt)
        for rsz, cnt in res["ring_counts"].items():
            ring_counts_all[int(rsz)] += int(cnt)
        for k, vals in res["sic_bonds_by_motif"].items():
            sic_bonds_pool[k].extend(vals)
        for k, vals in res["csc_angles_by_motif"].items():
            csc_angles_pool[k].extend(vals)
        cc_bulk_pool.extend(res["cc_bulk_bonds"])
        cc_near_si_pool.extend(res["cc_near_si_bonds"])

    def _stats(arr_list: list[float]) -> dict[str, float]:
        if not arr_list:
            return {"count": 0, "median": float("nan"), "mean": float("nan"), "std": float("nan")}
        a = np.asarray(arr_list, dtype=np.float64)
        return {
            "count": len(a),
            "median": float(np.median(a)),
            "mean": float(np.mean(a)),
            "std": float(np.std(a)),
            "q25": float(np.quantile(a, 0.25)),
            "q75": float(np.quantile(a, 0.75)),
        }

    # Compute partial RDFs on full, train (0..34), and held-out (35..49) splits
    def _rdf_for_split(indices: tuple[int, ...]) -> dict[str, np.ndarray]:
        return compute_partial_rdf_2d(
            [frame_records[f]["pos_A"] for f in indices],
            [frame_records[f]["species"] for f in indices],
            si_quality_masks=[frame_records[f]["si_quality_ok"] for f in indices],
        )

    all_indices = tuple(sorted(frame_records.keys()))
    rdf_all = _rdf_for_split(all_indices)
    rdf_train = _rdf_for_split(tuple(f for f in train_frames if f in frame_records))
    rdf_val = _rdf_for_split(tuple(f for f in val_frames if f in frame_records))

    summary = {
        "motif_counts": dict(motif_counts_all),
        "ring_counts": {str(k): v for k, v in sorted(ring_counts_all.items())},
        "cc_bulk_bond_stats_A": _stats(cc_bulk_pool),
        "cc_near_si_bond_stats_A": _stats(cc_near_si_pool),
        "sic_bond_stats_A": {k: _stats(v) for k, v in sic_bonds_pool.items()},
        "csc_angle_stats_deg": {k: _stats(v) for k, v in csc_angles_pool.items()},
        "rdf_all": {k: v.tolist() for k, v in rdf_all.items()},
        "rdf_train": {k: v.tolist() for k, v in rdf_train.items()},
        "rdf_val": {k: v.tolist() for k, v in rdf_val.items()},
    }
    return motif_ids_by_frame, summary
