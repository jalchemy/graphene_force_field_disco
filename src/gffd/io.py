"""Data loading and persistence helpers for raw and refined STEM datasets."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def load_raw_stem_dataset(
    data_dir: Path | str = "project_info/data",
) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    """Load the raw HAADF-STEM image stack and per-frame coordinate dictionary.

    Args:
        data_dir: Directory containing `3DStack13-1-exp.npy` and `3DStack13-1-coord.npy`.

    Returns:
        stem_stack: Array of shape (T, H, W) float32 in [0, 1].
        coords_by_frame: Dict mapping frame index (0..49) to (N_t, 3) [row, col, class].
    """
    base = Path(data_dir)
    exp_path = base / "3DStack13-1-exp.npy"
    coord_path = base / "3DStack13-1-coord.npy"

    stem_raw = np.load(exp_path)
    if stem_raw.ndim == 4 and stem_raw.shape[-1] == 1:
        stem_stack = stem_raw[..., 0].astype(np.float32)
    else:
        stem_stack = stem_raw.astype(np.float32)

    coord_obj = np.load(coord_path, allow_pickle=True)[()]
    coords_by_frame = {
        int(k): np.asarray(v, dtype=np.float64) for k, v in sorted(coord_obj.items())
    }
    return stem_stack, coords_by_frame


def save_refined_dataset(
    output_path: Path | str,
    frame_records: dict[int, dict[str, np.ndarray]],
    metadata: dict[str, Any],
) -> None:
    """Save refined per-frame arrays and global metadata into a single compressed .npz file."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {"metadata_json": np.array(json.dumps(metadata))}
    for fidx, rec in sorted(frame_records.items()):
        for key, arr in rec.items():
            payload[f"f{fidx:03d}_{key}"] = np.asarray(arr)
    np.savez_compressed(out, **payload)


def load_refined_dataset(
    path: Path | str,
) -> tuple[dict[int, dict[str, np.ndarray]], dict[str, Any]]:
    """Load refined per-frame arrays and metadata saved by `save_refined_dataset`."""
    data = np.load(path, allow_pickle=False)
    metadata = json.loads(str(data["metadata_json"].item()))
    frame_records: dict[int, dict[str, np.ndarray]] = {}
    for key in data.files:
        if key == "metadata_json":
            continue
        prefix, field = key.split("_", 1)
        fidx = int(prefix[1:])
        frame_records.setdefault(fidx, {})[field] = data[key]
    return frame_records, metadata
