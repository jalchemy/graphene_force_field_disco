"""Real-time STEM learning visualisations (HTML player, GIF, storyboard PNG) and Track D v4 plots."""

from __future__ import annotations

import base64
import io
import itertools
import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from gffd.methods.base import morse_u
from gffd.methods.eshelby_bondorder import morse_bo_u


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 140,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "font.size": 9.0,
        }
    )


def _encode_haadf_slice_b64(img2d: np.ndarray, size_px: int = 128) -> str:
    """Contrast-normalize a smoothed HAADF slice to an embedded grayscale PNG data URI."""
    lo, hi = float(np.quantile(img2d, 0.02)), float(np.quantile(img2d, 0.995))
    scaled = np.clip((img2d - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    u8 = (scaled * 255.0).astype(np.uint8)
    pil = Image.fromarray(u8, mode="L").resize((size_px, size_px), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    pil.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _build_frame_visual_payload(
    train_frames: dict[int, dict[str, np.ndarray]],
    streaming_out: dict[str, Any],
    haadf_stack: np.ndarray | None = None,
    fov_A: float = 80.36,
) -> list[dict[str, Any]]:
    """Build compact per-frame atomic coordinates, motif highlights, and Eshelby strain vectors."""
    payload: list[dict[str, Any]] = []
    per_frame_sites = streaming_out["per_frame_sites"]
    for fidx in streaming_out["frame_indices"]:
        rec = train_frames[fidx]
        pos = rec["pos_A"]
        sp = rec["species"]
        mids = rec["motif_id"]

        # Center positions on frame bounding median mapped to [0, fov_A] if needed
        c_pts = np.round(pos[sp == 0], 2).tolist()
        si_items = []
        for idx in np.where(sp == 1)[0]:
            si_items.append([round(float(pos[idx, 0]), 2), round(float(pos[idx, 1]), 2), int(mids[idx])])

        arrows = []
        for site in per_frame_sites.get(fidx, []):
            si_p = site["si_pos_A"]
            r_id = site["r_ideal"]
            u_d = site["u_disp"]
            rn = np.linalg.norm(r_id, axis=1)
            sel = (rn >= 1.2) & (rn <= 4.6)
            for rp, uv in zip(r_id[sel], u_d[sel]):
                p0 = si_p + rp
                arrows.append(
                    [
                        round(float(p0[0]), 2),
                        round(float(p0[1]), 2),
                        round(float(uv[0]), 3),
                        round(float(uv[1]), 3),
                        site["motif"],
                    ]
                )

        bg_uri = ""
        if haadf_stack is not None and fidx < len(haadf_stack):
            sl = haadf_stack[fidx, :, :, 0] if haadf_stack.ndim == 4 else haadf_stack[fidx]
            bg_uri = _encode_haadf_slice_b64(sl.T, size_px=128)

        payload.append(
            {
                "frame": int(fidx),
                "fov_A": float(max(np.max(pos[:, 0]), np.max(pos[:, 1]), fov_A)),
                "c_pts": c_pts,
                "si_pts": si_items,
                "arrows": arrows,
                "bg_uri": bg_uri,
            }
        )
    return payload


def plot_track_d_v4_realtime_storyboard(
    streaming_out: dict[str, Any],
    train_frames: dict[int, dict[str, np.ndarray]],
    ea_ref: dict[str, Any],
    out_path: Path,
) -> None:
    """Create 6-panel publication figure showing real-time STEM learning across Frames 1..35."""
    _style()
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.8))
    h_v4 = streaming_out["history_v4"]
    h_tf = streaming_out["history_tfree"]
    r_grid = np.asarray(streaming_out["r_grid_A"], dtype=np.float64)
    per_site = streaming_out["per_frame_sites"]

    snapshot_idxs = [0, 5, 34]
    motif_colors = {"Si_C3": "#DC2626", "Si_C4": "#2563EB", "Si_C2": "#0D9488"}

    # Top Row: Live STEM frames & Eshelby strain fields at t = 1, 6, 35
    for col_i, f_pos in enumerate(snapshot_idxs):
        f_pos = min(f_pos, len(h_v4) - 1)
        fidx = h_v4[f_pos]["frame_idx"]
        ax = axes[0, col_i]
        rec = train_frames[fidx]
        pos, sp, mids = rec["pos_A"], rec["species"], rec["motif_id"]
        c_pos = pos[sp == 0]
        ax.scatter(c_pos[:, 0], c_pos[:, 1], s=7, color="#CBD5E1", alpha=0.8, label="C lattice" if col_i == 0 else None)

        for mid_val, mname, mcol, mk in [
            (10, "Si-C3", "#DC2626", "o"),
            (11, "Si-C4", "#2563EB", "s"),
            (12, "Si-C2", "#0D9488", "^"),
        ]:
            pts = pos[(sp == 1) & (mids == mid_val)]
            if len(pts):
                ax.scatter(pts[:, 0], pts[:, 1], s=55, marker=mk, color=mcol, edgecolors="#111827", lw=0.7, zorder=5, label=mname if col_i == 0 else None)

        for site in per_site.get(fidx, []):
            si_p = site["si_pos_A"]
            r_id, u_d = site["r_ideal"], site["u_disp"]
            rn = np.linalg.norm(r_id, axis=1)
            sel = (rn >= 1.2) & (rn <= 4.4)
            p0 = si_p[None, :] + r_id[sel]
            ax.quiver(
                p0[:, 0],
                p0[:, 1],
                u_d[sel, 0] * 14.0,
                u_d[sel, 1] * 14.0,
                angles="xy",
                scale_units="xy",
                scale=1.0,
                color=motif_colors.get(site["motif"], "#F59E0B"),
                width=0.004,
                alpha=0.85,
                zorder=4,
            )

        sn = h_v4[f_pos]
        ax.set_aspect("equal")
        ax.set_xlim(float(np.min(pos[:, 0])) - 2.0, float(np.max(pos[:, 0])) + 2.0)
        ax.set_ylim(float(np.max(pos[:, 1])) + 2.0, float(np.min(pos[:, 1])) - 2.0)
        ax.set_xlabel("x (A)")
        if col_i == 0:
            ax.set_ylabel("y (A)")
            ax.legend(frameon=False, fontsize=7.5, loc="upper right", ncol=2)
        ax.set_title(
            f"Frame {fidx + 1}/35 | Cum. Si-C3={sn['n_c3_sites']}, Si-C4={sn['n_c4_sites']} ({sn['update_ms']:.1f} ms)"
        )

    # Bottom Left: Evolving U(r; Z=3) and U(r; Z=4) curves from Frame 1 -> Frame 35
    ax = axes[1, 0]
    ax.axvspan(1.72, 1.80, color="#10B981", alpha=0.14, label="DFT r0_Z3 (1.72-1.80 A)")
    ax.plot(ea_ref["r_grid_A"], ea_ref["u_sic_eV"], "k--", lw=2.0, label="Erhart-Albe SiC-II (Z=3)")
    prog_specs = [(0, "#CBD5E1", ":", "Frame 1 (Z=3)"), (5, "#60A5FA", "-.", "Frame 6 (Z=3)"), (34, "#DC2626", "-", "Frame 35 Final (Z=3)")]
    for idx_s, col, ls, lbl in prog_specs:
        idx_s = min(idx_s, len(h_v4) - 1)
        ax.plot(r_grid, h_v4[idx_s]["u_z3_eV"], color=col, ls=ls, lw=2.2 if idx_s == 34 else 1.5, label=lbl)
    ax.plot(r_grid, h_v4[-1]["u_z4_eV"], color="#2563EB", ls="-", lw=2.0, label="Frame 35 Discovered (Z=4)")
    ax.set_xlim(1.3, 2.65)
    ax.set_ylim(-5.0, 2.5)
    ax.set_xlabel("3D Bond Distance r (A)")
    ax.set_ylabel("Potential Energy U(r; Z) (eV)")
    ax.set_title("D. Real-Time Potential Convergence U(r; Z=3, 4)")
    ax.legend(frameon=False, fontsize=7.3, loc="upper right")

    # Bottom Middle: Real-time equilibrium bond length r0(Z=3), r0(Z=4) and z_Si with +-1 sigma
    ax = axes[1, 1]
    frames_x = np.arange(1, len(h_v4) + 1)
    r0_v4 = np.array([s["r0_sic_A"] for s in h_v4])
    r0_e = np.array([s["r0_err_A"] for s in h_v4])
    r4_v4 = np.array([s["r0_sic4_A"] for s in h_v4])
    r0_tf = np.array([s["r0_sic_A"] for s in h_tf])
    z_v4 = np.array([s["buckling_z_A"] for s in h_v4])

    ax.axhspan(1.72, 1.80, color="#10B981", alpha=0.14, label="DFT r0_Z3 Band")
    ax.fill_between(frames_x, r0_v4 - r0_e, r0_v4 + r0_e, color="#DC2626", alpha=0.16)
    ax.plot(frames_x, r0_v4, color="#DC2626", lw=2.2, label="EBD (v4) r0(Z=3) +/- 1s")
    ax.plot(frames_x, r0_tf, color="#D97706", ls="--", lw=1.8, label="EBD-TFree r0(Z=3)")
    ax.plot(frames_x, r4_v4, color="#2563EB", lw=1.8, label="EBD Discovered r0(Z=4)")
    ax.set_xlabel("Cumulative Training Frame Count (1 -> 35)")
    ax.set_ylabel("Equilibrium Bond Length (A)")
    ax.set_title("E. Equilibrium Bond Lengths vs Streaming Evidence")
    ax.legend(frameon=False, fontsize=7.3, loc="lower right")

    # Twin inset label for final z_Si
    ax.text(
        0.04,
        0.88,
        f"Final Si-C3 buckling z = {z_v4[-1]:.3f} A (DFT: 0.50-0.65 A)",
        transform=ax.transAxes,
        fontsize=8.0,
        bbox={"facecolor": "#F8FAFC", "edgecolor": "#CBD5E1", "boxstyle": "round,pad=0.3"},
    )

    # Bottom Right: Stiffness k(t) and Well Depth De(t) convergence
    ax = axes[1, 2]
    k_v4 = np.array([s["k_sic_eV_A2"] for s in h_v4])
    k_e = np.array([s["k_err_eV_A2"] for s in h_v4])
    k_tf = np.array([s["k_sic_eV_A2"] for s in h_tf])
    de_v4 = np.array([s["de_sic_eV"] for s in h_v4])

    ax.axhspan(10.0, 22.0, color="#10B981", alpha=0.13, label="DFT k Band (10-22 eV/A^2)")
    ax.fill_between(frames_x, k_v4 - k_e, k_v4 + k_e, color="#DC2626", alpha=0.16)
    ax.plot(frames_x, k_v4, color="#DC2626", lw=2.2, label="EBD (v4) k (eV/A^2)")
    ax.plot(frames_x, k_tf, color="#D97706", ls="--", lw=1.8, label="EBD-TFree k (eV/A^2)")
    ax.set_xlabel("Cumulative Training Frame Count (1 -> 35)")
    ax.set_ylabel("Bond Stiffness k_SiC (eV/A^2)")
    ax.set_title("F. Stiffness k & Bond Energy De Convergence")

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(frames_x, de_v4, color="#7C3AED", lw=1.7, ls=":", label="EBD De (eV, right)")
    ax2.set_ylabel("Well Depth De (eV)", color="#7C3AED")
    ax2.set_ylim(2.4, 4.6)

    lines1, lbls1 = ax.get_legend_handles_labels()
    lines2, lbls2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, lbls1 + lbls2, frameon=False, fontsize=7.2, loc="upper right")

    fig.suptitle(
        "EBD (Track D v4) Real-Time STEM Learning: Multi-Motif Eshelby + 3D Bond-Order Inference (Frames 1..35)",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def render_track_d_v4_learning_gif(
    streaming_out: dict[str, Any],
    train_frames: dict[int, dict[str, np.ndarray]],
    ea_ref: dict[str, Any],
    out_path: Path,
    fps: float = 3.5,
) -> None:
    """Render an animated GIF showing frame-by-frame real-time learning of U(r) & parameters."""
    _style()
    h_v4 = streaming_out["history_v4"]
    h_tf = streaming_out["history_tfree"]
    r_grid = np.asarray(streaming_out["r_grid_A"], dtype=np.float64)
    per_site = streaming_out["per_frame_sites"]
    motif_colors = {"Si_C3": "#DC2626", "Si_C4": "#2563EB", "Si_C2": "#0D9488"}

    frames_x = np.arange(1, len(h_v4) + 1)
    r0_all = np.array([s["r0_sic_A"] for s in h_v4])
    r0_err = np.array([s["r0_err_A"] for s in h_v4])
    r4_all = np.array([s["r0_sic4_A"] for s in h_v4])
    k_all = np.array([s["k_sic_eV_A2"] for s in h_v4])
    k_tf_all = np.array([s["k_sic_eV_A2"] for s in h_tf])

    pil_frames: list[Image.Image] = []
    # Keep bounding limits constant across frames
    all_c = np.concatenate([train_frames[s["frame_idx"]]["pos_A"] for s in h_v4], axis=0)
    xmin, xmax = float(np.min(all_c[:, 0])) - 1.5, float(np.max(all_c[:, 0])) + 1.5
    ymin, ymax = float(np.min(all_c[:, 1])) - 1.5, float(np.max(all_c[:, 1])) + 1.5

    for t in range(len(h_v4)):
        sn = h_v4[t]
        fidx = sn["frame_idx"]
        rec = train_frames[fidx]
        pos, sp, mids = rec["pos_A"], rec["species"], rec["motif_id"]

        fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.2))

        # A: Current STEM frame + Eshelby arrows
        ax = axes[0, 0]
        c_pos = pos[sp == 0]
        ax.scatter(c_pos[:, 0], c_pos[:, 1], s=6, color="#CBD5E1", alpha=0.8)
        for mid_val, mcol, mk in [(10, "#DC2626", "o"), (11, "#2563EB", "s"), (12, "#0D9488", "^")]:
            pts = pos[(sp == 1) & (mids == mid_val)]
            if len(pts):
                ax.scatter(pts[:, 0], pts[:, 1], s=48, marker=mk, color=mcol, edgecolors="#111827", lw=0.6, zorder=5)
        for site in per_site.get(fidx, []):
            si_p = site["si_pos_A"]
            r_id, u_d = site["r_ideal"], site["u_disp"]
            rn = np.linalg.norm(r_id, axis=1)
            sel = (rn >= 1.2) & (rn <= 4.4)
            p0 = si_p[None, :] + r_id[sel]
            ax.quiver(
                p0[:, 0],
                p0[:, 1],
                u_d[sel, 0] * 14.0,
                u_d[sel, 1] * 14.0,
                angles="xy",
                scale_units="xy",
                scale=1.0,
                color=motif_colors.get(site["motif"], "#F59E0B"),
                width=0.0045,
                alpha=0.85,
                zorder=4,
            )
        ax.set_aspect("equal")
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymax, ymin)
        ax.set_title(f"STEM Frame {fidx + 1}/35 | Si-C3={sn['n_c3_sites']}, Si-C4={sn['n_c4_sites']} ({sn['update_ms']:.1f} ms)")
        ax.set_xlabel("x (A)")
        ax.set_ylabel("y (A)")

        # B: Evolving Potential U(r; Z=3, 4)
        ax = axes[0, 1]
        ax.axvspan(1.72, 1.80, color="#10B981", alpha=0.14, label="DFT r0 Band")
        ax.plot(ea_ref["r_grid_A"], ea_ref["u_sic_eV"], "k--", lw=1.8, label="Erhart-Albe (Z=3)")
        ax.plot(r_grid, h_v4[0]["u_z3_eV"], color="#CBD5E1", ls=":", lw=1.5, label="Frame 1 Init")
        ax.plot(r_grid, sn["u_z3_eV"], color="#DC2626", lw=2.3, label=f"Live Z=3 (r0={sn['r0_sic_A']:.3f} A)")
        ax.plot(r_grid, sn["u_z4_eV"], color="#2563EB", lw=2.0, label=f"Live Z=4 (r0={sn['r0_sic4_A']:.3f} A)")
        ax.set_xlim(1.3, 2.65)
        ax.set_ylim(-5.0, 2.5)
        ax.set_xlabel("3D Distance r (A)")
        ax.set_ylabel("U(r; Z) (eV)")
        ax.set_title(f"Discovered Potential Curves (De={sn['de_sic_eV']:.2f} eV, z={sn['buckling_z_A']:.3f} A)")
        ax.legend(frameon=False, fontsize=7.5, loc="upper right")

        # C: r0 convergence up to frame t
        ax = axes[1, 0]
        ax.axhspan(1.72, 1.80, color="#10B981", alpha=0.14)
        ax.fill_between(frames_x[: t + 1], r0_all[: t + 1] - r0_err[: t + 1], r0_all[: t + 1] + r0_err[: t + 1], color="#DC2626", alpha=0.18)
        ax.plot(frames_x[: t + 1], r0_all[: t + 1], "o-", ms=3, color="#DC2626", lw=2.0, label="r0(Z=3) +/- 1s")
        ax.plot(frames_x[: t + 1], r4_all[: t + 1], "s-", ms=2.5, color="#2563EB", lw=1.7, label="r0(Z=4)")
        ax.set_xlim(1, len(h_v4))
        ax.set_ylim(1.64, 1.84)
        ax.set_xlabel("Frame")
        ax.set_ylabel("Equilibrium Bond Length (A)")
        ax.set_title("Equilibrium Bond Length Convergence")
        ax.legend(frameon=False, fontsize=7.5, loc="lower right")

        # D: Stiffness k convergence up to frame t
        ax = axes[1, 1]
        ax.axhspan(10.0, 22.0, color="#10B981", alpha=0.13, label="DFT k Band")
        ax.plot(frames_x[: t + 1], k_all[: t + 1], "o-", ms=3, color="#DC2626", lw=2.0, label=f"v4 k={sn['k_sic_eV_A2']:.1f}")
        ax.plot(frames_x[: t + 1], k_tf_all[: t + 1], "--", color="#D97706", lw=1.7, label=f"Temp-Free k={h_tf[t]['k_sic_eV_A2']:.1f}")
        ax.set_xlim(1, len(h_v4))
        ax.set_ylim(8.0, 26.0)
        ax.set_xlabel("Frame")
        ax.set_ylabel("Stiffness k (eV/A^2)")
        ax.set_title("Stiffness & Temperature-Free Consistency")
        ax.legend(frameon=False, fontsize=7.5, loc="upper right")

        fig.suptitle("Track D v4 Real-Time STEM Discovery Stream", fontsize=12, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.95])
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=115)
        plt.close(fig)
        buf.seek(0)
        pil_frames.append(Image.open(buf).convert("P", palette=Image.Palette.ADAPTIVE))

    # Pause cleanly on the final frame
    pil_frames.extend([pil_frames[-1]] * 6)
    duration_ms = int(1000.0 / max(fps, 0.5))
    pil_frames[0].save(
        out_path,
        save_all=True,
        append_images=pil_frames[1:],
        duration=duration_ms,
        loop=0,
    )


def build_realtime_learning_html(
    streaming_out: dict[str, Any],
    train_frames: dict[int, dict[str, np.ndarray]],
    ea_ref: dict[str, Any],
    out_path: Path,
    haadf_stack: np.ndarray | None = None,
) -> None:
    """Build self-contained zero-CDN interactive real-time STEM learning visualiser HTML."""
    frame_viz = _build_frame_visual_payload(train_frames, streaming_out, haadf_stack=haadf_stack)
    payload = {
        "r_grid_A": streaming_out["r_grid_A"],
        "ea_r_A": np.asarray(ea_ref["r_grid_A"], dtype=np.float64).tolist(),
        "ea_u_eV": np.asarray(ea_ref["u_sic_eV"], dtype=np.float64).tolist(),
        "ea_f_eV_A": np.asarray(ea_ref["f_sic_eV_A"], dtype=np.float64).tolist(),
        "history_v4": streaming_out["history_v4"],
        "history_tfree": streaming_out["history_tfree"],
        "frames": frame_viz,
    }
    data_json = json.dumps(payload, separators=(",", ":"))

    html = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Track D v4 — Real-Time Force-Field Discovery from STEM Video</title>
<style>
  :root { --bg:#0f172a; --card:#1e293b; --border:#334155; --text:#f1f5f9; --muted:#94a3b8; --accent:#38bdf8; --red:#f43f5e; --blue:#3b82f6; --amber:#f59e0b; --green:#10b981; }
  * { box-sizing: border-box; }
  body { margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:var(--bg); color:var(--text); }
  header { padding:14px 22px; background:#020617; border-bottom:1px solid var(--border); display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:12px; }
  header h1 { margin:0; font-size:1.12rem; }
  header p { margin:3px 0 0; font-size:0.84rem; color:var(--muted); }
  .controls { display:flex; align-items:center; gap:10px; flex-wrap:wrap; padding:12px 22px; background:#111827; border-bottom:1px solid var(--border); }
  button, select { background:#1e293b; color:var(--text); border:1px solid var(--border); border-radius:6px; padding:6px 12px; cursor:pointer; font-size:0.85rem; }
  button:hover { border-color:var(--accent); }
  button.primary { background:#2563eb; border-color:#3b82f6; font-weight:600; }
  input[type=range] { width:260px; accent-color:var(--accent); }
  .kpis { display:grid; grid-template-columns:repeat(auto-fit, minmax(150px,1fr)); gap:10px; padding:12px 22px 0; }
  .kpi { background:var(--card); border:1px solid var(--border); border-radius:8px; padding:10px 12px; }
  .kpi .lbl { font-size:0.75rem; color:var(--muted); text-transform:uppercase; letter-spacing:0.04em; }
  .kpi .val { font-size:1.15rem; font-weight:700; margin-top:3px; color:var(--accent); }
  .kpi .sub { font-size:0.75rem; color:var(--muted); margin-top:2px; }
  .grid { display:grid; grid-template-columns:1.05fr 1.25fr; gap:14px; padding:14px 22px 22px; }
  .panel { background:var(--card); border:1px solid var(--border); border-radius:10px; padding:12px; }
  .panel h2 { margin:0 0 8px; font-size:0.95rem; color:#e2e8f0; display:flex; justify-content:space-between; }
  canvas { width:100%; height:auto; display:block; border-radius:6px; background:#020617; }
  .legend { font-size:0.78rem; color:var(--muted); display:flex; flex-wrap:wrap; gap:12px; margin-top:7px; }
  .dot { display:inline-block; width:9px; height:9px; border-radius:50%; margin-right:4px; }
  @media (max-width: 980px) { .grid { grid-template-columns:1fr; } }
</style>
</head>
<body>
<header>
  <div>
    <h1>Track D v4 — Real-Time Force-Field Learning from Atomic HAADF-STEM Frames</h1>
    <p>Streaming multi-motif 3D Eshelby dipole + Abell/Tersoff-Morse bond-order + angular calibration across Frames 1..35</p>
  </div>
  <div id="badge" style="font-size:0.84rem; background:#0f172a; padding:6px 12px; border:1px solid #334155; border-radius:6px;">
    Frame <strong id="hdrFrame">1 / 35</strong>
  </div>
</header>

<div class="controls">
  <button id="playBtn" class="primary">Play</button>
  <button id="prevBtn">&lt; Step</button>
  <button id="nextBtn">Step &gt;</button>
  <label style="font-size:0.84rem;">Frame: <input id="scrubber" type="range" min="0" max="34" value="0" /></label>
  <label style="font-size:0.84rem;">Mode:
    <select id="modeSel">
      <option value="both">Overlay Both (v4 Hybrid + Temp-Free)</option>
      <option value="v4">Track D v4 (Hybrid Bond-Order)</option>
      <option value="tfree">Track D v4 (Strictly Temp-Free)</option>
    </select>
  </label>
  <label style="font-size:0.84rem;">Speed:
    <select id="speedSel">
      <option value="650">0.7x</option>
      <option value="380" selected>1.2x</option>
      <option value="180">2.5x</option>
    </select>
  </label>
</div>

<div class="kpis">
  <div class="kpi"><div class="lbl">r0 (Si-C3, 3D)</div><div class="val" id="k_r0">-</div><div class="sub">DFT: 1.72-1.80 A</div></div>
  <div class="kpi"><div class="lbl">r0 (Si-C4, Z=4)</div><div class="val" id="k_r4">-</div><div class="sub" id="k_gbo">gamma_bo: -</div></div>
  <div class="kpi"><div class="lbl">Stiffness k (Z=3)</div><div class="val" id="k_k">-</div><div class="sub">DFT: 10-22 eV/A^2</div></div>
  <div class="kpi"><div class="lbl">Well Depth De</div><div class="val" id="k_de">-</div><div class="sub" id="k_z">z_Si: -</div></div>
  <div class="kpi"><div class="lbl">Cum. Defects Seen</div><div class="val" id="k_cnt">-</div><div class="sub" id="k_ms">Update: -</div></div>
</div>

<div class="grid">
  <div class="panel">
    <h2><span>1. Live HAADF-STEM Lattice &amp; Measured Eshelby Strain</span><span style="color:var(--muted);font-weight:400;">16x magnified displacement arrows</span></h2>
    <canvas id="stemCanvas" width="520" height="520"></canvas>
    <div class="legend">
      <span><span class="dot" style="background:#94a3b8;"></span>Carbon lattice</span>
      <span><span class="dot" style="background:#f43f5e;"></span>Si-C3 buckled</span>
      <span><span class="dot" style="background:#3b82f6;"></span>Si-C4 planar</span>
      <span><span class="dot" style="background:#10b981;"></span>Si-C2 edge</span>
      <span><span class="dot" style="background:#f59e0b;"></span>Eshelby C-ring shift vector</span>
    </div>
  </div>
  <div style="display:flex; flex-direction:column; gap:14px;">
    <div class="panel">
      <h2><span>2. Evolving Pair &amp; Coordination Potentials U(r; Z)</span><span style="color:var(--muted);font-weight:400;">Dashed black = Erhart-Albe Tersoff</span></h2>
      <canvas id="potCanvas" width="620" height="255"></canvas>
    </div>
    <div class="panel">
      <h2><span>3. Online Convergence of r0(Z=3, 4) and Stiffness k</span><span style="color:var(--muted);font-weight:400;">Green band = DFT target bracket</span></h2>
      <canvas id="convCanvas" width="620" height="235"></canvas>
    </div>
  </div>
</div>

<script>
const D = __DATA_JSON__;
const nF = D.history_v4.length;
let cur = 0, playing = true, timer = null;
const bgCache = new Map();

function getImg(idx) {
  const uri = D.frames[idx].bg_uri;
  if (!uri) return null;
  if (!bgCache.has(idx)) {
    const im = new Image();
    im.src = uri;
    bgCache.set(idx, im);
  }
  return bgCache.get(idx);
}

function drawStem(idx) {
  const cv = document.getElementById('stemCanvas');
  const ctx = cv.getContext('2d');
  const W = cv.width, H = cv.height;
  ctx.clearRect(0, 0, W, H);
  const fr = D.frames[idx];
  const pad = 16, fov = fr.fov_A;
  const sc = (W - 2*pad) / fov;

  const im = getImg(idx);
  if (im && im.complete) {
    ctx.globalAlpha = 0.42;
    ctx.drawImage(im, pad, pad, W - 2*pad, H - 2*pad);
    ctx.globalAlpha = 1.0;
  }

  ctx.fillStyle = 'rgba(203, 213, 225, 0.72)';
  for (const p of fr.c_pts) {
    ctx.beginPath();
    ctx.arc(pad + p[0]*sc, pad + p[1]*sc, 2.0, 0, 2*Math.PI);
    ctx.fill();
  }

  for (const a of fr.arrows) {
    const x0 = pad + a[0]*sc, y0 = pad + a[1]*sc;
    const x1 = pad + (a[0] + 16.0*a[2])*sc, y1 = pad + (a[1] + 16.0*a[3])*sc;
    ctx.strokeStyle = a[4] === 'Si_C4' ? '#60a5fa' : '#f59e0b';
    ctx.lineWidth = 1.6;
    ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke();
  }

  for (const s of fr.si_pts) {
    const x = pad + s[0]*sc, y = pad + s[1]*sc;
    ctx.fillStyle = s[2] === 10 ? '#f43f5e' : (s[2] === 11 ? '#3b82f6' : (s[2] === 12 ? '#10b981' : '#a855f7'));
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = 1.2;
    ctx.beginPath(); ctx.arc(x, y, 5.2, 0, 2*Math.PI); ctx.fill(); ctx.stroke();
  }
}

function drawPotential(idx, mode) {
  const cv = document.getElementById('potCanvas');
  const ctx = cv.getContext('2d');
  const W = cv.width, H = cv.height;
  ctx.clearRect(0, 0, W, H);
  const pl = 48, pr = 16, pt = 14, pb = 32;
  const rMin = 1.30, rMax = 2.65, uMin = -4.8, uMax = 2.5;
  const tx = r => pl + (r - rMin) / (rMax - rMin) * (W - pl - pr);
  const ty = u => pt + (uMax - u) / (uMax - uMin) * (H - pt - pb);

  // DFT r0 band
  ctx.fillStyle = 'rgba(16,185,129,0.14)';
  ctx.fillRect(tx(1.72), pt, tx(1.80) - tx(1.72), H - pt - pb);

  // Axes & grid
  ctx.strokeStyle = '#334155'; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(pl, ty(0)); ctx.lineTo(W-pr, ty(0)); ctx.stroke();
  for (let u = -4; u <= 2; u += 2) {
    ctx.fillStyle = '#94a3b8'; ctx.font = '11px sans-serif';
    ctx.fillText(u + ' eV', 6, ty(u)+4);
  }
  for (let r = 1.4; r <= 2.6; r += 0.3) {
    ctx.fillStyle = '#94a3b8'; ctx.fillText(r.toFixed(1) + ' A', tx(r)-12, H-10);
  }

  // Erhart-Albe ref
  ctx.strokeStyle = '#e2e8f0'; ctx.setLineDash([5, 4]); ctx.lineWidth = 1.8;
  ctx.beginPath();
  D.ea_r_A.forEach((rv, i) => {
    if (rv < rMin || rv > rMax) return;
    const x = tx(rv), y = ty(Math.max(uMin, Math.min(uMax, D.ea_u_eV[i])));
    if (i === 0 || D.ea_r_A[i-1] < rMin) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  ctx.stroke(); ctx.setLineDash([]);

  // Frame 1 faint baseline
  ctx.strokeStyle = 'rgba(148,163,184,0.4)'; ctx.setLineDash([2,3]); ctx.lineWidth = 1.4;
  ctx.beginPath();
  D.r_grid_A.forEach((rv, i) => {
    const x = tx(rv), y = ty(Math.max(uMin, Math.min(uMax, D.history_v4[0].u_z3_eV[i])));
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  ctx.stroke(); ctx.setLineDash([]);

  const drawU = (arr, col, dash) => {
    ctx.strokeStyle = col; ctx.lineWidth = 2.4; ctx.setLineDash(dash || []);
    ctx.beginPath();
    D.r_grid_A.forEach((rv, i) => {
      if (rv < rMin || rv > rMax) return;
      const x = tx(rv), y = ty(Math.max(uMin, Math.min(uMax, arr[i])));
      if (i === 0 || D.r_grid_A[i-1] < rMin) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke(); ctx.setLineDash([]);
  };

  if (mode === 'v4' || mode === 'both') {
    drawU(D.history_v4[idx].u_z3_eV, '#f43f5e');
    drawU(D.history_v4[idx].u_z4_eV, '#3b82f6');
  }
  if (mode === 'tfree' || mode === 'both') {
    drawU(D.history_tfree[idx].u_z3_eV, '#f59e0b', mode === 'both' ? [6,3] : null);
  }
  ctx.font = '11px sans-serif';
  ctx.fillStyle = '#f43f5e'; ctx.fillText('— v4 Z=3 (Si-C3)', W-165, 24);
  ctx.fillStyle = '#3b82f6'; ctx.fillText('— v4 Z=4 (Si-C4)', W-165, 40);
  ctx.fillStyle = '#f59e0b'; ctx.fillText('-- v4 Temp-Free (Z=3)', W-165, 56);
}

function drawConv(idx, mode) {
  const cv = document.getElementById('convCanvas');
  const ctx = cv.getContext('2d');
  const W = cv.width, H = cv.height;
  ctx.clearRect(0, 0, W, H);
  const pl = 48, pr = 48, pt = 14, pb = 30;
  const tx = i => pl + (i / Math.max(nF - 1, 1)) * (W - pl - pr);
  const tyR = r => pt + (1.84 - r) / (1.84 - 1.62) * (H - pt - pb);
  const tyK = k => pt + (24.0 - k) / (24.0 - 8.0) * (H - pt - pb);

  ctx.fillStyle = 'rgba(16,185,129,0.12)';
  ctx.fillRect(pl, tyR(1.80), W - pl - pr, tyR(1.72) - tyR(1.80));

  ctx.fillStyle = '#94a3b8'; ctx.font = '11px sans-serif';
  [1.65, 1.75, 1.82].forEach(r => ctx.fillText(r.toFixed(2)+'A', 6, tyR(r)+4));
  [10, 16, 22].forEach(k => ctx.fillText(k+'', W-36, tyK(k)+4));
  ctx.fillText('Frame 1', pl, H-8); ctx.fillText('Frame ' + (idx+1), tx(idx)-18, H-8);

  const plotSeries = (arr, fnY, col, dash) => {
    ctx.strokeStyle = col; ctx.lineWidth = 2.1; ctx.setLineDash(dash || []);
    ctx.beginPath();
    for (let i = 0; i <= idx; i++) {
      const x = tx(i), y = fnY(arr[i]);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.stroke(); ctx.setLineDash([]);
  };

  if (mode === 'v4' || mode === 'both') {
    plotSeries(D.history_v4.map(s => s.r0_sic_A), tyR, '#f43f5e');
    plotSeries(D.history_v4.map(s => s.r0_sic4_A), tyR, '#3b82f6');
    plotSeries(D.history_v4.map(s => s.k_sic_eV_A2), tyK, '#a855f7', [4,3]);
  }
  if (mode === 'tfree' || mode === 'both') {
    plotSeries(D.history_tfree.map(s => s.r0_sic_A), tyR, '#f59e0b', mode === 'both' ? [5,3] : null);
    plotSeries(D.history_tfree.map(s => s.k_sic_eV_A2), tyK, '#fb923c', [2,3]);
  }
  ctx.font = '11px sans-serif';
  ctx.fillStyle = '#f43f5e'; ctx.fillText('r0(Z=3)', pl+8, 22);
  ctx.fillStyle = '#3b82f6'; ctx.fillText('r0(Z=4)', pl+62, 22);
  ctx.fillStyle = '#a855f7'; ctx.fillText('k (right axis)', pl+116, 22);
}

function render(idx) {
  cur = Math.max(0, Math.min(nF - 1, idx));
  document.getElementById('scrubber').value = cur;
  document.getElementById('hdrFrame').textContent = (cur + 1) + ' / ' + nF;
  const mode = document.getElementById('modeSel').value;
  const sn = (mode === 'tfree') ? D.history_tfree[cur] : D.history_v4[cur];
  document.getElementById('k_r0').textContent = sn.r0_sic_A.toFixed(3) + ' +/- ' + sn.r0_err_A.toFixed(3) + ' A';
  document.getElementById('k_r4').textContent = sn.r0_sic4_A.toFixed(3) + ' A';
  document.getElementById('k_gbo').textContent = 'gamma_bo = ' + sn.gamma_bo.toFixed(3);
  document.getElementById('k_k').textContent = sn.k_sic_eV_A2.toFixed(2) + ' eV/A^2';
  document.getElementById('k_de').textContent = sn.de_sic_eV.toFixed(2) + ' eV';
  document.getElementById('k_z').textContent = 'z_Si = ' + sn.buckling_z_A.toFixed(3) + ' A';
  document.getElementById('k_cnt').textContent = sn.n_c3_sites + ' C3 | ' + sn.n_c4_sites + ' C4';
  document.getElementById('k_ms').textContent = 'Step solve: ' + sn.update_ms.toFixed(1) + ' ms';

  drawStem(cur);
  drawPotential(cur, mode);
  drawConv(cur, mode);
}

function scheduleNext() {
  if (timer) clearTimeout(timer);
  if (!playing) return;
  const ms = Number(document.getElementById('speedSel').value);
  timer = setTimeout(() => { render((cur + 1) % nF); scheduleNext(); }, cur === nF - 1 ? 1500 : ms);
}

document.getElementById('playBtn').onclick = () => {
  playing = !playing;
  document.getElementById('playBtn').textContent = playing ? 'Pause' : 'Play';
  scheduleNext();
};
document.getElementById('prevBtn').onclick = () => { playing = false; document.getElementById('playBtn').textContent = 'Play'; render(cur - 1); };
document.getElementById('nextBtn').onclick = () => { playing = false; document.getElementById('playBtn').textContent = 'Play'; render(cur + 1); };
document.getElementById('scrubber').oninput = e => { playing = false; document.getElementById('playBtn').textContent = 'Play'; render(Number(e.target.value)); };
document.getElementById('modeSel').onchange = () => render(cur);
document.getElementById('speedSel').onchange = () => scheduleNext();

// Preload images and start
D.frames.forEach((_, i) => getImg(i));
document.getElementById('playBtn').textContent = 'Pause';
render(0);
scheduleNext();
</script>
</body>
</html>"""

    out_path.write_text(html.replace("__DATA_JSON__", data_json), encoding="utf-8")


def plot_track_d_v4_manybody_validation(
    v3_rec: dict[str, Any],
    v4_rec: dict[str, Any],
    v4_tf_rec: dict[str, Any],
    cons_rec: dict[str, Any],
    pillar2_out: dict[str, Any],
    pillar3_out: dict[str, Any],
    ood_out: dict[str, Any],
    out_path: Path,
) -> None:
    """Create 4-panel comparative validation figure for Track D v4 vs v3, v4_tfree, Consensus v3 & EA."""
    _style()
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.0))
    colors = {
        "erhart_albe": "#111827",
        "consensus_v3": "#2563EB",
        "track_D_v3": "#94A3B8",
        "track_D_v4": "#DC2626",
        "track_D_v4_tfree": "#D97706",
    }
    labels = {
        "erhart_albe": "Erhart-Albe Tersoff",
        "consensus_v3": "Consensus v3 (Pair+SW)",
        "track_D_v3": "Track D v3 (Pair)",
        "track_D_v4": "EBD (Track D v4)",
        "track_D_v4_tfree": "EBD-TFree (Track D v4)",
        "track_A_v3_2d": "Track A v3 (2D Contrast)",
    }

    # A: Coordination-dependent U(r; Z=2, 3, 4) for Track D v4 vs v3 & EA
    ax = axes[0, 0]
    r = np.asarray(pillar3_out["erhart_albe_ref"]["r_grid_A"], dtype=np.float64)
    ax.plot(r, pillar3_out["erhart_albe_ref"]["u_sic_eV"], "k--", lw=2.0, label="Erhart-Albe SiC-II (Z=3)")
    mb4 = v4_rec["extras"]["manybody_params"]
    al4 = float(np.sqrt(v4_rec["k_sic_eV_A2"] / (2.0 * v4_rec["de_sic_eV"])))
    for zc, col, ls in [(2.0, "#0D9488", ":"), (3.0, "#DC2626", "-"), (4.0, "#2563EB", "-.")]:
        ax.plot(
            r,
            morse_bo_u(r, v4_rec["r0_sic_A"], v4_rec["de_sic_eV"], al4, gamma_bo=mb4["sic_gamma_bo"], z_coord=zc),
            color=col,
            ls=ls,
            lw=2.1,
            label=f"EBD (v4) Z={int(zc)}",
        )
    ax.plot(r, v3_rec["u_sic_eV"], color="#94A3B8", lw=1.6, ls="-", label="Track D v3 (Fixed Pair)")
    ax.set_xlim(1.3, 2.65)
    ax.set_ylim(-5.0, 2.5)
    ax.set_xlabel("3D Distance r (A)")
    ax.set_ylabel("Pair Energy U(r; Z) (eV)")
    ax.set_title("A. Coordination-Dependent Bond-Order Splitting (Z=2, 3, 4)")
    ax.legend(frameon=False, fontsize=7.6)

    # B: Pillar 2 Forward 3D MD W1 errors on Si-C3 vs Si-C4 against Held-Out STEM (35..49)
    ax = axes[0, 1]
    rows_p2 = pillar2_out["rows"]
    x = np.arange(len(rows_p2))
    w = 0.36
    ax.bar(x - w / 2, [rw["w1_c3_2d_A"] for rw in rows_p2], w, color="#2563EB", label="Held-Out Si-C3 W1 (A)")
    ax.bar(x + w / 2, [rw["w1_c4_2d_A"] for rw in rows_p2], w, color="#DC2626", label="Held-Out Si-C4 W1 (A)")
    ax.set_xticks(x)
    ax.set_xticklabels([labels.get(rw["model"], rw["model"]) for rw in rows_p2], rotation=18, ha="right", fontsize=8.0)
    ax.set_ylabel("Wasserstein-1 Error vs STEM 35..49 (A)")
    ax.set_title("B. Pillar 2 Forward 3D MD Error (Si-C3 & Si-C4 Generalization)")
    ax.legend(frameon=False, fontsize=8.0)

    # C: OOD 3 Unseen Defects (Si-C4, Si-C2 Edge, Si-Si Dimer)
    ax = axes[1, 0]
    drows = ood_out["ood3_defects"]["rows"]
    x3 = np.arange(len(drows))
    w3 = 0.25
    ax.bar(x3 - w3, [rw["sic4_r_A"] for rw in drows], w3, color="#2563EB", label="Si-C4 Planar r (A)")
    ax.bar(x3, [rw["sic2_r_A"] for rw in drows], w3, color="#0D9488", label="Si-C2 Edge r (A)")
    ax.bar(x3 + w3, [rw["sisi_dimer_r_A"] for rw in drows], w3, color="#EA580C", label="Si-Si Dimer r (A)")
    ax.set_xticks(x3)
    ax.set_xticklabels([labels.get(rw["model"], rw["model"]) for rw in drows], rotation=18, ha="right", fontsize=8.0)
    ax.set_ylabel("Relaxed 3D Equilibrium Bond Length (A)")
    ax.set_title("C. OOD 3: Unseen Defect Topologies")
    ax.set_ylim(0.0, 2.75)
    ax.legend(frameon=False, fontsize=8.0, ncol=3, loc="upper right")

    # D: OOD 4 Umbrella Inversion Barrier E(z_rel)
    ax = axes[1, 1]
    zg = np.asarray(ood_out["ood4_umbrella"]["z_grid_A"], dtype=np.float64)
    for model, prof in ood_out["ood4_umbrella"]["profiles"].items():
        ls = "--" if model == "erhart_albe" else ("-." if "tfree" in model else "-")
        lw = 2.4 if model in ("erhart_albe", "track_D_v4") else 1.7
        ax.plot(zg, prof, ls=ls, lw=lw, color=colors.get(model, "#333"), label=labels.get(model, model))
    ax.axvline(0.0, color="#64748B", lw=0.8)
    ax.set_xlabel("Relative Pyramidal Height z_Si - z_C (A)")
    ax.set_ylabel("Inversion Energy E(z) - E_min (eV)")
    ax.set_title("D. OOD 4: Symmetric Si-C3 Umbrella Double-Well")
    ax.set_ylim(-0.05, 2.35)
    ax.legend(frameon=False, fontsize=7.5, ncol=2, loc="upper center")

    fig.suptitle(
        "EBD (Track D v4) Many-Body Validation & Temp-Free Ablation vs Baselines",
        fontsize=12.0,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_ebd_method_and_pareto(
    streaming_out: dict[str, Any],
    train_frames: dict[int, dict[str, np.ndarray]],
    v4_rec: dict[str, Any],
    v4_tf_rec: dict[str, Any],
    track_a_rec: dict[str, Any],
    ea_ref: dict[str, Any],
    twin_records: list[dict[str, Any]],
    twin_v4_recs: list[dict[str, Any]],
    out_path: Path,
) -> None:
    """Compact 3-panel report figure: Carbon Lattice Dynamometer, U(r;Z)/F(r), and Pareto Front."""
    _style()
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.35))

    # --- Panel A: Carbon Lattice Dynamometer (zoomed Si-C3 site on Real STEM + 1/r decay) ---
    ax = axes[0]
    per_site = streaming_out["per_frame_sites"]
    chosen_fidx, chosen_site = None, None
    for fidx in sorted(per_site.keys()):
        for st in per_site[fidx]:
            if st["motif"] == "Si_C3" and len(st["r_ideal"]) >= 24:
                chosen_fidx, chosen_site = fidx, st
                break
        if chosen_site is not None:
            break

    if chosen_site is not None and chosen_fidx is not None:
        rec = train_frames[chosen_fidx]
        pos, sp = rec["pos_A"], rec["species"]
        si_p = chosen_site["si_pos_A"]
        rel_all = pos - si_p[None, :]
        d_all = np.linalg.norm(rel_all, axis=1)
        in_fov = d_all <= 6.2
        c_pts = rel_all[in_fov & (sp == 0)]
        ax.scatter(c_pts[:, 0], c_pts[:, 1], s=42, color="#CBD5E1", edgecolors="#475569", lw=0.7, zorder=2, label="C honeycomb")
        ax.scatter([0.0], [0.0], s=140, color="#DC2626", edgecolors="#111827", lw=1.0, zorder=5, label="Si-C3 dopant")

        # Draw 1st-shell bonds
        d_c = np.linalg.norm(c_pts, axis=1)
        for cp in c_pts[d_c < 2.15]:
            ax.plot([0.0, cp[0]], [0.0, cp[1]], color="#DC2626", lw=1.8, alpha=0.8, zorder=3)

        r_id, u_d = chosen_site["r_ideal"], chosen_site["u_disp"]
        rn = np.linalg.norm(r_id, axis=1)
        sel = (rn >= 1.2) & (rn <= 5.2)
        ax.quiver(
            r_id[sel, 0],
            r_id[sel, 1],
            u_d[sel, 0] * 10.0,
            u_d[sel, 1] * 10.0,
            angles="xy",
            scale_units="xy",
            scale=1.0,
            color="#2563EB",
            width=0.009,
            alpha=0.9,
            zorder=4,
            label="Eshelby u(r) (10x)",
        )
        # Inset showing 1/r radial displacement fit across all Si-C3 sites
        ins = ax.inset_axes([0.56, 0.08, 0.41, 0.34])
        r_all_c3 = np.concatenate([np.linalg.norm(s["r_ideal"], axis=1) for fl in per_site.values() for s in fl if s["motif"] == "Si_C3"])
        u_all_c3 = np.concatenate([
            np.sum(s["u_disp"] * (s["r_ideal"] / np.maximum(np.linalg.norm(s["r_ideal"], axis=1, keepdims=True), 1e-8)), axis=1)
            for fl in per_site.values() for s in fl if s["motif"] == "Si_C3"
        ])
        r_bins = np.linspace(1.5, 5.8, 8)
        bm, bu = [], []
        for lo, hi in itertools.pairwise(r_bins):
            m = (r_all_c3 >= lo) & (r_all_c3 < hi)
            if np.sum(m) >= 5:
                bm.append(float(np.median(r_all_c3[m])))
                bu.append(float(np.median(u_all_c3[m])))
        rg = np.linspace(1.4, 6.0, 40)
        p_iso = float(v4_rec["extras"].get("p_iso_eV", 7.5))
        c_fit = p_iso / (2.0 * np.pi * 11.1)
        ins.plot(rg, c_fit / rg, color="#DC2626", lw=1.4, label="C/r")
        if bm:
            ins.scatter(bm, bu, s=14, color="#2563EB", zorder=4)
        ins.axhline(0.0, color="#64748B", lw=0.6)
        ins.text(0.50, 0.84, "u_r(r) ~ C/r", transform=ins.transAxes, ha="center", fontsize=7.0, fontweight="bold")
        ins.tick_params(labelsize=6.2)
        ins.set_xlim(1.3, 6.1)
        ins.set_ylim(-0.04, 0.115)
        ins.patch.set_alpha(0.92)
        ins.grid(alpha=0.2)

    ax.set_aspect("equal")
    ax.set_xlim(-6.2, 6.2)
    ax.set_ylim(-6.2, 6.2)
    ax.set_xlabel("Relative x (A)")
    ax.set_ylabel("Relative y (A)")
    ax.set_title("A. Carbon Lattice Dynamometer (STEM)")
    ax.legend(frameon=True, facecolor="white", framealpha=0.88, fontsize=7.4, loc="upper left")

    # --- Panel B: Discovered 3D Bond-Order U(r; Z) & Force F(r) vs EA & 2D Trap ---
    ax = axes[1]
    r = np.asarray(ea_ref["r_grid_A"], dtype=np.float64)
    ax.axvspan(1.72, 1.80, color="#10B981", alpha=0.14, label="DFT r0 (1.72-1.80 A)")
    ax.plot(r, ea_ref["u_sic_eV"], "k--", lw=1.9, label="Erhart-Albe (Z=3)")
    mb4 = v4_rec["extras"]["manybody_params"]
    al4 = float(np.sqrt(v4_rec["k_sic_eV_A2"] / (2.0 * v4_rec["de_sic_eV"])))
    al_tf = float(np.sqrt(v4_tf_rec["k_sic_eV_A2"] / (2.0 * v4_tf_rec["de_sic_eV"])))
    mb_tf = v4_tf_rec["extras"]["manybody_params"]

    ax.plot(r, morse_bo_u(r, v4_rec["r0_sic_A"], v4_rec["de_sic_eV"], al4, gamma_bo=mb4["sic_gamma_bo"], z_coord=3.0), color="#DC2626", lw=2.3, label="EBD (v4) Z=3")
    ax.plot(r, morse_bo_u(r, v4_tf_rec["r0_sic_A"], v4_tf_rec["de_sic_eV"], al_tf, gamma_bo=mb_tf["sic_gamma_bo"], z_coord=3.0), color="#D97706", ls="-.", lw=1.9, label="EBD-TFree Z=3")
    ax.plot(r, morse_bo_u(r, v4_rec["r0_sic_A"], v4_rec["de_sic_eV"], al4, gamma_bo=mb4["sic_gamma_bo"], z_coord=4.0), color="#2563EB", ls="-", lw=1.8, label="EBD (v4) Z=4")
    ax.plot(r, morse_bo_u(r, v4_rec["r0_sic_A"], v4_rec["de_sic_eV"], al4, gamma_bo=mb4["sic_gamma_bo"], z_coord=2.0), color="#0D9488", ls=":", lw=1.8, label="EBD (v4) Z=2")
    ax.plot(r, morse_u(r, track_a_rec["r0_sic_A"], track_a_rec["de_sic_eV"], float(np.sqrt(track_a_rec["k_sic_eV_A2"] / (2.0 * track_a_rec["de_sic_eV"])))), color="#64748B", ls=":", lw=1.5, label="Track A (2D trap)")
    ax.set_xlim(1.30, 2.65)
    ax.set_ylim(-4.8, 2.2)
    ax.set_xlabel("3D Bond Distance r (A)")
    ax.set_ylabel("Pair Energy U(r; Z) (eV)")
    ax.set_title("B. Discovered 3D Potentials vs EA & DFT")
    ax.legend(frameon=False, fontsize=7.2, loc="upper right")

    # --- Panel C: Accuracy vs Compute Cost Pareto Frontier (Digital Twin) ---
    ax = axes[2]
    for r_tw in twin_records:
        var = r_tw["variant"]
        if var not in ("v1", "v3", "consensus", "consensus_v3"):
            continue
        xt = max(float(r_tw["runtime_s"]), 0.1)
        yf = float(r_tw["twin_force_rmse_eV_A"])
        if var == "consensus_v3":
            ax.scatter([xt], [yf], marker="*", s=180, color="#2563EB", zorder=4)
            ax.annotate("Cons(v3)", (xt * 0.88, yf + 0.14), ha="right", fontsize=7.6, fontweight="bold", color="#1D4ED8")
        elif var == "consensus":
            ax.scatter([xt], [yf], marker="*", s=140, color="#60A5FA", zorder=3)
            ax.annotate("Cons(v2)", (xt * 0.88, yf + 0.12), ha="right", fontsize=7.4, color="#2563EB")
        elif var == "v1":
            ax.scatter([xt], [yf], marker="o", s=45, color="#CBD5E1", edgecolors="#64748B", lw=0.6, zorder=2)
        else:
            short = r_tw["track_id"].replace("track_", "")
            ax.scatter([xt], [yf], marker="^", s=65, color="#0D9488", zorder=3)
            if short == "D":
                ax.annotate("D(v3)", (xt * 0.96, yf + 0.24), ha="center", fontsize=7.4, fontweight="bold", color="#0F766E")
            else:
                ax.annotate(f"{short}(v3)", (xt * 1.07, yf + 0.12), fontsize=7.4, fontweight="bold", color="#0F766E")

    for r_v4 in twin_v4_recs:
        xt = max(float(r_v4["runtime_s"]), 0.1)
        yf = float(r_v4["twin_force_rmse_eV_A"])
        is_tf = r_v4["variant"] == "v4_tfree"
        col = "#D97706" if is_tf else "#DC2626"
        lbl = "EBD-TFree" if is_tf else "EBD (v4)"
        ax.scatter([xt], [yf], marker="D", s=105, color=col, edgecolors="#111827", lw=0.9, zorder=6)
        if is_tf:
            ax.annotate(
                f"{lbl}\n({xt:.2f}s, {yf:.2f})",
                (xt * 1.16, yf - 0.18),
                fontsize=7.3,
                fontweight="bold",
                color="#B45309",
            )
        else:
            ax.annotate(
                f"{lbl}\n({xt:.2f}s, {yf:.2f})",
                (xt * 1.18, yf - 0.18),
                fontsize=7.3,
                fontweight="bold",
                color="#B91C1C",
            )

    ax.set_xscale("log")
    ax.set_xlim(0.18, 70.0)
    ax.set_ylim(0.0, 5.2)
    ax.set_xlabel("Pipeline Compute Time (s, log scale)")
    ax.set_ylabel("Digital Twin 3D Force RMSE (eV/A)")
    ax.set_title("C. Pareto Frontier (see pareto_report.md)")

    fig.suptitle("Eshelby Bond-Order Dynamometer (EBD): Mechanism, Potentials & Pareto Efficiency", fontsize=11.8, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_ebd_validation_and_ood(
    pillar2_out: dict[str, Any],
    pillar3_out: dict[str, Any],
    ood_out: dict[str, Any],
    out_path: Path,
) -> None:
    """Compact 2x3 report figure: Held-out MD, EA/DFT checks, and all 4 OOD stress tests."""
    _style()
    fig, axes = plt.subplots(2, 3, figsize=(14.6, 7.2))

    colors = {
        "erhart_albe": "#111827",
        "track_D_v4": "#DC2626",
        "track_D_v4_tfree": "#D97706",
        "consensus_v3": "#2563EB",
        "track_D_v3": "#94A3B8",
        "track_A_v3_2d": "#64748B",
    }
    labels = {
        "erhart_albe": "Erhart-Albe Tersoff",
        "track_D_v4": "EBD (v4)",
        "track_D_v4_tfree": "EBD-TFree",
        "consensus_v3": "Consensus v3",
        "track_D_v3": "Track D v3",
        "track_A_v3_2d": "Track A (2D)",
    }

    # A: Pillar 2 Forward 3D MD vs Held-Out STEM (35..49) Si-C3 2D bond distribution
    ax = axes[0, 0]
    stem = pillar2_out["stem_heldout"]
    dists = pillar2_out["md_distributions"]
    bins_b = np.linspace(1.30, 1.95, 30)
    ax.hist(stem["c3_bonds_2d_A"], bins=bins_b, density=True, color="#CBD5E1", alpha=0.65, edgecolor="#475569", label=f"Held-out STEM ({stem['c3_2d_med_A']:.3f} A)")
    for k in ["track_D_v4", "track_D_v4_tfree", "consensus_v3", "track_A_v3_2d"]:
        if k in dists:
            h, edges = np.histogram(dists[k]["c3_bonds_2d_A"], bins=bins_b, density=True)
            cent = 0.5 * (edges[:-1] + edges[1:])
            ls = ":" if "2d" in k else ("-." if "tfree" in k else "-")
            lw = 2.2 if "v4" in k else 1.5
            ax.plot(cent, h, ls=ls, lw=lw, color=colors[k], label=labels[k])
    ax.set_xlabel("2D Projected Si-C3 Bond Length (A)")
    ax.set_ylabel("Density")
    ax.set_title("A. Pillar 2: Forward MD vs STEM 35..49")
    ax.legend(frameon=False, fontsize=7.0, loc="upper right")

    # B: Pillar 3 Force RMSE vs Erhart-Albe & DFT Pass Summary
    ax = axes[0, 1]
    p3_rows = pillar3_out["rows"]
    x3 = np.arange(len(p3_rows))
    bars = ax.bar(
        x3,
        [rw["f_rmse_vs_ea_eV_A"] for rw in p3_rows],
        color=[colors.get(rw["model"], "#2563EB") for rw in p3_rows],
        alpha=0.9,
    )
    for bi, rw in enumerate(p3_rows):
        ok_n = int(rw["within_dft_r0"]) + int(rw["within_dft_k"]) + int(rw["within_dft_de"])
        tag = "DFT 3/3" if ok_n == 3 else f"DFT {ok_n}/3"
        ax.text(bi, bars[bi].get_height() + 0.16, tag, ha="center", fontsize=7.2, fontweight="bold", color="#065F46" if ok_n == 3 else "#991B1B")
    ax.set_xticks(x3)
    ax.set_xticklabels([labels.get(rw["model"], rw["model"]) for rw in p3_rows], rotation=18, ha="right", fontsize=7.6)
    ax.set_ylim(0, max(rw["f_rmse_vs_ea_eV_A"] for rw in p3_rows) + 1.2)
    ax.set_ylabel("Force RMSE vs Erhart-Albe (eV/A)")
    ax.set_title("B. Pillar 3: Erhart-Albe & DFT Brackets")

    # C: OOD 1 Uniaxial Tensile Stretching (0% -> 24%)
    ax = axes[0, 2]
    for model, cdict in ood_out["ood1_tensile"]["curves"].items():
        if model not in colors:
            continue
        ls = "--" if model == "erhart_albe" else (":" if "2d" in model else ("-." if "tfree" in model else "-"))
        lw = 2.2 if model in ("erhart_albe", "track_D_v4", "track_D_v4_tfree") else 1.4
        ax.plot(100.0 * np.asarray(cdict["strain"]), cdict["force_eV_A"], ls=ls, lw=lw, color=colors[model], label=labels[model])
    ax.set_xlabel("Uniaxial Tensile Strain (%)")
    ax.set_ylabel("Restoring Force / Chain (eV/A)")
    ax.set_title("C. OOD 1: Tensile Loading (0-24%)")
    ax.legend(frameon=False, fontsize=6.9, loc="upper left")

    # D: OOD 2 High-Temperature Thermal Shock (300 - 3500 K)
    ax = axes[1, 0]
    for row in ood_out["ood2_high_temp"]["rows"]:
        m = row["model"]
        if m not in colors:
            continue
        ls = ":" if "2d" in m else ("-." if "tfree" in m else "-")
        lw = 2.2 if "v4" in m else 1.4
        ax.plot(row["temps_K"], row["lindemann_ratio"], "o" + ls, lw=lw, ms=4, color=colors[m], label=labels[m])
    ax.axhline(0.15, color="#94A3B8", ls="--", lw=1.0, label="Melt threshold (0.15)")
    ax.set_xlabel("Temperature (K)")
    ax.set_ylabel("Lindemann Ratio sigma(r)/r0")
    ax.set_title("D. OOD 2: Thermal Shock (300-3500 K)")
    ax.legend(frameon=False, fontsize=6.9, loc="upper left")

    # E: OOD 3 Unseen Defect Topologies (Si-C4, Si-C2 Edge, Si-Si Dimer)
    ax = axes[1, 1]
    drows = [r for r in ood_out["ood3_defects"]["rows"] if r["model"] in colors]
    xd = np.arange(len(drows))
    wd = 0.25
    ax.bar(xd - wd, [rw["sic4_r_A"] for rw in drows], wd, color="#2563EB", label="Si-C4 Planar")
    ax.bar(xd, [rw["sic2_r_A"] for rw in drows], wd, color="#0D9488", label="Si-C2 Edge")
    ax.bar(xd + wd, [rw["sisi_dimer_r_A"] for rw in drows], wd, color="#EA580C", label="Si-Si Dimer")
    ax.set_xticks(xd)
    ax.set_xticklabels([labels[rw["model"]] for rw in drows], rotation=18, ha="right", fontsize=7.4)
    ax.set_ylabel("Relaxed 3D Bond Length (A)")
    ax.set_title("E. OOD 3: Unseen Defect Topologies")
    ax.legend(frameon=False, fontsize=7.0, loc="upper right", ncol=2)
    ax.set_ylim(0, 2.65)

    # F: OOD 4 Symmetric Si-C3 Umbrella Double-Well
    ax = axes[1, 2]
    zg = np.asarray(ood_out["ood4_umbrella"]["z_grid_A"], dtype=np.float64)
    for model, prof in ood_out["ood4_umbrella"]["profiles"].items():
        if model not in colors:
            continue
        ls = "--" if model == "erhart_albe" else (":" if "2d" in model else ("-." if "tfree" in model else "-"))
        lw = 2.2 if model in ("erhart_albe", "track_D_v4", "track_D_v4_tfree") else 1.4
        ax.plot(zg, prof, ls=ls, lw=lw, color=colors[model], label=labels[model])
    ax.axvline(0.0, color="#64748B", lw=0.8)
    ax.set_xlabel("Relative Pyramidal Height z_Si - z_C (A)")
    ax.set_ylabel("Inversion Energy E(z) - E_min (eV)")
    ax.set_title("F. OOD 4: Umbrella Double-Well")
    ax.set_ylim(-0.05, 2.38)
    ax.legend(frameon=False, fontsize=6.7, ncol=2, loc="upper center")

    fig.suptitle("EBD (Track D v4) Independent Validation: Held-Out STEM, DFT & All 4 OOD Stress Tests", fontsize=11.8, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
