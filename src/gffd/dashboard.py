"""Self-contained interactive HTML dashboard comparing v1, v2, and 3D consensus force fields."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from gffd.compute import EV_PER_A2_TO_NM, EV_PER_A_TO_NN

REFINEMENT_NOTES: dict[str, dict[str, str]] = {
    "track_A": {
        "v1": "All-Si PDF Boltzmann inversion + generic 2D->3D geometry rescale.",
        "v2": "Motif-pure Si-C3 interior PDF, well-core weighted Morse fit, JAX 3D network compliance factor, 40x bootstrap UQ.",
        "v3": "Decoupled local harmonic k_SiC calibration from Morse De shape (fixing v2 0.60 eV well depth), plus Si-C4 2D audit.",
    },
    "track_B": {
        "v1": "3D Morse patch fit on mean Si-C bond length and spread.",
        "v2": "5-observable 3D forward-projection IBI (Si-C mean, IQR, skew, C-Si-C angle, C-C spacing), 2-start Nelder-Mead, 3-fold UQ.",
        "v3": "Analytical JAX value_and_grad + L-BFGS-B optimization and consistent sigma_loc jitter across all 5 observables (Si-C3, Si-C4, C_near_Si).",
    },
    "track_C": {
        "v1": "2-body Tersoff host force subtraction in 2D without C-C-Si angular terms.",
        "v2": "Full JAX Tersoff 2-body + 3-body C-C-Si angular host subtraction, interior filter, 3D deprojection, inverse-variance binned fit + 30x bootstrap.",
        "v3": "Standalone 3D Dynamometer: 4-point quadrature localization-noise deconvolution on host Tersoff C bonds, autonomous Si-C3/C4 z-buckling, IQR-weighted fit.",
    },
    "track_D": {
        "v1": "Continuum isotropic 2*pi*mu_2D Eshelby dipole factor, fixed z=0.55 A.",
        "v2": "Calibrated discrete JAX graphene vacancy lattice Green's factor (~40 eV/A^2), self-consistent z-buckling, site-bootstrap UQ on r0 & k.",
        "v3": "Multipole Eshelby fit (C/r + D/r^3 + cos(3theta)/r^2 core correction) with calibrated E_2D spring coupling (~12-16 eV/A^2).",
    },
    "track_E": {
        "v1": "Plain MLP score net with wide multi-scale noise (0.04-0.12 A), yielding inflated kBT_eff and tail inversion.",
        "v2": "PhysicsResidualDSMNet (Morse baseline + decaying residual >2.35 A), tight noise schedule (0.025-0.070 A), sigma^2-deconvolved kBT_eff.",
        "v3": "Quintic C^2-smooth dissociation cutoff (2.05->2.55 A, fixing 2.0 A cusp) + multi-atom neighbor perturbation DSM + residual L2.",
    },
    "track_F": {
        "v1": "Naive finite-difference drift dx/dt at dt=33.5 s (decorrelated regime, negative R^2) + global MSM barrier.",
        "v2": "Ornstein-Uhlenbeck stationary cage-variance stiffness (exact in decorrelated limit) + 30x trajectory-bootstrapped MSM & Kramers barriers.",
        "v3": "OU cage stiffness divided by exact JAX 3D Hessian collective C-cage compliance factor + continuous-time Markov generator K = log(T)/dt.",
    },
    "track_G": {
        "v1": "Single-Gaussian latent-3D hierarchical likelihood sensitive to real-STEM tracking outliers.",
        "v2": "5% uniform outlier-mixture likelihood, jointly inferred lattice strain s_strain, physically anchored priors, Laplace Hessian UQ.",
        "v3": "Anchored by Track D temperature-free (r0, k) prior to break (De, kBT, sigma_strain) degeneracy + self-3D symbolic BIC discovery.",
    },
    "consensus_3d": {
        "consensus": "v2 Twin-calibrated inverse-error weighted consensus of 3D v2 tracks (B, C, D, G); runtime_s includes prerequisite B+C+D+G+A time.",
        "consensus_v3": "v3 parameter-specific Twin-weighted consensus (D+C+B+G for r0/k; B+C+G for De/Fmax), shared-error UQ, and full cumulative pipeline runtime.",
    },
}


def build_interactive_dashboard(
    records: list[dict[str, Any]],
    curves_dict: dict[str, np.ndarray],
    consensus_summary: dict[str, dict[str, Any]],
    truth_dict: dict[str, Any],
    truth_curves: dict[str, np.ndarray],
    output_html: Path,
    phase4_summary: dict[str, Any] | None = None,
) -> Path:
    """Write a 100% self-contained, zero-CDN interactive HTML dashboard for Phase 3/4 comparisons."""
    output_html.parent.mkdir(parents=True, exist_ok=True)

    # Convert curves to compact JSON-serializable lists (rounded to 4 decimals for clean size)
    serial_curves: dict[str, list[float]] = {}
    for k, arr in curves_dict.items():
        serial_curves[k] = [round(float(x), 4) for x in np.asarray(arr, dtype=np.float64)]

    serial_truth_curves = {
        "r_grid_A": [round(float(x), 4) for x in np.asarray(truth_curves["r_grid_A"], dtype=np.float64)],
        "u_sic_true_eV": [round(float(x), 4) for x in np.asarray(truth_curves["u_sic_true_eV"], dtype=np.float64)],
        "f_sic_true_eV_A": [round(float(x), 4) for x in np.asarray(truth_curves["f_sic_true_eV_A"], dtype=np.float64)],
        "u_cc_true_eV": [round(float(x), 4) for x in np.asarray(truth_curves.get("u_cc_true_eV", np.zeros_like(truth_curves["r_grid_A"])), dtype=np.float64)],
        "f_cc_true_eV_A": [round(float(x), 4) for x in np.asarray(truth_curves.get("f_cc_true_eV_A", np.zeros_like(truth_curves["r_grid_A"])), dtype=np.float64)],
    }

    payload = {
        "records": records,
        "curves": serial_curves,
        "consensus": consensus_summary,
        "truth_dict": {
            "params": truth_dict.get("params", {}),
            "k_sic_true_eV_A2": truth_dict.get("k_sic_true_eV_A2"),
            "fmax_sic_true_eV_A": truth_dict.get("fmax_sic_true_eV_A"),
            "si_c3_2d_proj_bond_mean_A": truth_dict.get("si_c3_2d_proj_bond_mean_A"),
            "si_c3_buckling_z_A": truth_dict.get("si_c3_buckling_z_A"),
        },
        "truth_curves": serial_truth_curves,
        "notes": REFINEMENT_NOTES,
        "phase4": phase4_summary,
        "constants": {
            "EV_PER_A_TO_NN": EV_PER_A_TO_NN,
            "EV_PER_A2_TO_NM": EV_PER_A2_TO_NM,
        },
    }

    # Prevent accidental </script> termination inside JSON
    json_blob = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Graphene Force-Field Discovery — Phase 3 Interactive Dashboard</title>
<style>
  :root {{
    --bg: #f8fafc;
    --card: #ffffff;
    --border: #e2e8f0;
    --text: #0f172a;
    --muted: #64748b;
    --accent: #2563eb;
    --good: #059669;
    --warn: #d97706;
    --bad: #dc2626;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    background: var(--bg); color: var(--text); font-size: 13.5px; line-height: 1.45;
  }}
  header {{
    background: #0f172a; color: #f8fafc; padding: 14px 24px;
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px;
  }}
  header h1 {{ margin: 0; font-size: 18px; font-weight: 700; letter-spacing: -0.01em; }}
  header .sub {{ color: #94a3b8; font-size: 12px; margin-top: 2px; }}
  .container {{ max-width: 1440px; margin: 0 auto; padding: 16px 20px 40px; }}
  .controls {{
    background: var(--card); border: 1px solid var(--border); border-radius: 10px;
    padding: 12px 16px; display: flex; flex-wrap: wrap; gap: 16px; align-items: center;
    box-shadow: 0 1px 2px rgba(15,23,42,0.04); margin-bottom: 16px;
  }}
  .ctrl-group {{ display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }}
  .ctrl-label {{ font-weight: 600; font-size: 12px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }}
  .btn {{
    border: 1px solid var(--border); background: #fff; color: var(--text);
    padding: 5px 11px; border-radius: 6px; cursor: pointer; font-size: 12.5px; font-weight: 500;
    transition: all 0.12s ease;
  }}
  .btn:hover {{ background: #f1f5f9; }}
  .btn.active {{ background: #0f172a; color: #fff; border-color: #0f172a; }}
  .track-pill {{
    display: inline-flex; align-items: center; gap: 5px; padding: 4px 9px; border-radius: 999px;
    border: 1px solid var(--border); cursor: pointer; font-size: 12px; font-weight: 600; background: #fff;
    user-select: none;
  }}
  .track-pill.off {{ opacity: 0.38; text-decoration: line-through; }}
  .swatch {{ width: 9px; height: 9px; border-radius: 50%; display: inline-block; }}
  .kpi-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; margin-bottom: 16px;
  }}
  .kpi {{
    background: var(--card); border: 1px solid var(--border); border-radius: 10px;
    padding: 12px 15px; box-shadow: 0 1px 2px rgba(15,23,42,0.03);
  }}
  .kpi .k-title {{ font-size: 11.5px; color: var(--muted); font-weight: 600; text-transform: uppercase; }}
  .kpi .k-val {{ font-size: 20px; font-weight: 700; margin: 4px 0 2px; font-variant-numeric: tabular-nums; }}
  .kpi .k-sub {{ font-size: 12px; color: var(--muted); }}
  .badge {{
    display: inline-block; padding: 1px 6px; border-radius: 4px; font-size: 11px; font-weight: 600;
    font-variant-numeric: tabular-nums;
  }}
  .badge.good {{ background: #dcfce7; color: #065f46; }}
  .badge.bad {{ background: #fee2e2; color: #991b1b; }}
  .badge.neutral {{ background: #f1f5f9; color: #475569; }}
  .grid-2 {{ display: grid; grid-template-columns: 1.25fr 1fr; gap: 16px; margin-bottom: 16px; }}
  @media (max-width: 1080px) {{ .grid-2 {{ grid-template-columns: 1fr; }} }}
  .panel {{
    background: var(--card); border: 1px solid var(--border); border-radius: 10px;
    padding: 14px 16px; box-shadow: 0 1px 2px rgba(15,23,42,0.03); margin-bottom: 16px;
  }}
  .panel-head {{
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
    gap: 8px; margin-bottom: 10px; border-bottom: 1px solid var(--border); padding-bottom: 8px;
  }}
  .panel-title {{ font-weight: 700; font-size: 14.5px; }}
  .svg-wrap {{ position: relative; width: 100%; }}
  svg.chart {{ width: 100%; height: auto; display: block; overflow: visible; }}
  .hover-readout {{
    margin-top: 8px; padding: 8px 10px; background: #f8fafc; border: 1px solid var(--border);
    border-radius: 6px; font-size: 12px; min-height: 40px; font-variant-numeric: tabular-nums;
  }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12.2px; font-variant-numeric: tabular-nums; }}
  th, td {{ padding: 7px 8px; border-bottom: 1px solid var(--border); text-align: right; white-space: nowrap; }}
  th:first-child, td:first-child, th:nth-child(2), td:nth-child(2), th:last-child, td:last-child {{ text-align: left; }}
  th {{
    background: #f8fafc; color: #334155; font-weight: 700; cursor: pointer; position: sticky; top: 0;
    user-select: none;
  }}
  th:hover {{ background: #eef2ff; }}
  tr:hover td {{ background: #f8fafc; }}
  tr.cons-row td {{ background: #eff6ff; font-weight: 600; }}
  td.note-cell {{ white-space: normal; max-width: 340px; font-size: 11.5px; color: #475569; }}
  .table-scroll {{ overflow-x: auto; max-height: 540px; }}
  select {{
    border: 1px solid var(--border); border-radius: 6px; padding: 4px 8px; background: #fff;
    font-size: 12.5px; color: var(--text);
  }}
</style>
</head>
<body>
<header>
  <div>
    <h1>Graphene Force-Field Discovery — Phase 3 Benchmark &amp; Consensus Dashboard</h1>
    <div class="sub">v1 Baselines vs v2 Refinements vs v3 Upgrades &amp; 3D Consensus | Calibrated scale ~0.1576 A/px | Cumulative Pipeline Timing</div>
  </div>
  <div id="header-dataset-tag" class="badge neutral">Dataset: Real STEM</div>
</header>

<div class="container">
  <div class="controls">
    <div class="ctrl-group">
      <span class="ctrl-label">Dataset:</span>
      <button class="btn active" data-ds="real_stem">Real HAADF-STEM</button>
      <button class="btn" data-ds="digital_twin">Digital Twin (Blind Truth)</button>
    </div>
    <div class="ctrl-group">
      <span class="ctrl-label">Variants:</span>
      <button class="btn active" data-var="all">All (v1 + v2 + v3 + Cons)</button>
      <button class="btn" data-var="v3_cons">v3 + Cons-v3</button>
      <button class="btn" data-var="v2_v3">v2 vs v3</button>
      <button class="btn" data-var="v1">v1 only</button>
    </div>
    <div class="ctrl-group">
      <span class="ctrl-label">Frame:</span>
      <button class="btn active" data-proj="all">All (3D + 2D)</button>
      <button class="btn" data-proj="3d">3D-Deprojected</button>
      <button class="btn" data-proj="2d">2D-Projected</button>
    </div>
    <div class="ctrl-group">
      <span class="ctrl-label">Timing:</span>
      <button class="btn active" data-tmode="pipeline">Cumulative Pipeline (s)</button>
      <button class="btn" data-tmode="self">Self / Marginal (s)</button>
    </div>
    <div class="ctrl-group" id="track-pills"></div>
  </div>

  <div class="kpi-grid" id="kpi-grid"></div>

  <div class="grid-2">
    <div class="panel">
      <div class="panel-head">
        <span class="panel-title">Interactive Force-Field &amp; Residual Explorer</span>
        <div class="ctrl-group">
          <button class="btn active" data-mode="f_sic">F_SiC(r)</button>
          <button class="btn" data-mode="u_sic">U_SiC(r)</button>
          <button class="btn" data-mode="res_f">Residual dF(r)</button>
          <button class="btn" data-mode="f_cc">F_CC(r)</button>
          <select id="zoom-select">
            <option value="well">Zoom: Bond Well (1.40 - 2.35 A)</option>
            <option value="full">Zoom: Full (1.00 - 3.20 A)</option>
            <option value="tail">Zoom: Dissociation (1.70 - 3.00 A)</option>
          </select>
        </div>
      </div>
      <div class="svg-wrap"><svg id="curve-svg" class="chart" viewBox="0 0 740 370"></svg></div>
      <div class="hover-readout" id="curve-readout">Move mouse across the plot to inspect exact U(r), F(r) [eV/A &amp; nN], and residuals. Dashed = v1, Solid = v2 / Consensus 3D, Shaded = +-1 sigma epistemic spread.</div>
    </div>

    <div class="panel">
      <div class="panel-head">
        <span class="panel-title">Accuracy vs Residual vs Compute Cost (Pareto)</span>
        <div class="ctrl-group">
          <label class="ctrl-label" for="px-axis">X:</label>
          <select id="px-axis">
            <option value="runtime_s">Compute Runtime (s, log)</option>
            <option value="heldout_w1_sic_A">Held-Out W1 Si-C (A)</option>
            <option value="heldout_ks_sic">Held-Out KS Statistic</option>
          </select>
          <label class="ctrl-label" for="py-axis">Y:</label>
          <select id="py-axis">
            <option value="heldout_w1_sic_A">Held-Out W1 Si-C (A)</option>
            <option value="heldout_ks_sic">Held-Out KS Statistic</option>
            <option value="heldout_nll_sic">Held-Out NLL</option>
            <option value="twin_force_rmse_eV_A">Twin Force RMSE (eV/A)</option>
            <option value="twin_k_rel_err_pct">Twin |k rel err| (%)</option>
            <option value="twin_r0_err_abs">Twin |r0 err| (A)</option>
          </select>
        </div>
      </div>
      <div class="svg-wrap"><svg id="pareto-svg" class="chart" viewBox="0 0 560 370"></svg></div>
      <div class="hover-readout" id="pareto-readout">Hollow circles = v1, Filled triangles = v2, Arrows = v1 -&gt; v2 trajectory, Star = Consensus 3D. Hover any point for details.</div>
    </div>
  </div>

  <div class="panel">
    <div class="panel-head">
      <span class="panel-title">Paired Track Comparison: v1 Baseline vs v2 Refined</span>
      <div class="ctrl-group">
        <label class="ctrl-label" for="bar-metric">Metric:</label>
        <select id="bar-metric">
          <option value="heldout_w1_sic_A">Held-Out Si-C W1 (A) [lower better]</option>
          <option value="heldout_ks_sic">Held-Out KS Statistic [lower better]</option>
          <option value="heldout_nll_sic">Held-Out NLL [lower better]</option>
          <option value="twin_force_rmse_eV_A">Twin Force RMSE (eV/A) [lower better]</option>
          <option value="twin_r0_err_abs">Twin |r0 error| (A) [lower better]</option>
          <option value="twin_k_rel_err_pct">Twin |k rel error| (%) [lower better]</option>
          <option value="runtime_s">Compute Runtime (s) [lower better]</option>
        </select>
      </div>
    </div>
    <div class="svg-wrap"><svg id="bar-svg" class="chart" viewBox="0 0 1320 260"></svg></div>
  </div>

  <div class="panel">
    <div class="panel-head">
      <span class="panel-title">Full Variant Scoreboard, Residuals, Physical Parameters &amp; Compute Cost (click headers to sort)</span>
      <span class="badge neutral" id="row-count-badge">0 rows</span>
    </div>
    <div class="table-scroll">
      <table id="score-table">
        <thead>
          <tr>
            <th data-col="track_id">Track</th>
            <th data-col="variant">Var</th>
            <th data-col="is_3d_deprojected">Frame</th>
            <th data-col="r0_sic_A">r0 (A)</th>
            <th data-col="k_sic_eV_A2">k (eV/A^2)</th>
            <th data-col="k_sic_N_m">k (N/m)</th>
            <th data-col="de_sic_eV">De (eV)</th>
            <th data-col="fmax_sic_nN">Fmax (nN)</th>
            <th data-col="buckling_z_A">z (A)</th>
            <th data-col="heldout_w1_sic_A">W1 (A)</th>
            <th data-col="heldout_ks_sic">KS</th>
            <th data-col="heldout_nll_sic">NLL</th>
            <th data-col="twin_r0_err_abs">|dr0| Twin</th>
            <th data-col="twin_k_rel_err_pct">|dk| Twin %</th>
            <th data-col="twin_force_rmse_eV_A">F RMSE</th>
            <th data-col="runtime_s">Pipeline (s)</th>
            <th data-col="self_time_s">Self (s)</th>
            <th data-col="note">Refinement &amp; Method Summary</th>
          </tr>
        </thead>
        <tbody></tbody>
      </table>
    </div>
  </div>

  <div class="panel" id="phase4-panel" style="display:none;">
    <div class="panel-head">
      <span class="panel-title">Phase 4 Independent Validation: Forward 3D MD, Erhart-Albe Tersoff &amp; OOD Generalization</span>
      <span class="badge good">4-Pillar + OOD Suite</span>
    </div>
    <div class="table-scroll" id="phase4-tables"></div>
  </div>
</div>

<script id="gffd-data" type="application/json">{json_blob}</script>
<script>
(function() {{
  const DATA = JSON.parse(document.getElementById("gffd-data").textContent);
  const TRACK_ORDER = ["track_A","track_B","track_C","track_D","track_E","track_F","track_G","consensus_3d"];
  const COLORS = {{
    track_A: "#2563EB", track_B: "#0D9488", track_C: "#EA580C",
    track_D: "#D97706", track_E: "#7C3AED", track_F: "#475569",
    track_G: "#DC2626", consensus_3d: "#0F172A"
  }};
  const LABELS = {{
    track_A: "A (PMF)", track_B: "B (3D IBI)", track_C: "C (Dynam.)",
    track_D: "D (Dipole)", track_E: "E (Score)", track_F: "F (OU/MSM)",
    track_G: "G (Latent3D)", consensus_3d: "Cons-3D"
  }};

  const state = {{
    dataset: "real_stem",
    variantFilter: "all",
    projFilter: "all",
    timingMode: "pipeline",
    curveMode: "f_sic",
    zoom: "well",
    pxAxis: "runtime_s",
    pyAxis: "heldout_w1_sic_A",
    barMetric: "heldout_w1_sic_A",
    sortCol: "heldout_w1_sic_A",
    sortAsc: true,
    activeTracks: new Set(TRACK_ORDER)
  }};

  // Enrich records with derived fields
  for (const r of DATA.records) {{
    r.k_sic_N_m = r.k_sic_eV_A2 * DATA.constants.EV_PER_A2_TO_NM;
    r.fmax_sic_nN = r.fmax_sic_eV_A * DATA.constants.EV_PER_A_TO_NN;
    r.heldout_ks_sic = r.extras && r.extras.heldout_ks_sic != null ? r.extras.heldout_ks_sic : null;
    r.heldout_nll_sic = r.extras && r.extras.heldout_nll_sic != null ? r.extras.heldout_nll_sic : null;
    r.twin_r0_err_abs = r.twin_r0_err_A != null ? Math.abs(r.twin_r0_err_A) : null;
    r.twin_k_rel_err_pct = r.twin_k_rel_err != null ? Math.abs(r.twin_k_rel_err) * 100.0 : null;
    r.self_time_s = r.self_runtime_s != null ? r.self_runtime_s : r.runtime_s;
    const noteMap = DATA.notes[r.track_id] || {{}};
    r.note = noteMap[r.variant] || r.name;
  }}

  function metricVal(r, key) {{
    if (key === "runtime_s") {{
      return state.timingMode === "self" ? r.self_time_s : r.runtime_s;
    }}
    return r[key];
  }}

  function isCons(r) {{
    return r.variant === "consensus" || r.variant === "consensus_v3";
  }}

  function buildTrackPills() {{
    const wrap = document.getElementById("track-pills");
    wrap.innerHTML = '<span class="ctrl-label">Tracks:</span>';
    for (const tid of TRACK_ORDER) {{
      const el = document.createElement("span");
      el.className = "track-pill" + (state.activeTracks.has(tid) ? "" : " off");
      el.innerHTML = `<span class="swatch" style="background:${{COLORS[tid]}}"></span>${{LABELS[tid]}}`;
      el.onclick = () => {{
        if (state.activeTracks.has(tid)) state.activeTracks.delete(tid);
        else state.activeTracks.add(tid);
        el.classList.toggle("off");
        renderAll();
      }};
      wrap.appendChild(el);
    }}
  }}

  function visibleRecords() {{
    return DATA.records.filter(r => {{
      if (r.dataset !== state.dataset) return false;
      if (!state.activeTracks.has(r.track_id)) return false;
      if (state.variantFilter === "v3_cons" && !(r.variant === "v3" || r.variant === "consensus_v3")) return false;
      if (state.variantFilter === "v2_v3" && !(r.variant === "v2" || r.variant === "v3" || isCons(r))) return false;
      if (state.variantFilter === "v1" && r.variant !== "v1") return false;
      if (state.projFilter === "3d" && !r.is_3d_deprojected) return false;
      if (state.projFilter === "2d" && r.is_3d_deprojected) return false;
      return true;
    }});
  }}

  function fmt(v, d=3) {{
    return (v == null || !isFinite(v)) ? "—" : Number(v).toFixed(d);
  }}

  function renderKPIs() {{
    const dsRecs = DATA.records.filter(r => r.dataset === state.dataset);
    const v1s = dsRecs.filter(r => r.variant === "v1");
    const v3s = dsRecs.filter(r => r.variant === "v3");
    const latestTracks = v3s.length ? v3s : dsRecs.filter(r => r.variant === "v2");
    const latestTag = v3s.length ? "v3" : "v2";
    const cons = dsRecs.find(r => r.variant === "consensus_v3") || dsRecs.find(r => r.track_id === "consensus_3d");
    const csum = DATA.consensus[state.dataset + "_v3"] || DATA.consensus[state.dataset] || {{}};

    const bestW1_v1 = Math.min(...v1s.map(r => r.heldout_w1_sic_A ?? 99));
    const bestW1_latest = Math.min(...latestTracks.map(r => r.heldout_w1_sic_A ?? 99));
    const w1Gain = bestW1_v1 > 0 ? 100 * (bestW1_v1 - bestW1_latest) / bestW1_v1 : 0;

    const totalTimeLatest = latestTracks.reduce((s, r) => s + (r.self_time_s || 0), 0);
    const fastestLatest = latestTracks.slice().sort((a,b) => metricVal(a, "runtime_s") - metricVal(b, "runtime_s"))[0];
    const consTime = cons ? metricVal(cons, "runtime_s") : null;

    const r0m = csum.r0_sic_3d_A ? csum.r0_sic_3d_A.mean : cons?.r0_sic_A;
    const r0s = csum.r0_sic_3d_A ? csum.r0_sic_3d_A.total_std : cons?.r0_sic_err_A;
    const km = csum.k_sic_3d_eV_A2 ? csum.k_sic_3d_eV_A2.mean : cons?.k_sic_eV_A2;
    const ks = csum.k_sic_3d_eV_A2 ? csum.k_sic_3d_eV_A2.total_std : cons?.k_sic_err_eV_A2;
    const dem = csum.de_sic_3d_eV ? csum.de_sic_3d_eV.mean : cons?.de_sic_eV;
    const des = csum.de_sic_3d_eV ? csum.de_sic_3d_eV.total_std : cons?.de_sic_err_eV;
    const zm = csum.buckling_z_A ? csum.buckling_z_A.mean : cons?.buckling_z_A;

    let fourthCard = "";
    if (state.dataset === "digital_twin") {{
      const bestF_v1 = Math.min(...v1s.map(r => r.twin_force_rmse_eV_A ?? 99));
      const bestF_latest = Math.min(...latestTracks.map(r => r.twin_force_rmse_eV_A ?? 99));
      fourthCard = `
        <div class="kpi">
          <div class="k-title">Digital Twin Blind Force RMSE</div>
          <div class="k-val">${{fmt(cons?.twin_force_rmse_eV_A, 3)}} eV/A</div>
          <div class="k-sub">${{cons?.variant || 'Cons'}} | Best ${{latestTag}}: ${{fmt(bestF_latest,3)}} vs v1: ${{fmt(bestF_v1,3)}}</div>
        </div>`;
    }} else {{
      const d2 = csum.projected_2d || {{}};
      const r02 = d2.r0_sic_2d_A ? d2.r0_sic_2d_A.mean : null;
      const k2 = d2.k_sic_2d_eV_A2 ? d2.k_sic_2d_eV_A2.mean : null;
      fourthCard = `
        <div class="kpi">
          <div class="k-title">2D-Projected vs 3D Foreshortening</div>
          <div class="k-val">${{fmt(r02, 3)}} A (2D)</div>
          <div class="k-sub">k_2D=${{fmt(k2, 2)}} eV/A^2 vs r0_3D=${{fmt(r0m, 3)}} A, z=${{fmt(zm, 2)}} A</div>
        </div>`;
    }}

    document.getElementById("kpi-grid").innerHTML = `
      <div class="kpi">
        <div class="k-title">Consensus 3D r0(Si-C)</div>
        <div class="k-val">${{fmt(r0m, 4)}} +/- ${{fmt(r0s, 4)}} A</div>
        <div class="k-sub">z_Si-C3 = ${{fmt(zm, 3)}} A | Cons W1 = ${{fmt(cons?.heldout_w1_sic_A, 4)}} A</div>
      </div>
      <div class="kpi">
        <div class="k-title">Consensus 3D Stiffness &amp; Well</div>
        <div class="k-val">${{fmt(km, 2)}} +/- ${{fmt(ks, 2)}} eV/A^2</div>
        <div class="k-sub">${{fmt((km||0)*DATA.constants.EV_PER_A2_TO_NM, 1)}} N/m | De = ${{fmt(dem, 2)}} +/- ${{fmt(des, 2)}} eV</div>
      </div>
      <div class="kpi">
        <div class="k-title">Best Held-Out Si-C W1 (${{latestTag}})</div>
        <div class="k-val">${{fmt(bestW1_latest, 4)}} A <span class="badge ${{w1Gain >= 0 ? 'good':'bad'}}">${{w1Gain >= 0 ? '-': '+'}}${{Math.abs(w1Gain).toFixed(1)}}% vs v1</span></div>
        <div class="k-sub">v1 best: ${{fmt(bestW1_v1, 4)}} A</div>
      </div>
      ${{fourthCard}}
      <div class="kpi">
        <div class="k-title">Compute Budget (${{latestTag}} + Cons)</div>
        <div class="k-val">Cons: ${{fmt(consTime, 2)}} s</div>
        <div class="k-sub">All 7 ${{latestTag}}: ${{totalTimeLatest.toFixed(1)}}s | Fastest: ${{fastestLatest ? LABELS[fastestLatest.track_id] + ' (' + fmt(metricVal(fastestLatest,'runtime_s'),2) + 's)' : '—'}}</div>
      </div>
    `;
  }}

  function curveKey(r) {{
    return `${{r.dataset}}_${{r.track_id}}_${{r.variant}}`;
  }}

  function renderCurveChart() {{
    const svg = document.getElementById("curve-svg");
    const recs = visibleRecords();
    const W = 740, H = 370, M = {{l: 56, r: 18, t: 18, b: 42}};
    const pw = W - M.l - M.r, ph = H - M.t - M.b;

    let xmin = 1.40, xmax = 2.35;
    if (state.zoom === "full") {{ xmin = 1.00; xmax = 3.20; }}
    else if (state.zoom === "tail") {{ xmin = 1.70; xmax = 3.00; }}

    const mode = state.curveMode;
    const rGrid = DATA.truth_curves.r_grid_A;
    const idxRange = [];
    for (let i = 0; i < rGrid.length; i++) {{
      if (rGrid[i] >= xmin - 1e-9 && rGrid[i] <= xmax + 1e-9) idxRange.push(i);
    }}

    const consRec = DATA.records.find(r => r.dataset === state.dataset && r.variant === "consensus_v3")
      || DATA.records.find(r => r.dataset === state.dataset && r.track_id === "consensus_3d");
    const consKey = consRec ? curveKey(consRec) : null;
    const refArr = (state.dataset === "digital_twin")
      ? (mode === "u_sic" ? DATA.truth_curves.u_sic_true_eV : mode === "f_cc" ? DATA.truth_curves.f_cc_true_eV_A : DATA.truth_curves.f_sic_true_eV_A)
      : (consKey && DATA.curves[consKey + (mode === "u_sic" ? "_u_sic" : mode === "f_cc" ? "_f_cc" : "_f_sic")] ? DATA.curves[consKey + (mode === "u_sic" ? "_u_sic" : mode === "f_cc" ? "_f_cc" : "_f_sic")] : null);

    let yMin = -6.0, yMax = 8.0;
    if (mode === "u_sic") {{ yMin = -7.0; yMax = 5.0; }}
    else if (mode === "res_f") {{ yMin = -4.0; yMax = 4.0; }}
    else if (mode === "f_cc") {{ yMin = -12.0; yMax = 14.0; }}

    const sx = r => M.l + ((r - xmin) / (xmax - xmin)) * pw;
    const sy = y => M.t + ph - ((Math.max(yMin, Math.min(yMax, y)) - yMin) / (yMax - yMin)) * ph;

    let parts = [];
    // Gridlines
    for (let g = 0; g <= 5; g++) {{
      const xv = xmin + (g / 5) * (xmax - xmin);
      const px = sx(xv);
      parts.push(`<line x1="${{px}}" y1="${{M.t}}" x2="${{px}}" y2="${{M.t+ph}}" stroke="#e2e8f0" stroke-width="1"/>`);
      parts.push(`<text x="${{px}}" y="${{M.t+ph+16}}" text-anchor="middle" fill="#64748b" font-size="11">${{xv.toFixed(2)}}</text>`);
    }}
    for (let g = 0; g <= 4; g++) {{
      const yv = yMin + (g / 4) * (yMax - yMin);
      const py = sy(yv);
      parts.push(`<line x1="${{M.l}}" y1="${{py}}" x2="${{M.l+pw}}" y2="${{py}}" stroke="${{Math.abs(yv)<1e-6?'#94a3b8':'#e2e8f0'}}" stroke-width="${{Math.abs(yv)<1e-6?1.4:1}}"/>`);
      parts.push(`<text x="${{M.l-8}}" y="${{py+4}}" text-anchor="end" fill="#64748b" font-size="11">${{yv.toFixed(1)}}</text>`);
    }}

    // Zero force line
    if (yMin < 0 && yMax > 0) {{
      parts.push(`<line x1="${{M.l}}" y1="${{sy(0)}}" x2="${{M.l+pw}}" y2="${{sy(0)}}" stroke="#94a3b8" stroke-dasharray="3,3" stroke-width="1"/>`);
    }}

    // DFT reference equilibrium band for Si-C3 (3D)
    if (state.dataset === "real_stem" && mode !== "f_cc" && xmax > 1.72 && xmin < 1.80) {{
      const x1 = sx(Math.max(xmin, 1.72)), x2 = sx(Math.min(xmax, 1.80));
      parts.push(`<rect x="${{x1}}" y="${{M.t}}" width="${{Math.max(1,x2-x1)}}" height="${{ph}}" fill="#10b981" fill-opacity="0.10"/>`);
    }}

    // Consensus 1-sigma envelope if visible
    if (consRec && state.activeTracks.has("consensus_3d") && (mode === "f_sic" || mode === "u_sic")) {{
      const p16 = consRec.extras[mode === "u_sic" ? "u_sic_p16_eV" : "f_sic_p16_eV_A"];
      const p84 = consRec.extras[mode === "u_sic" ? "u_sic_p84_eV" : "f_sic_p84_eV_A"];
      if (p16 && p84) {{
        const topPts = idxRange.map(i => `${{sx(rGrid[i]).toFixed(1)}},${{sy(p84[i]).toFixed(1)}}`);
        const botPts = idxRange.slice().reverse().map(i => `${{sx(rGrid[i]).toFixed(1)}},${{sy(p16[i]).toFixed(1)}}`);
        parts.push(`<polygon points="${{topPts.concat(botPts).join(' ')}}" fill="#93c5fd" fill-opacity="0.32"/>`);
      }}
    }}

    // Series curves
    const plotted = [];
    for (const r of recs) {{
      const k = curveKey(r);
      const suffix = mode === "u_sic" ? "_u_sic" : mode === "f_cc" ? "_f_cc" : "_f_sic";
      const arr = DATA.curves[k + suffix];
      if (!arr) continue;
      const yArr = mode === "res_f" && refArr ? arr.map((v, idx) => v - refArr[idx]) : arr;
      const pts = idxRange.map(i => `${{sx(rGrid[i]).toFixed(1)}},${{sy(yArr[i]).toFixed(1)}}`).join(" ");
      const dash = r.variant === "v1" ? "5,4" : (r.is_3d_deprojected ? "none" : "2,2");
      const width = isCons(r) ? 2.8 : (r.variant === "v3" ? 2.1 : (r.variant === "v2" ? 1.5 : 1.1));
      const alpha = r.variant === "v1" ? 0.45 : (r.variant === "v2" ? 0.68 : 0.95);
      parts.push(`<polyline fill="none" stroke="${{COLORS[r.track_id]}}" stroke-width="${{width}}" stroke-opacity="${{alpha}}" stroke-dasharray="${{dash}}" points="${{pts}}"/>`);
      plotted.push({{ r, yArr }});
    }}

    // Digital twin truth overlay
    if (state.dataset === "digital_twin" && mode !== "res_f" && refArr) {{
      const pts = idxRange.map(i => `${{sx(rGrid[i]).toFixed(1)}},${{sy(refArr[i]).toFixed(1)}}`).join(" ");
      parts.push(`<polyline fill="none" stroke="#111827" stroke-width="2.2" stroke-dasharray="7,4" points="${{pts}}"/>`);
    }}

    const yLabel = mode === "u_sic" ? "U_SiC (eV)" : mode === "res_f" ? "Residual dF_SiC (eV/A)" : mode === "f_cc" ? "F_CC (eV/A)" : "F_SiC (eV/A)";
    parts.push(`<text x="${{M.l + pw/2}}" y="${{H - 6}}" text-anchor="middle" fill="#334155" font-size="12" font-weight="600">r (A)</text>`);
    parts.push(`<text x="15" y="${{M.t + ph/2}}" text-anchor="middle" fill="#334155" font-size="12" font-weight="600" transform="rotate(-90 15 ${{M.t+ph/2}})">${{yLabel}}</text>`);
    parts.push(`<line id="crosshair-v" x1="-10" y1="${{M.t}}" x2="-10" y2="${{M.t+ph}}" stroke="#0f172a" stroke-opacity="0.35" stroke-width="1"/>`);
    parts.push(`<rect id="hover-capture" x="${{M.l}}" y="${{M.t}}" width="${{pw}}" height="${{ph}}" fill="transparent"/>`);

    svg.innerHTML = parts.join("");

    const cap = document.getElementById("hover-capture");
    const cross = document.getElementById("crosshair-v");
    const readout = document.getElementById("curve-readout");
    cap.onmousemove = (ev) => {{
      const rect = svg.getBoundingClientRect();
      const xSvg = ((ev.clientX - rect.left) / rect.width) * W;
      const rVal = xmin + ((xSvg - M.l) / pw) * (xmax - xmin);
      if (rVal < xmin || rVal > xmax) return;
      cross.setAttribute("x1", xSvg);
      cross.setAttribute("x2", xSvg);
      const idx = Math.max(0, Math.min(rGrid.length - 1, Math.round((rVal - rGrid[0]) / 0.01)));
      const bits = [];
      if (state.dataset === "digital_twin" && refArr && mode !== "res_f") {{
        bits.push(`<b>Twin Truth:</b> ${{refArr[idx].toFixed(3)}}`);
      }}
      for (const item of plotted.slice(0, 8)) {{
        const lbl = `${{LABELS[item.r.track_id]}} [${{item.r.variant}}]`;
        const val = item.yArr[idx];
        const extra = (mode === "f_sic" || mode === "res_f") ? ` (${{(val*DATA.constants.EV_PER_A_TO_NN).toFixed(2)}} nN)` : "";
        bits.push(`<span style="color:${{COLORS[item.r.track_id]}}"><b>${{lbl}}:</b> ${{val.toFixed(3)}}${{extra}}</span>`);
      }}
      readout.innerHTML = `<b>r = ${{rGrid[idx].toFixed(2)}} A</b> | ` + bits.join(" &nbsp;|&nbsp; ");
    }};
  }}

  function renderParetoChart() {{
    const svg = document.getElementById("pareto-svg");
    const recs = visibleRecords().filter(r => metricVal(r, state.pxAxis) != null && metricVal(r, state.pyAxis) != null);
    const W = 560, H = 370, M = {{l: 58, r: 20, t: 20, b: 44}};
    const pw = W - M.l - M.r, ph = H - M.t - M.b;

    if (!recs.length) {{
      svg.innerHTML = `<text x="${{W/2}}" y="${{H/2}}" text-anchor="middle" fill="#64748b">No metrics available for current filter/axis selection (try switching dataset to Digital Twin for Twin error axes).</text>`;
      return;
    }}

    const isLogX = state.pxAxis === "runtime_s";
    const xRaw = recs.map(r => isLogX ? Math.log10(Math.max(metricVal(r, state.pxAxis), 1e-3)) : metricVal(r, state.pxAxis));
    const yRaw = recs.map(r => metricVal(r, state.pyAxis));

    let xmin = Math.min(...xRaw), xmax = Math.max(...xRaw);
    let ymin = Math.min(...yRaw), ymax = Math.max(...yRaw);
    const dx = Math.max(xmax - xmin, 0.05) * 0.12;
    const dy = Math.max(ymax - ymin, 0.02) * 0.14;
    xmin -= dx; xmax += dx; ymin = Math.max(0, ymin - dy); ymax += dy;

    const sx = v => M.l + (((isLogX ? Math.log10(Math.max(v, 1e-3)) : v) - xmin) / (xmax - xmin)) * pw;
    const sy = v => M.t + ph - ((v - ymin) / (ymax - ymin)) * ph;

    let parts = [
      `<defs><marker id="arr" markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto"><path d="M0,0 L6,3 L0,6 Z" fill="#64748b"/></marker></defs>`
    ];

    for (let g = 0; g <= 4; g++) {{
      const xv = xmin + (g / 4) * (xmax - xmin);
      const px = M.l + (g / 4) * pw;
      parts.push(`<line x1="${{px}}" y1="${{M.t}}" x2="${{px}}" y2="${{M.t+ph}}" stroke="#e2e8f0"/>`);
      const lbl = isLogX ? Math.pow(10, xv).toFixed(xv < 0 ? 2 : 1) + "s" : xv.toFixed(3);
      parts.push(`<text x="${{px}}" y="${{M.t+ph+16}}" text-anchor="middle" fill="#64748b" font-size="11">${{lbl}}</text>`);

      const yv = ymin + (g / 4) * (ymax - ymin);
      const py = M.t + ph - (g / 4) * ph;
      parts.push(`<line x1="${{M.l}}" y1="${{py}}" x2="${{M.l+pw}}" y2="${{py}}" stroke="#e2e8f0"/>`);
      parts.push(`<text x="${{M.l-8}}" y="${{py+4}}" text-anchor="end" fill="#64748b" font-size="11">${{yv.toFixed(yv >= 10 ? 1 : 3)}}</text>`);
    }}

    // Draw v1 -> v2 -> v3 progression arrows
    for (const tid of TRACK_ORDER) {{
      const seq = ["v1","v2","v3"].map(v => recs.find(r => r.track_id === tid && r.variant === v)).filter(Boolean);
      for (let k = 0; k < seq.length - 1; k++) {{
        const a = seq[k], b = seq[k + 1];
        parts.push(`<line x1="${{sx(metricVal(a, state.pxAxis))}}" y1="${{sy(metricVal(a, state.pyAxis))}}" x2="${{sx(metricVal(b, state.pxAxis))}}" y2="${{sy(metricVal(b, state.pyAxis))}}" stroke="${{COLORS[tid]}}" stroke-opacity="0.55" stroke-width="1.35" marker-end="url(#arr)"/>`);
      }}
    }}

    // Points
    for (let i = 0; i < recs.length; i++) {{
      const r = recs[i];
      const cx = sx(metricVal(r, state.pxAxis)), cy = sy(metricVal(r, state.pyAxis));
      const col = COLORS[r.track_id];
      if (isCons(r)) {{
        const fillC = r.variant === "consensus_v3" ? "#0f172a" : "#475569";
        parts.push(`<circle cx="${{cx}}" cy="${{cy}}" r="7.5" fill="${{fillC}}" stroke="#fbbf24" stroke-width="2" class="pt" data-idx="${{i}}"/>`);
      }} else if (r.variant === "v1") {{
        parts.push(`<circle cx="${{cx}}" cy="${{cy}}" r="5.0" fill="#fff" stroke="${{col}}" stroke-width="2" class="pt" data-idx="${{i}}"/>`);
      }} else if (r.variant === "v2") {{
        parts.push(`<rect x="${{cx-4.5}}" y="${{cy-4.5}}" width="9" height="9" fill="#fff" stroke="${{col}}" stroke-width="2" class="pt" data-idx="${{i}}"/>`);
      }} else {{
        parts.push(`<polygon points="${{cx}},${{cy-6.8}} ${{cx-6.2}},${{cy+5.2}} ${{cx+6.2}},${{cy+5.2}}" fill="${{col}}" class="pt" data-idx="${{i}}"/>`);
      }}
      const vtag = r.variant === "consensus_v3" ? "v3" : (r.variant === "consensus" ? "v2" : r.variant);
      parts.push(`<text x="${{cx+8}}" y="${{cy+3}}" font-size="10.2" fill="#334155" font-weight="${{r.variant==='v3'||r.variant==='consensus_v3'?'700':'400'}}">${{r.track_id.replace('track_','').replace('consensus_3d','Cons')}}_${{vtag}}</text>`);
    }}

    const xTxtRaw = document.querySelector(`#px-axis option[value="${{state.pxAxis}}"]`).textContent;
    const xTxt = state.pxAxis === "runtime_s" ? (state.timingMode === "self" ? "Self Runtime (s, log)" : "Cumulative Pipeline Runtime (s, log)") : xTxtRaw;
    const yTxt = document.querySelector(`#py-axis option[value="${{state.pyAxis}}"]`).textContent;
    parts.push(`<text x="${{M.l+pw/2}}" y="${{H-6}}" text-anchor="middle" fill="#334155" font-size="12" font-weight="600">${{xTxt}}</text>`);
    parts.push(`<text x="15" y="${{M.t+ph/2}}" text-anchor="middle" fill="#334155" font-size="12" font-weight="600" transform="rotate(-90 15 ${{M.t+ph/2}})">${{yTxt}}</text>`);
    svg.innerHTML = parts.join("");

    const readout = document.getElementById("pareto-readout");
    svg.querySelectorAll(".pt").forEach(el => {{
      el.onmouseenter = () => {{
        const r = recs[Number(el.dataset.idx)];
        readout.innerHTML = `<b>${{LABELS[r.track_id]}} (${{r.variant}})</b> | W1=${{fmt(r.heldout_w1_sic_A,4)}} A | KS=${{fmt(r.heldout_ks_sic,3)}} | r0=${{fmt(r.r0_sic_A,3)}} A | k=${{fmt(r.k_sic_eV_A2,2)}} eV/A^2 | Pipeline=${{fmt(r.runtime_s,2)}} s | Self=${{fmt(r.self_time_s,2)}} s`;
      }};
    }});
  }}

  function renderBarChart() {{
    const svg = document.getElementById("bar-svg");
    const metric = state.barMetric;
    const tracks = ["track_A","track_B","track_C","track_D","track_E","track_F","track_G"];
    const dsRecs = DATA.records.filter(r => r.dataset === state.dataset);
    const W = 1320, H = 260, M = {{l: 58, r: 24, t: 22, b: 36}};
    const pw = W - M.l - M.r, ph = H - M.t - M.b;

    const vals = [];
    for (const t of tracks) {{
      for (const v of ["v1","v2","v3"]) {{
        const rec = dsRecs.find(r => r.track_id === t && r.variant === v);
        if (rec && metricVal(rec, metric) != null) vals.push(metricVal(rec, metric));
      }}
    }}
    const cons2 = dsRecs.find(r => r.variant === "consensus");
    const cons3 = dsRecs.find(r => r.variant === "consensus_v3");
    if (cons2 && metricVal(cons2, metric) != null) vals.push(metricVal(cons2, metric));
    if (cons3 && metricVal(cons3, metric) != null) vals.push(metricVal(cons3, metric));

    if (!vals.length) {{
      svg.innerHTML = `<text x="${{W/2}}" y="${{H/2}}" text-anchor="middle" fill="#64748b">Selected metric is only defined on Digital Twin dataset.</text>`;
      return;
    }}

    const ymax = Math.max(...vals) * 1.15 || 1.0;
    const sy = v => M.t + ph - (Math.max(0, v) / ymax) * ph;
    const groups = tracks.concat(["consensus_3d"]);
    const gw = pw / groups.length;
    const bw = Math.min(26, gw * 0.25);

    let parts = [];
    for (let g = 0; g <= 4; g++) {{
      const yv = (g / 4) * ymax;
      const py = sy(yv);
      parts.push(`<line x1="${{M.l}}" y1="${{py}}" x2="${{M.l+pw}}" y2="${{py}}" stroke="#e2e8f0"/>`);
      parts.push(`<text x="${{M.l-8}}" y="${{py+4}}" text-anchor="end" fill="#64748b" font-size="11">${{yv.toFixed(yv >= 10 ? 1 : 3)}}</text>`);
    }}

    groups.forEach((tid, idx) => {{
      const cx = M.l + (idx + 0.5) * gw;
      parts.push(`<text x="${{cx}}" y="${{M.t+ph+20}}" text-anchor="middle" fill="#0f172a" font-size="12" font-weight="600">${{LABELS[tid]}}</text>`);
      if (tid === "consensus_3d") {{
        const cItems = [[cons2, "#64748b", -bw/2 - 2], [cons3, "#0f172a", bw/2 + 2]];
        cItems.forEach(([cObj, fillC, dx]) => {{
          if (cObj && metricVal(cObj, metric) != null) {{
            const v = metricVal(cObj, metric);
            const py = sy(v);
            parts.push(`<rect x="${{cx + dx - bw/2}}" y="${{py}}" width="${{bw}}" height="${{M.t+ph-py}}" fill="${{fillC}}" rx="3"/>`);
            parts.push(`<text x="${{cx + dx}}" y="${{py-4}}" text-anchor="middle" font-size="10" font-weight="700" fill="${{fillC}}">${{fmt(v,2)}}</text>`);
          }}
        }});
        return;
      }}
      const r1 = dsRecs.find(r => r.track_id === tid && r.variant === "v1");
      const r2 = dsRecs.find(r => r.track_id === tid && r.variant === "v2");
      const r3 = dsRecs.find(r => r.track_id === tid && r.variant === "v3");
      const bars = [[r1, "#94a3b8", -bw - 2, "400"], [r2, "#60a5fa", 0, "600"], [r3, COLORS[tid], bw + 2, "700"]];
      bars.forEach(([rObj, fillC, dx, fw]) => {{
        if (rObj && metricVal(rObj, metric) != null) {{
          const v = metricVal(rObj, metric);
          const py = sy(v);
          parts.push(`<rect x="${{cx + dx - bw/2}}" y="${{py}}" width="${{bw}}" height="${{M.t+ph-py}}" fill="${{fillC}}" rx="3"/>`);
          parts.push(`<text x="${{cx + dx}}" y="${{py-4}}" text-anchor="middle" font-size="9.5" font-weight="${{fw}}" fill="${{fillC === '#94a3b8' ? '#475569' : fillC}}">${{fmt(v,2)}}</text>`);
        }}
      }});
    }});
    svg.innerHTML = parts.join("");
  }}

  function renderTable() {{
    const recs = visibleRecords().slice();
    const dsV1Map = {{}};
    for (const r of DATA.records) {{
      if (r.dataset === state.dataset && r.variant === "v1") dsV1Map[r.track_id] = r;
    }}

    recs.sort((a, b) => {{
      const va = metricVal(a, state.sortCol), vb = metricVal(b, state.sortCol);
      if (va == null && vb == null) return 0;
      if (va == null) return 1;
      if (vb == null) return -1;
      const cmp = (typeof va === "string") ? va.localeCompare(vb) : (va - vb);
      return state.sortAsc ? cmp : -cmp;
    }});

    document.getElementById("row-count-badge").textContent = `${{recs.length}} rows`;
    const tbody = document.querySelector("#score-table tbody");
    tbody.innerHTML = recs.map(r => {{
      let deltaHtml = "";
      if ((r.variant === "v2" || r.variant === "v3") && dsV1Map[r.track_id] && dsV1Map[r.track_id].heldout_w1_sic_A && r.heldout_w1_sic_A != null) {{
        const base = dsV1Map[r.track_id].heldout_w1_sic_A;
        const pct = 100.0 * (r.heldout_w1_sic_A - base) / base;
        const cls = pct <= 0 ? "good" : "bad";
        deltaHtml = ` <span class="badge ${{cls}}">${{pct <= 0 ? "" : "+"}}${{pct.toFixed(0)}}%</span>`;
      }}
      const rowCls = isCons(r) ? "cons-row" : "";
      return `<tr class="${{rowCls}}">
        <td><span class="swatch" style="background:${{COLORS[r.track_id]}}"></span> ${{LABELS[r.track_id]}}</td>
        <td><span class="badge neutral">${{r.variant}}</span></td>
        <td>${{r.is_3d_deprojected ? "3D" : "2D"}}</td>
        <td>${{fmt(r.r0_sic_A, 4)}}</td>
        <td>${{fmt(r.k_sic_eV_A2, 2)}}</td>
        <td>${{fmt(r.k_sic_N_m, 1)}}</td>
        <td>${{fmt(r.de_sic_eV, 2)}}</td>
        <td>${{fmt(r.fmax_sic_nN, 2)}}</td>
        <td>${{fmt(r.buckling_z_A, 3)}}</td>
        <td>${{fmt(r.heldout_w1_sic_A, 4)}}${{deltaHtml}}</td>
        <td>${{fmt(r.heldout_ks_sic, 3)}}</td>
        <td>${{fmt(r.heldout_nll_sic, 3)}}</td>
        <td>${{fmt(r.twin_r0_err_abs, 4)}}</td>
        <td>${{fmt(r.twin_k_rel_err_pct, 1)}}</td>
        <td>${{fmt(r.twin_force_rmse_eV_A, 3)}}</td>
        <td>${{fmt(r.runtime_s, 2)}}</td>
        <td>${{fmt(r.self_time_s, 2)}}</td>
        <td class="note-cell">${{r.note}}</td>
      </tr>`;
    }}).join("");
  }}

  function renderAll() {{
    document.getElementById("header-dataset-tag").textContent =
      "Dataset: " + (state.dataset === "real_stem" ? "Real HAADF-STEM" : "Digital Twin (Blind Truth)");
    renderKPIs();
    renderCurveChart();
    renderParetoChart();
    renderBarChart();
    renderTable();
  }}

  // Wire controls
  document.querySelectorAll("[data-ds]").forEach(b => b.onclick = () => {{
    document.querySelectorAll("[data-ds]").forEach(x => x.classList.remove("active"));
    b.classList.add("active");
    state.dataset = b.dataset.ds;
    renderAll();
  }});
  document.querySelectorAll("[data-var]").forEach(b => b.onclick = () => {{
    document.querySelectorAll("[data-var]").forEach(x => x.classList.remove("active"));
    b.classList.add("active");
    state.variantFilter = b.dataset.var;
    renderAll();
  }});
  document.querySelectorAll("[data-proj]").forEach(b => b.onclick = () => {{
    document.querySelectorAll("[data-proj]").forEach(x => x.classList.remove("active"));
    b.classList.add("active");
    state.projFilter = b.dataset.proj;
    renderAll();
  }});
  document.querySelectorAll("[data-tmode]").forEach(b => b.onclick = () => {{
    document.querySelectorAll("[data-tmode]").forEach(x => x.classList.remove("active"));
    b.classList.add("active");
    state.timingMode = b.dataset.tmode;
    renderKPIs();
    renderParetoChart();
    renderBarChart();
  }});
  document.querySelectorAll("[data-mode]").forEach(b => b.onclick = () => {{
    document.querySelectorAll("[data-mode]").forEach(x => x.classList.remove("active"));
    b.classList.add("active");
    state.curveMode = b.dataset.mode;
    renderCurveChart();
  }});
  document.getElementById("zoom-select").onchange = e => {{ state.zoom = e.target.value; renderCurveChart(); }};
  document.getElementById("px-axis").onchange = e => {{ state.pxAxis = e.target.value; renderParetoChart(); }};
  document.getElementById("py-axis").onchange = e => {{ state.pyAxis = e.target.value; renderParetoChart(); }};
  document.getElementById("bar-metric").onchange = e => {{ state.barMetric = e.target.value; renderBarChart(); }};
  document.querySelectorAll("#score-table th[data-col]").forEach(th => th.onclick = () => {{
    const col = th.dataset.col;
    if (state.sortCol === col) state.sortAsc = !state.sortAsc;
    else {{ state.sortCol = col; state.sortAsc = true; }}
    renderTable();
  }});

  function renderPhase4() {{
    const p4 = DATA.phase4;
    const panel = document.getElementById("phase4-panel");
    if (!p4 || !panel) return;
    panel.style.display = "block";
    const p2 = (p4.pillar2 && p4.pillar2.rows) || [];
    const p3 = (p4.pillar3 && p4.pillar3.rows) || [];
    const ood1 = ((p4.pillar4 && p4.pillar4.ood1_tensile && p4.pillar4.ood1_tensile.summary) || []);
    const ood2 = ((p4.pillar4 && p4.pillar4.ood2_high_temp && p4.pillar4.ood2_high_temp.rows) || []);
    const ood3 = ((p4.pillar4 && p4.pillar4.ood3_defects && p4.pillar4.ood3_defects.rows) || []);
    const ood4 = ((p4.pillar4 && p4.pillar4.ood4_umbrella && p4.pillar4.ood4_umbrella.summary) || []);

    const byM = (arr, m) => arr.find(x => x.model === m) || {{}};
    const models = [...new Set([...p2.map(r=>r.model), ...ood1.map(r=>r.model)])];
    const rowsHtml = models.map(m => {{
      const r2 = byM(p2, m), r3 = byM(p3, m), t1 = byM(ood1, m), t2 = byM(ood2, m), t3 = byM(ood3, m), t4 = byM(ood4, m);
      return `<tr>
        <td style="text-align:left;font-weight:700">${{m}}</td>
        <td>${{fmt(r2.w1_c3_2d_A, 4)}}</td>
        <td>${{fmt(r2.md_ang_c3_med_deg, 1)}}</td>
        <td>${{fmt(r2.md_z_sic3_A, 3)}}</td>
        <td>${{fmt(r3.f_rmse_vs_ea_eV_A, 3)}}</td>
        <td>${{fmt(t1.peak_tensile_force_eV_A, 2)}}</td>
        <td>${{t2.temps_K ? fmt((t2.lindemann_ratio||[])[3], 3) : "—"}}</td>
        <td>${{fmt(t3.sic4_r_A, 3)}} / ${{fmt(t3.sic2_r_A, 3)}}</td>
        <td>${{fmt(t4.barrier_eV, 3)}}</td>
        <td>${{t2.all_intact == null ? "EA Ref" : (t2.all_intact ? "PASS" : "FAIL")}}</td>
      </tr>`;
    }}).join("");

    document.getElementById("phase4-tables").innerHTML = `<table>
      <thead><tr>
        <th style="text-align:left">Candidate Model</th>
        <th>MD Si-C3 W1 (A)</th>
        <th>MD Angle (deg)</th>
        <th>MD z_SiC3 (A)</th>
        <th>EA F-RMSE (eV/A)</th>
        <th>OOD1 Peak F (eV/A)</th>
        <th>OOD2 3500K Lind.</th>
        <th>OOD3 SiC4 / SiC2 (A)</th>
        <th>OOD4 Umb. Barrier (eV)</th>
        <th>3500K Stable?</th>
      </tr></thead><tbody>${{rowsHtml}}</tbody></table>`;
  }}

  buildTrackPills();
  renderAll();
  renderPhase4();
}})();
</script>
</body>
</html>
"""
    output_html.write_text(html, encoding="utf-8")
    return output_html
