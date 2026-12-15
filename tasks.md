# Tasks & Progress Tracker — Graphene Force-Field Discovery (`gffd`)

> **How to resume in a new session:** Read this file, `README.md`, and `git log -n 5 --oneline`. Never modify `project_info/`. Run everything via `uv run ...`.

## Current Status
- **Active Phase:** Phase 2 — Breadth-First Prototyping of All 7 Discovery Tracks (Tracks A–G)
- **Completed Phases:** Phase 0 (Repo bootstrap, `uv` + JAX environment, `AGENTS.md` + workspace skills, literature verification, `README.md`, `tasks.md`), Phase 1 (Raw-STEM audit, metric-tensor unwarping, drift registration, motif/trajectory extraction, JAX 3D Digital Twin)
- **Next Action:** Implement and benchmark Tracks A–G (`src/gffd/methods/*.py`) on both the Phase 1 Digital Twin (`results/phase1/digital_twin_benchmark.npz`) and the unwarped/refined real STEM dataset (`results/phase1/refined_dataset.npz`, train frames `0..34`, held-out `35..49`), populating the Track A–G scoreboard below.

---

## Phase Checklist

### Phase 0 — Repository Bootstrap, JAX Environment, Skills & Literature
- [x] Initialize git repo & `.gitignore` (leaving `project_info/` read-only)
- [x] Configure `pyproject.toml` & `uv` environment (`jax`, `optax`, `equinox`, `scipy`, `ase`, `networkx`, `pytest`, `ruff`, optional `cuda` extra for RTX 4070m)
- [x] Author `AGENTS.md` and workspace skills (`.agents/skills/stem-force-field/`, `.agents/skills/jax-atomistic-compute/`)
- [x] Verify primary papers via `literature-search-arxiv` & `literature-search-openalex` and write `docs/literature_review.md`
- [x] Author `README.md` & `tasks.md` and commit Phase 0

### Phase 1 — Data Audit, Raw-STEM Refinement, Motifs, Trajectories & Digital Twin
- [x] `src/gffd/compute.py` & `src/gffd/io.py` (JAX x64 + GPU/CPU fallback, data loaders)
- [x] `src/gffd/preprocessing.py` (FFT drift registration, 2D Gaussian sub-pixel refinement audit, 100%-coverage HAADF $Z$-contrast audit, masked-C halo check, metric-tensor affine scan unwarping, $\sigma_{\text{loc}}$ estimation)
- [x] `src/gffd/motifs.py` (bonding graph, `Si-C3`/`Si-C4`/`Si-C2`/ring classification, hole-corrected 2D partial RDFs, train `0..34` vs held-out `35..49` split)
- [x] `src/gffd/trajectories.py` (drift-registered Hungarian Si tracking, MSD, jitter vs jump regime test, motif transition matrix)
- [x] `src/gffd/digital_twin.py` (JAX 3D Morse+SW potential with `Si-C3` buckling, $O(N K^2)$ Langevin MD via `jax.lax.scan`, 3D→2D STEM forward observation model)
- [x] `scripts/01_phase1_audit_and_refine.py` + 5 diagnostic figures in `results/phase1/figures/`
- [x] `tests/` unit & physics-conservation tests (`uv run pytest -v` passing 100%, 11/11)
- [x] Log Phase 1 empirical metrics below and commit Phase 1

### Phase 2 — Breadth-First Prototyping of All 7 Discovery Tracks
- [ ] Track A (`pmf_deconv.py`): Noise-deconvolved Boltzmann inversion & motif-stratified Morse/Mie/Buckingham fits
- [ ] Track B (`ibi_bondorder.py`): Many-body IBI / REM + 3D Tersoff/SW parameter inversion
- [ ] Track C (`force_balance.py`): Athermal "Graphene-as-Dynamometer" force balance & YBG inversion (temperature-free)
- [ ] Track D (`elastic_dipole.py`): Eshelby / Kanzaki far-field elastic dipole inversion (temperature-free)
- [ ] Track E (`score_matching.py`): Noise-aware $E(2)$-invariant Denoising Score Matching neural potential (JAX/Equinox)
- [ ] Track F (`langevin_msm.py`): Overdamped Langevin force matching & Markov State Model transition energetics
- [ ] Track G (`latent3d_symbolic.py`): Hierarchical latent-$z$ Bayesian 3D-buckling model & symbolic law search
- [ ] Populate unified Digital Twin + Real STEM scoreboard below

### Phase 3 — Deep Dive & Refinement of Top + Left-Field Approaches
- [ ] Refine top-performing statistical/ML + temperature-free mechanical tracks
- [ ] Joint 3D-2D calibration and full bootstrap + systematic uncertainty intervals

### Phase 4 — 4-Pillar Independent Validation & Forward Simulation
- [ ] Pillar 1: Blind Digital Twin recovery error analysis
- [ ] Pillar 2: Held-out (`35..49`) forward MD/MC structural & dynamical predictions
- [ ] Pillar 3: Quantitative comparison against DFT literature, Erhart–Albe 2005 Tersoff, and local MLIP/xTB clusters
- [ ] Pillar 4: Cross-paradigm triangulation report

### Phase 5 — Final Report, Publication Figures & Clean Solution Notebook
- [ ] `docs/final_report.md` & updated `README.md`
- [ ] Clean narrative Jupyter notebook in `notebooks/`
- [ ] Full `uv run pytest` pass and final commit

---

## Empirical Audit Log (Updated Each Phase)

### Phase 1 — STEM Calibration, Refinement, Motifs, Dynamics & Digital Twin (`results/phase1/audit_summary.json`)
- **Compute:** `JAX v0.12.1`, `x64=True`, `backend=cpu` (RTX 4070m CUDA fallback active because host NVIDIA driver was unreachable / CPU `jaxlib` installed).
- **Scale & FOV:** Calibrated scale **`0.15695 Å/px`** (**`8.036 nm`** FOV, vs nominal `16.0 nm` / `0.3125 Å/px` trap).
- **Metric-Tensor Unwarping:** Scan anisotropy across the 3 hexagonal bond axes reduced from **`1.905%`** → **`0.0369%`** (all axes centered at `1.420 Å`).
- **Sub-Pixel Localization Audit:** Contextual DCNN coordinates (`C–C` 1st-NN $\sigma = 0.1000\,\text{Å}$) outperform single-patch 2D Gaussian fitting ($\sigma = 0.1101\,\text{Å}$, low single-pixel C SNR) and are retained as primary `pos_A`; CRLB medians `0.0368 Å` (C), `0.0405 Å` (Si); temporal jitter upper bound `0.1467 Å`.
- **HAADF $Z$-Contrast & Halos:** 100%-coverage smoothed HAADF intensity ratio `Si / C = 2.71×` (`99.4%` high-$Z$ Si purity); `351 / 406` undercoordinated Si sites show residual halo-masked C candidate peaks in `7–13.5 px` rings.
- **Motif Counts (50 frames):** `C_bulk_sp2: 48,597`, `C_near_Si: 2,150`, `C_defect_ring: 18,528`, `C_edge_or_other: 15,758`; `Si_C3_interior: 227` (`681` bonds, **median `1.5970 Å`**, mean `1.5901 Å`, median C–Si–C `116.1°`), `Si_C4_interior: 79` (`316` bonds, **median `1.6767 Å`**, mean `1.6364 Å`), `Si_C2_edge: 229` (`491` bonds, median `1.7036 Å`), `Si_C1_edge: 74` (median `1.7024 Å`), `Si_dimer_cluster: 291`, `Si_isolated_or_noisy: 70`.
- **Bulk vs. Near-Si C–C Bonds:** Bulk `median = 1.4298 Å` ($\sigma = 0.1051\,\text{Å}$); C–C adjacent to Si `median = 1.4584 Å` ($\sigma = 0.1701\,\text{Å}$, strained!).
- **Si Trajectories:** `283` tracks, `687` matched steps, median step `0.672 Å`, **`43.1%`** intra-well jitter (`< 0.6 Å`) vs **`56.9%`** discrete hops/reconfigurations (`>= 0.6 Å`).
- **JAX 3D Digital Twin Benchmark:** `109` atoms (`103 C, 6 Si`), `Si-C3` 3D buckling `<|z|> = 0.662 Å`, 3D bond `1.733 Å` (ground truth `r0 = 1.760 Å`, `De = 3.20 eV`, `k = 15.38 eV/Å²`), 2D projected bond **`1.596 Å`** (matching STEM `1.597 Å`).

---

## Track A–G Breadth-First Scoreboard (To Be Populated in Phase 2)

| Track | Method | $r_0^{\text{Si-C}}$ (Å) | $k_{\text{Si-C}}$ (eV/Å²) | $D_e^{\text{Si-C}}$ (eV) | $r_0^{\text{C-C}}$ (Å) | Twin Recovery Error | Held-Out $g(r)$ Error | Notes |
|---|---|---|---|---|---|---|---|---|
| A | Deconvolved PMF | — | — | — | — | — | — | — |
| B | IBI / 3D Bond-Order | — | — | — | — | — | — | — |
| C | Force Balance / YBG | — | — | — | — | — | — | — |
| D | Elastic Dipole (Kanzaki) | — | — | — | — | — | — | — |
| E | Equivariant DSM (JAX) | — | — | — | — | — | — | — |
| F | Langevin + MSM | — | — | — | — | — | — | — |
| G | Latent-3D + Symbolic | — | — | — | — | — | — | — |
