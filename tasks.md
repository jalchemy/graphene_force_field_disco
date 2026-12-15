# Tasks & Progress Tracker — Graphene Force-Field Discovery (`gffd`)

> **How to resume in a new session:** Read this file, `README.md`, and `git log -n 5 --oneline`. Never modify `project_info/`. Run everything via `uv run ...`.

## Current Status
- **Active Phase:** Phase 1 — High-Precision Data Audit, Raw-STEM Refinement, Motif/Trajectory Extraction & JAX Digital Twin
- **Completed Phases:** Phase 0 (Repo bootstrap, `uv` + JAX environment, `AGENTS.md` + workspace skills, literature verification, `README.md`, `tasks.md`)
- **Next Action:** Implement `src/gffd/compute.py`, `src/gffd/io.py`, `src/gffd/preprocessing.py`, `src/gffd/motifs.py`, `src/gffd/trajectories.py`, `src/gffd/digital_twin.py`, run `scripts/01_phase1_audit_and_refine.py`, inspect figures, and pass `uv run pytest -v`.

---

## Phase Checklist

### Phase 0 — Repository Bootstrap, JAX Environment, Skills & Literature
- [x] Initialize git repo & `.gitignore` (leaving `project_info/` read-only)
- [x] Configure `pyproject.toml` & `uv` environment (`jax`, `optax`, `equinox`, `scipy`, `ase`, `networkx`, `pytest`, `ruff`, optional `cuda` extra for RTX 4070m)
- [x] Author `AGENTS.md` and workspace skills (`.agents/skills/stem-force-field/`, `.agents/skills/jax-atomistic-compute/`)
- [x] Verify primary papers via `literature-search-arxiv` & `literature-search-openalex` and write `docs/literature_review.md`
- [x] Author `README.md` & `tasks.md` and commit Phase 0

### Phase 1 — Data Audit, Raw-STEM Refinement, Motifs, Trajectories & Digital Twin
- [ ] `src/gffd/compute.py` & `src/gffd/io.py` (JAX x64 + GPU/CPU fallback, data loaders)
- [ ] `src/gffd/preprocessing.py` (FFT drift registration, 2D Gaussian sub-pixel refinement, HAADF $Z$-contrast audit, masked-C halo check, affine scan unwarping, $\sigma_{\text{loc}}$ estimation)
- [ ] `src/gffd/motifs.py` (bonding graph, `Si-C3`/`Si-C4`/`Si-C2`/ring classification, 2D area-normalized RDFs, train `0..34` vs held-out `35..49` split)
- [ ] `src/gffd/trajectories.py` (drift-registered Hungarian Si tracking, MSD, jitter vs jump regime test, motif transition matrix)
- [ ] `src/gffd/digital_twin.py` (JAX 3D Morse+SW potential with `Si-C3` buckling, Langevin MD via `jax.lax.scan`, 3D→2D STEM forward observation model)
- [ ] `scripts/01_phase1_audit_and_refine.py` + 5 diagnostic figures in `results/phase1/figures/`
- [ ] `tests/` unit & physics-conservation tests (`uv run pytest -v` passing 100%)
- [ ] Log Phase 1 empirical metrics below and commit Phase 1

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
*Phase 1 quantitative metrics will be recorded here upon completion of `scripts/01_phase1_audit_and_refine.py`.*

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
