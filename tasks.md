# Tasks & Progress Tracker — Graphene Force-Field Discovery (`gffd`)

> **How to resume in a new session:** Read this file, `README.md`, and `git log -n 5 --oneline`. Never modify `project_info/`. Run everything via `uv run ...`.

## Current Status
- **Active Phase:** **Phase 6–7 Implemented (Twin Ablations Complete; Phase 8 Real-STEM & Phase 9 Pending)** *(Phases 0–5 Complete)*
- **Completed Phases:** Phase 0 (Repo bootstrap, `uv` + JAX environment, skills, literature review), Phase 1 (Raw-STEM audit, metric-tensor unwarping, drift registration, motif/trajectory extraction, JAX 3D Digital Twin), Phase 2 (Breadth-first implementation & benchmarking of Tracks A–G), Phase 3 (`v2` & `v3` refinements across all 7 tracks A–G, Twin-calibrated 3D Consensus `v3` with $\pm 1\sigma$ UQ, honest cumulative vs self runtime accounting, interactive dashboard), Phase 4 (4-pillar independent validation + Erhart–Albe 2005 Tersoff + DFT + 4 OOD generalization stress tests + updated HTML dashboard), Phase 5 (`Track D v4` many-body bond-order + `v4_tfree` ablation + real-time streaming HTML/GIF/PNG visualisations, `docs/final_report.md`, executed notebook `notebooks/graphene_force_field_discovery.ipynb`, `36/36` tests passing, committed at `80ab3ab`), Phase 6–7 Twin (`src/gffd/nes_difftre/` `C1`–`C3` + `NES-DiffTRe` & `SimFree-Eq` trainers + `results/phase6_compare/twin_ablations_summary.json`).
- **Next Action:** Run **Phase 8** (`scripts/07_nes_vs_simfree_real_stem.py` on Real HAADF-STEM) and **Phase 9** (comparative figures & interactive dashboard), or use **Track D `v4`** / **`SimFree-Eq`** depending on the target accuracy-vs-compute budget.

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
- [x] Track A (`pmf_deconv.py`): Noise-deconvolved Boltzmann inversion & motif-stratified Morse/Mie/Buckingham fits
- [x] Track B (`ibi_bondorder.py`): Many-body IBI / REM + 3D Tersoff/SW parameter inversion
- [x] Track C (`force_balance.py`): Athermal "Graphene-as-Dynamometer" force balance & YBG inversion (temperature-free)
- [x] Track D (`elastic_dipole.py`): Eshelby / Kanzaki far-field elastic dipole inversion (temperature-free)
- [x] Track E (`score_matching.py`): Noise-aware $E(2)$-invariant Denoising Score Matching neural potential (JAX/Equinox)
- [x] Track F (`langevin_msm.py`): Overdamped Langevin force matching & Markov State Model transition energetics
- [x] Track G (`latent3d_symbolic.py`): Hierarchical latent-$z$ Bayesian 3D-buckling model & symbolic law search
- [x] Populate unified Digital Twin + Real STEM scoreboard below (`scripts/02_phase2_breadth_first.py`, `tests/test_phase2_methods.py`, 4 figures in `results/phase2/figures/`)

### Phase 3 — Deep Dive & Refinement (`v1` -> `v2` -> `v3` & Consensus)
- [x] Refine all 7 tracks (`v2` & `v3`) while keeping `v1` baselines intact (`run_track_{a..g}_v2`, `run_track_{a..g}_v3`)
- [x] Unify held-out 3D→2D radial projection scoring in `score_against_heldout` and record both `self_runtime_s` & cumulative `runtime_s` (fix Consensus pipeline accounting)
- [x] Build Twin-calibrated Joint 3D Consensus `v2` & parameter-weighted `v3` (`src/gffd/methods/consensus.py`) with $\pm 1\sigma$ envelopes + explicit 2D vs 3D separation
- [x] Build 100% self-contained, zero-CDN interactive HTML dashboard (`src/gffd/dashboard.py` -> `results/phase3/dashboard.html`, supporting `v1/v2/v3`, Consensus, and Cumulative vs Self timing mode) & 3 Phase 3 summary PNGs (`src/gffd/plotting_phase3.py`)
- [x] Add Phase 3 `v2` & `v3` unit/physics tests (`tests/test_phase3_refinements.py`, `tests/test_phase3_v3.py`) and pass `uv run ruff check` + `uv run pytest -v` (`28/28` passed)

### Phase 4 — 4-Pillar Independent Validation & OOD Generalization
- [x] **Analytical Tersoff Benchmark (`src/gffd/tersoff_ea.py`):** Implement Erhart–Albe (2005) *PRB* 71, 035211 (`SiC-II`) bond-order potential in JAX `x64` (`r0_sic3 = 1.750 Å`, `z = 0.522 Å`, `k_eff = 22.55 eV/Å²`, `De = 3.81 eV`) with autograd verification
- [x] **Pillar 1 (Digital Twin Sub-Motif & Projection Ablation):** Quantify 2D projection bias vs true 3D force RMSE across `v1..v3` & `Consensus` (`consensus_v3` `0.726 eV/Å`, `track_D_v3` `0.727 eV/Å` vs `track_A_v3` `1.490 eV/Å`)
- [x] **Pillar 2 (Forward JAX Langevin MD vs Held-Out STEM `35..49`):** Validate 3D forward MD (`consensus_v3`, `consensus_v2`, `track_B_v2`, `track_D_v3`, `track_G_v3`, `track_A_v3_2d`) on projected `Si-C3`/`Si-C4` bond & `C–Si–C` angle distributions
- [x] **Pillar 3 (Tersoff & Quantum DFT Brackets + Track F MSM):** Verify `consensus_v3`, `track_D_v3`, and `track_B_v2` satisfy all 3 DFT brackets (`r0 in [1.72, 1.80] Å`, `k in [10, 22] eV/Å²`, `De in [3.0, 4.2] eV`) + Track F `v3` bootstrapped MSM motif free energies
- [x] **Pillar 4 (4 Out-of-Domain Generalization Stress Tests):** Evaluate OOD 1 (Uniaxial Tensile `0–24%`), OOD 2 (Thermal Shock `300–3500 K` Lindemann), OOD 3 (Unseen Defects `Si-C4 / Si-C2 / Si-Si`), and OOD 4 (`Si-C3` Pyramidal Umbrella Inversion Double-Well along `z_rel`)
- [x] Generate Phase 4 figures (`results/phase4/figures/01..04*.png`), integrated HTML dashboard (`results/phase4/dashboard.html`), and unit/physics tests (`tests/test_phase4_validation.py`)

### Phase 5 — Final Report, Publication Figures, Track D v4 Many-Body Extension & Executed Notebook
- [x] Write journal-style final report (`docs/final_report.md`) with Mermaid architecture/physics diagrams, embedded Phase 1/3/4 figures, complete mechanistic + Pareto + OOD synthesis, and verified references
- [x] Implement **Track D `v4`** many-body bond-order + fitted 3-body angular + exact 3D force projection engine (`src/gffd/methods/eshelby_bondorder.py`, extended `DigitalTwinParams`), **strictly zero-$k_B T$ ablation (`track_D_v4_tfree`)**, and **real-time streaming visualisations** (`src/gffd/viz_track_d_v4.py`, `scripts/05_track_d_v4_and_viz.py`, `results/phase4/track_d_v4_learning_viz.html`, storyboard PNG & animated GIF) + tests (`tests/test_track_d_v4.py`)
- [x] Create & execute accompanying walkthrough Jupyter notebook (`notebooks/graphene_force_field_discovery.ipynb`) end-to-end via `nbconvert --execute`
- [x] Update `README.md` and `tasks.md` with Track D `v4` & Phase 4–5 results and **Lessons Learned & Future Work** roadmap
- [x] Pass full `uv run ruff check src tests scripts` and `uv run pytest -v` (`36/36` tests) before committing

---

### Phase 6 — `NES-DiffTRe` Foundation: Residual Many-Body Potential (`C1`), Prior Replay (`C2`) & 3D-Lifted Subvolumes (`C3`)
- [ ] **`src/gffd/nes_difftre/residual_potential.py` (`C1` Residual $\Delta$-Learning):**
  - Define `ErhartAlbeResidualParams` + `compute_ea_residual_energy(_nbr)` as $U_{\boldsymbol{\theta}}(\mathbf{R}, \mathbf{s}) = U_{\text{base}}^{\text{EA}}(\mathbf{R}, \mathbf{s}) + \Delta U_{\boldsymbol{\theta}}(\mathbf{R}, \mathbf{s})$, keeping the analytical Erhart–Albe (2005) `SiC-II` Tersoff base (`src/gffd/tersoff_ea.py`) frozen.
  - Parameterize a compact (`18–36` parameters), $E(3)$-invariant, $C^1$-smooth many-body residual $\Delta U_{\boldsymbol{\theta}}$ initialized strictly to zero ($\Delta U_{\mathbf{0}} \equiv 0$, $\mathbf{F}_{\mathbf{0}} \equiv \mathbf{F}_{\text{EA}}$) acting on **both** `Si–C` pairs AND **defect-adjacent `C–C` bonds** (`Z_eff`-modulated radial splines/exponentials + coordination-screened `C–Si–C` / `Si–C–C` angular basis + `Si–Si` core). Crucially, allow local `C–C` ring softening near `Si-C4` divacancies so rigid pristine C–C springs no longer hold `Si-C4` near `1.805 Å`.
- [ ] **`src/gffd/nes_difftre/prior_replay.py` (`C2` Self-Distilled Prior Replay & Property Retention):**
  - Cache $\mathcal{D}_{\text{prior}}$ (`~150–250` structures: pristine graphene supercells, biaxial/uniaxial strain sweeps `0–20%`, monovacancy/divacancy defects, and thermal snapshots at `300–1500 K`) evaluated once under frozen $U_{\text{base}}^{\text{EA}}$ (plus pristine graphene DFT elastic targets: $a_{\text{CC}} = 1.420\,\text{\AA}$, $E_{2\text{D}} \approx 340\,\text{N/m}$, $\nu \approx 0.165$).
  - Build automated `compute_property_retention_report(params)` checking drift in $a_0$, $k_{\text{CC}}$, $E_{2\text{D}}$, vacancy formation energy, and `OOD 1` peak tensile force ($\le 5\%$ drift gate).
- [ ] **`src/gffd/nes_difftre/subvolumes.py` (`C3` Spatial Correlation Spheres, Intra-Well Filter & Latent-3D Lifting):**
  - Extract fixed-shape `48–64`-atom correlation spheres $\Omega_a$ ($R_{\text{corr}} \approx 6.0\,\text{\AA}$, padded cleanly for `jax.vmap`) centered on `Si-C3`, `Si-C4`, `Si-C2`, and representative `C_bulk` neighborhoods, preserving exact outer-ring boundary tethers so local relaxations mirror embedding in the full sheet.
  - **100 kV Beam Regime Filter:** Separate intra-well vibrational steps (`disp < 0.60 Å`, `43.1%` of Si steps + all stable motif windows) from rare knock-on hops (`>= 0.60 Å`, `56.9%`) so trajectory/stationarity weighting acts strictly on vibrational/intra-basin frames.
  - **Latent-3D Lifting & `C3` Pre-Sanitization:** Lift 2D STEM `(x, y)` subvolumes to 3D by initializing `z_Si` from `Track D v4` (`~0.60 Å` on `Si-C3`, `0.00 Å` on `Si-C4`) followed by gentle 1–2 ps constrained NVT / damped minimization under $U_{\text{base}}^{\text{EA}}$ tethered to observed `(x, y)` coordinates within `~0.5 * sigma_loc` (`0.02–0.04 Å`), logging `r_min`, `F_max`, virial $P$, and verifying **0.0% motif identity change**.
- [ ] **Hidden-Truth Many-Body Digital Twin (`generate_manybody_twin_dataset`):**
  - Build an independent synthetic benchmark driven by **Erhart–Albe `SiC-II` Tersoff + calibrated `Si-C4` / defect-ring coupling + `Si-C3` buckling + `0.035 Å` CRLB noise + 5% halo dropout**, so Phases 7 can benchmark `NES-DiffTRe` against known true multi-body forces and true relaxed `Si-C4` + `Si-C3` distributions without circularity.
- [ ] **Gate 6 (`tests/test_nes_difftre_core.py`):** Verify zero-init `U_theta == U_EA` to `1e-12`, dense == neighbor energy/grad to `1e-10`, `jax.grad` == finite differences to `1e-5`, `+z == -z` umbrella symmetry to `1e-10`, zero `NaN` forces across all sanitized STEM subvolumes, and `0.0%` motif ID drift.

### Phase 7 — Dual-Track Training Engines: `NES-DiffTRe` (In-Loop Sim) vs. `SimFree-Eq` (Zero In-Loop Sim)
*(Crucial fair-comparison design: both engines optimize the **exact same `C1` residual potential parameterization** over frozen Erhart–Albe `SiC-II`, initialized identically at $\Delta U_{\mathbf{0}} = 0$, on the **exact same `C3`-sanitized 3D-lifted subvolumes** and **`C2` Prior Replay dataset**, logging uniform per-step training history traces!)*

- [ ] **`src/gffd/nes_difftre/trainer_nes.py` (Method A — `NES-DiffTRe` In-Loop Simulation Engine):**
  - Modular component flags (`use_c2_prior`, `horizon_K`, `estimator_mode` = `"bptt_1step"` | `"bptt_kstep"` | `"girsanov_kstep"`, `use_c6_energy_drift`, `use_c8_virial_tconf`, `use_c9_sink_defense`; omitting `C7` per PhD Study 1B).
  - Run batched vmapped $K$-step trajectories over local subvolumes `(M, N_sub, 3)` minimizing observable stationarity drift ($g_{2\text{D}}^{\text{Si-C3}}$, $g_{2\text{D}}^{\text{Si-C4}}$, $g_{2\text{D}}^{\text{C-C,near-Si}}$, `C–Si–C` angles), `C6` zero-energy-drift, `C8` virial/`T_conf` anchors, and `C9` Tier-1 adversarial prototypes via the 2-stage curriculum (`Stage A: 1-step -> Stage B: K-step`).
  - Record full per-step training telemetry (`step`, `wall_time_s`, `sim_steps_cum`, `total_loss`, component losses, `grad_snr`, `ess_over_m`, `c2_elastic_drift_pct`, all residual parameter traces).
- [ ] **`src/gffd/nes_difftre/trainer_simfree.py` (Method B — `SimFree-Eq` Zero In-Loop Simulation Engine):**
  - **Zero MD/MC rollouts during optimization.** Combine all simulation-free physics supervision identified from `Track D v4` + PhD `C2/C8/C9`:
    1. **Static Force-Balance & YBG / Virial Residual (`C8` static):** Enforce zero mean force $\langle \mathbf{F}_{\boldsymbol{\theta}} \rangle \approx 0$ on `C3`-sanitized 3D-lifted `Si-C3`/`Si-C4`/`C_near_Si` atoms, local virial equilibrium $\langle P_{\text{virial}} \rangle = 0$, and **Yvon–Born–Green (YBG)** pair-force consistency directly from static subvolumes.
    2. **Multi-Motif Eshelby & Patch Dynamometer Balance (`Track D v4` generalized to `C–C` rings):** Match far-field `Si-C3` / `Si-C4` Eshelby Kanzaki dipole forces and local defect-ring force slopes temperature-free, simultaneously allowing defect-adjacent `C–C` bonds to soften/relax.
    3. **Compact Static Contrastive Defect Ranking Bank (`C9` static):** Pre-generate a deterministic, physics-grounded structural ranking bank (`Si-C3` buckled $z \in [0.45, 0.70]\,\text{\AA}$ vs flat $z=0$ saddle vs over-buckled $z > 0.90\,\text{\AA}$, `Si-C4` contracted vs unrelaxed cavity, `Si-C2` edges, `Si–Si` dimers, and high-$T$ / segregated negative prototypes) supervising relative energy margins cleanly without running dynamics.
    4. **`C2` Self-Distilled Prior Replay:** Anchor pristine graphene `C–C` forces/stresses/vacancies identically to Method A.
  - Record identical per-step training telemetry (`step`, `wall_time_s`, `sim_steps_cum = 0`, `total_loss`, component losses, `grad_norm`, `c2_elastic_drift_pct`, all parameter traces).
- [ ] **`scripts/06_nes_vs_simfree_twin_ablations.py` (Controlled Ablations & Head-to-Head on Hidden-Truth Many-Body Twin):**
  - **Study 7A (Method A vs Method B Blind Twin Showdown):** Measure 3D force/energy RMSE, recovered `Si-C3`, `Si-C4`, and defect-ring `C–C` parameters, `C2` prior retention (`< 5%` drift), and **wall-clock compute time** (total time, time-to-threshold accuracy, simulator steps = `K*M*T` vs `0`).
  - **Study 7B (`NES-DiffTRe` Internal Ablations):** Sweep `horizon_K in {1, 3, 5, 10}`, compare `BPTT` vs `Girsanov` (`ESS/M`, gradient SNR), and toggle off `C2`, `C3`, `C6`, `C8`, `C9` cleanly.
  - **Study 7C (`SimFree-Eq` Internal Ablations):** Toggle off `YBG/virial`, `Eshelby dipole`, `Contrastive defect bank`, and `C2 Prior Replay` to isolate which static terms are essential vs redundant.
- [ ] **Gate 7 (`tests/test_nes_vs_simfree.py`):** Both trainers converge deterministically (`jax.value_and_grad` verified, finite loss history), Hidden-Truth Twin 3D Force RMSE `< 0.25 eV/Å`, `C2` elastic retention drift `< 5%`, and `SimFree-Eq` performs **strictly 0 MD/MC rollout steps** during training.

### Phase 8 — Real HAADF-STEM Benchmark: Accuracy, OOD Transferability & Compute Cost Showdown
- [ ] **`scripts/07_nes_vs_simfree_real_stem.py` (Real STEM `0..34` Train, `35..49` Held-Out):**
  - Train both **`NES-DiffTRe`** and **`SimFree-Eq`** (plus a strictly temperature-free `SimFree-Eq` check, zero $k_B T_{\text{eff}}$) on `3DStack13-1` frames `0..34`.
  - **Benchmark Dimension 1 — Held-Out Real STEM Accuracy (`35..49`):** Forward 3D Langevin MD predictions comparing `W1_c3` (`Si-C3`), **`W1_c4` (`Si-C4` C–C ring co-adaptation bottleneck)**, `C–C_near_Si` bond strain (`1.458 Å`), `C–Si–C` angles, and `Track D v4` / `Consensus v3` / `Erhart–Albe` baselines.
  - **Benchmark Dimension 2 — Comprehensive Out-of-Domain (OOD) Generalization Suite:**
    1. *Unseen Bond Types & Defect Topologies:* `Si-C4` planar divacancy, `Si-C2` edges, `Si-Si` dimers, `C–C` vacancy edges, and bulk pristine graphene (`a0`, $E_{2\text{D}}$, $C_{11}, C_{12}$).
    2. *Extreme Temperature Sweep (`300 K -> 4000 K` + Thermal Expansion):* Lindemann bond stability + out-of-plane thermal rippling & phase integrity far above training `T_eff`.
    3. *Extreme Mechanical Loading (`0% -> 28%` Biaxial & Uniaxial Strain-to-Fracture):* Stress-strain curves and fracture onset vs `Erhart–Albe` reference.
    4. *Conformational & Kinetic Barriers:* Symmetric `Si-C3` umbrella inversion double-well $E(z_{\text{rel}})$ (symmetry `< 1e-6 eV`, testing if angular softening brings barrier toward EA `0.62 eV`) + **100 kV Athermal Beam-Impulse MD** ($T_{\max}^{\text{C}} \approx 19.9\,\text{eV}$, $T_{\max}^{\text{Si}} \approx 8.5\,\text{eV}$) + **$T_{\text{eff}}$ sweep (`600–1600 K`)** + raw HAADF `halo-C` sensitivity audit.
  - **Benchmark Dimension 3 — Compute Cost & Scaling (`N = 48 -> 1,700` atoms):** Wall-clock training time, ms/step, simulation evaluations (`#E/F evals`), peak memory, and speed-vs-accuracy Pareto efficiency (`Track D v4` `0.6 s` vs `SimFree-Eq` vs `NES-DiffTRe` vs `Consensus v3` `38.6 s`).
  - *(Optional external anchor if environment permits: cross-check STEM defect cutouts with a universal DFT MLIP such as `MACE-MP-0` / `GPAW` / `xTB` or sibling `VAE-tutorials` stack.)*

### Phase 9 — Comparative Report, Publication Figures & Dedicated Training-History Interactive Dashboard
- [ ] **Publication Figures (`src/gffd/plotting_nes_vs_simfree.py` -> `results/phase6_compare/figures/`):**
  - Fig 1: **Optimization Dynamics & Compute Efficiency** — Loss, parameter convergence (`r0`, `k`, `gamma_bo`, `C–C` ring softening), prior retention drift, and accuracy vs wall-clock runtime (`s`) / `# force evals` for `NES-DiffTRe` vs `SimFree-Eq`.
  - Fig 2: **Real STEM & Blind Twin Accuracy** — Forward 3D MD `Si-C3`, `Si-C4` (highlighting C–C co-adaptation), and near-Si `C–C` distributions vs held-out STEM `35..49` + ablation bar charts (`Study 7B & 7C`).
  - Fig 3: **OOD Transferability Stress Tests** — Unseen bond types (`Si-C4 / Si-C2 / Si-Si / C-C`), high-`T` `300–4000 K` Lindemann curves, `0–28%` tensile fracture, `C2` elastic/phonon retention, and symmetric umbrella double-well $E(z_{\text{rel}})$.
- [ ] **Separate Dedicated Interactive HTML Dashboard (`src/gffd/dashboard_nes_vs_simfree.py` -> `results/phase6_compare/dashboard.html`):**
  - 100% self-contained, zero-CDN interactive web app specifically for inspecting **`NES-DiffTRe` vs `SimFree-Eq`** side by side, featuring:
    1. **Interactive Training History Explorer:** Play/scrub optimizer steps (`0..T`) or wall-clock time (`s`), inspecting per-component loss curves (`stationarity / YBG`, `C2 prior`, `C6/C8/C9`), parameter trajectories, `C2` elastic retention drift, and `ESS/M` / gradient SNR diagnostics.
    2. **Ablation & Hyperparameter Toggle Explorer:** Filter across Twin/Real STEM runs and ablation toggles (`K`-horizon, BPTT vs Girsanov, with/without contrastive bank, prior replay $\lambda$).
    3. **Interactive Potential & OOD Performance Comparator:** Live $U(r; Z)$ / $F(r; Z)$ curves (`Si-C3`, `Si-C4`, `C-C_near_Si`), held-out `35..49` MD residuals, OOD stress plots (`300–4000 K`, strain-to-fracture, umbrella double-well), and Compute-vs-Accuracy Pareto scatter.
- [ ] **Concise Comparative Report (`docs/nes_vs_simfree_report.md`):**
  - Crisp, objective synthesis answering directly: *Does in-loop trajectory simulation (`NES-DiffTRe`) earn its extra compute over an in-loop simulation-free physics/contrastive solver (`SimFree-Eq`) for 2D STEM potential discovery—and where does each method win or fail across accuracy, OOD generalization, and runtime?*
- [ ] **Final Documentation & Verification:** Update [`README.md`](README.md) & `tasks.md` with benchmark metrics and honest conclusions (including negative findings), pass `uv run ruff check src tests scripts` and full `uv run pytest -v`, verify `project_info/` is strictly untouched, and commit cleanly.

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

### Phase 2 — Breadth-First Tracks A–G Findings (`results/phase2/scoreboard.json`)
- **Cross-Paradigm Triangulation (Top Performers):**
  - **Track B (`3D Forward-Projection + IBI`):** Best Digital Twin force RMSE (`1.193 eV/Å`, $k$ rel. err `15.0%`, $D_e = 3.169\,\text{eV}$ vs `3.20 eV` truth). On Real STEM: **$r_0^{\text{3D}} = 1.8027\,\text{Å}$, $k = 14.04\,\text{eV/Å}^2$, $D_e = 3.278\,\text{eV}$, $F_{\max} = 2.398\,\text{eV/Å}$, $\text{Si-C}_3$ buckling $z = 0.785\,\text{Å}$**.
  - **Track D (`Eshelby Elastic Dipole`, temperature-free):** Best Digital Twin stiffness recovery (**`5.5%` rel. error**: `14.53` vs `15.38 eV/Å²`). On Real STEM (`150` isolated $\text{Si-C}_3$ sites): $C = 0.132\,\text{Å}^2$, isotropic dipole **$P = 7.56 \pm 1.42\,\text{eV}$**, Kanzaki outward force **$F = 3.29\,\text{eV/Å}$ (`5.27 nN`)**, **$r_0 = 1.7447 \pm 0.039\,\text{Å}$, $k = 15.61\,\text{eV/Å}^2$** — zero temperature assumptions!
  - **Track A (`Deconvolved PMF`):** Best held-out $W_1$ on Digital Twin (`0.0299 Å`, 2D $r_0 = 1.6080\,\text{Å}$). On Real STEM: calibrated $k_B T_{\text{eff}} = 0.1052\,\text{eV}$ ($\approx 1,221\,\text{K}$ effective beam temperature using exact Hessian $c_{\text{net}} = 1.372$), 2D $r_0 = 1.5813 \pm 0.012\,\text{Å}$, held-out $W_1 = 0.0383\,\text{Å}$; motif-stratified `Si_C3_interior` $k_{\text{local}} = 8.90\,\text{eV/Å}^2$ vs `Si_C4_interior` $r_0 = 1.6787\,\text{Å}$.
- **Instructive Failure Modes & Phase 3 Targets:**
  - **Track C (`Dynamometer`):** Unmodeled 3-body `C–C–Si` angular forces ($\pm 2.2\,\text{eV/Å}$ in $D_{2h}$ $\text{Si-C}_4$ unit test) + noisy `C–C` bond scatter skew 2D fits toward parameter bounds (`1.950 Å` Twin, `1.357 Å` STEM).
  - **Track E (`E(2) DSM`):** Best Real STEM held-out $W_1$ (`0.0243 Å`, $r_0 = 1.6019\,\text{Å}$), but $\sigma \in \{0.04, 0.08, 0.12\}\,\text{Å}$ smoothing flattened $\tilde{k}_{\text{CC}}$, inflating $k_B T_{\text{eff}} = 2.79\,\text{eV}$ and $D_e = 12.0\,\text{eV}$ (Phase 3: anchor scale directly & regularize tail).
  - **Track F (`Langevin + MSM`):** `heldout_drift_r2 = -0.14` confirms $\Delta t = 33.5\,\text{s}$ lies in the discrete jump regime rather than continuous drift; reversible **MSM** cleanly recovers $\text{Si-C}_3$ ground state ($\pi = 33.3\%$, $\Delta F = 0$) vs `Si_dimer` ($+0.015\,\text{eV}$), `Si_C2_edge` ($+0.047\,\text{eV}$), `Si_C4` ($+0.110\,\text{eV}$), `Si_C1_edge` ($+0.207\,\text{eV}$).
  - **Track G (`Latent-3D + Symbolic`):** Recovers $z = 0.579\,\text{Å}$ on Twin (`W1 = 0.0404 Å` Twin, `0.0288 Å` STEM); on Real STEM hits lower bounds (`r0 = 1.55 Å, De = 1.50 eV, z = 0.398 Å`) due to wide $\text{Si-C}_3$ tails at $k_B T_{\text{eff}} = 0.105\,\text{eV}$ (Phase 3: joint $T_{\text{eff}}$ / $D_e$ calibration); symbolic BIC strongly rejects LJ(12,6) and Buckingham in favor of SINDy/Mie/Morse.

---

## Track A–G Breadth-First Scoreboard

### Real STEM Dataset (`frames 0..34` train, `35..49` held-out)

| Track | Method | 3D / T-Free | $r_0^{\text{Si-C}}$ (Å) | $k_{\text{Si-C}}$ (eV/Å²) | $D_e^{\text{Si-C}}$ (eV) | $F_{\max}$ (eV/Å) | $z_{\text{Si}}$ (Å) | Held-Out $W_1$ (Å) | Key Diagnostic |
|---|---|---|---|---|---|---|---|---|---|
| A | Deconvolved PMF | 2D / $T_{\text{eff}}$ | `1.5813` | `2.12` | `0.346` | `0.303` | — | `0.0383` | $k_B T_{\text{eff}} = 0.1052\,\text{eV}$ |
| B | 3D Forward-Proj + IBI | **3D** / $T_{\text{eff}}$ | **`1.8027`** | **`14.04`** | **`3.278`** | **`2.398`** | **`0.785`** | `0.1855` | Matches DFT 3D & $k$ |
| C | Force Balance / YBG | 2D / **T-free** | `1.3568` | `11.89` | `1.748` | `1.612` | — | `0.2453` | 3-body C–C–Si bias |
| D | Elastic Dipole (Kanzaki) | 2D / **T-free** | **`1.7447`** | **`15.61`** | `3.200` | **`2.499`** | `0.863` | `0.1442` | $P = 7.56 \pm 1.42\,\text{eV}$ |
| E | Equivariant DSM (JAX) | 2D / $T_{\text{eff}}$ | `1.6019` | `42.26` | `12.000` | `7.962` | — | **`0.0243`** | $k_B T_{\text{eff}}$ inflated (`2.79 eV`) |
| F | Langevin + MSM | 2D / Kinetic | `1.3500` | `0.98` | `1.000` | `0.350` | — | `0.0759` | Drift $R^2 = -0.14$; MSM valid |
| G | Latent-3D + Symbolic | **3D** / $T_{\text{eff}}$ | `1.5500` | `2.43` | `1.500` | `0.675` | `0.398` | `0.0288` | Bound-hit; Phase 3 target |

### Digital Twin Blind Recovery (`r0_3D = 1.760 Å`, `r0_2D = 1.596 Å`, `k = 15.38 eV/Å²`, `De = 3.20 eV`)

| Track | $r_0^{\text{Si-C}}$ (Å) | $k_{\text{Si-C}}$ (eV/Å²) | $D_e$ (eV) | $|\Delta r_0|$ (Å) | $|\Delta k|/k$ | Force RMSE (eV/Å) | Held-Out $W_1$ (Å) |
|---|---|---|---|---|---|---|---|
| A | `1.6080` | `6.76` | `0.826` | **`0.0119`** *(vs 2D)* | `56.0%` | `1.363` | **`0.0299`** |
| B | **`1.8395`** | **`13.07`** | **`3.169`** | `0.0795` *(vs 3D)* | `15.0%` | **`1.193`** | `0.1686` |
| C | `1.9500` | `4.04` | `4.121` | `0.3539` *(vs 2D)* | `73.7%` | `2.140` | `0.2104` |
| D | **`1.7941`** | **`14.53`** | `3.200` | `0.1980` *(vs 2D)* | **`5.5%`** | `4.951` | `0.1296` |
| E | `1.5235` | `32.14` | `4.384` | `0.0726` *(vs 2D)* | `109.0%` | `1.936` | `0.0659` |
| F | `1.4965` | `5.90` | `2.998` | `0.0996` *(vs 2D)* | `61.6%` | `1.946` | `0.1418` |
| G | `1.6919` | `6.15` | `3.797` | `0.0681` *(vs 3D)* | `60.0%` | `2.550` | `0.0404` |

### Phase 3 — `v1` vs `v2` vs `v3` Refinements & Joint 3D Consensus (`results/phase3/comparison_v1_v2_v3.csv`)

- **Consensus `v3` (`digital_twin`):** **`r0_3D = 1.8143 ± 0.0224 Å`**, **`k_3D = 13.18 ± 5.48 eV/Å²`** (`211.1 ± 87.8 N/m`, `14.3%` err), **`De_3D = 3.50 ± 0.53 eV`**, **`z = 0.791 Å`**, **Force RMSE = `0.726 eV/Å`** (best overall!), cumulative runtime **`16.91 s`** (`agg = 0.011 s`, vs `46.96 s` for `v2` consensus).
- **Consensus `v3` (`real_stem`):** **`r0_3D = 1.7235 ± 0.0484 Å`**, **`k_3D = 21.66 ± 6.04 eV/Å²`** (`347.0 ± 96.8 N/m`), **`De_3D = 3.635 ± 0.43 eV`**, **`F_max = 3.035 eV/Å`** (`4.86 nN`), **`z = 0.677 Å`**, **`W1 = 0.1068 Å`**, cumulative runtime **`38.62 s`** (`agg = 0.012 s`, vs `48.53 s` for `v2` consensus).

| Dataset | Track | Variant | 3D? | $r_0^{\text{Si-C}}$ (Å) | $k$ (eV/Å²) | $D_e$ (eV) | $z_{\text{Si}}$ (Å) | Held-Out $W_1$ (Å) | $\|\Delta r_0\|$ Twin | $\|\Delta k\|/k$ Twin | Force RMSE | Pipeline (s) | Self (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `digital_twin` | A | v3 | 2D | `1.6008` | `6.58` | `3.200` | — | `0.0540` | `0.0047` | `57.2%` | `1.490` | `0.26` | `0.26` |
| `digital_twin` | B | v3 | **3D** | `1.8157` | `20.28` | `3.653` | `0.768` | `0.0724` | `0.0557` | `31.9%` | `3.068` | `13.77` | `13.51` |
| `digital_twin` | C | v3 | **3D** | `1.8800` | `3.87` | `1.600` | `0.780` | `0.0547` | `0.1200` | `74.8%` | `2.260` | `1.20` | `1.20` |
| `digital_twin` | D | v3 | **3D** | `1.8201` | `10.65` | `3.200` | `0.824` | `0.0528` | `0.0601` | `30.7%` | **`0.727`** | `0.63` | `0.63` |
| `digital_twin` | E | v3 | 2D | `1.5459` | `11.80` | `5.500` | — | `0.1212` | `0.0502` | `23.3%` | `1.634` | `2.43` | `2.18` |
| `digital_twin` | F | v3 | 2D | `1.6589` | **`14.80`** | `3.200` | — | `0.0640` | `0.0628` | **`3.7%`** | `1.160` | `2.63` | `2.37` |
| `digital_twin` | G | v3 | **3D** | `1.8007` | `10.04` | `3.590` | `0.838` | `0.0695` | `0.0407` | `34.7%` | `1.026` | `2.19` | `1.31` |
| `digital_twin` | **Cons-3D** | `consensus` (v2) | **3D** | `1.7688` | `11.09` | `3.155` | `0.674` | `0.0507` | `0.0088` | `27.9%` | `0.944` | `46.96` | `0.01` |
| `digital_twin` | **Cons-3D** | `consensus_v3` | **3D** | `1.8143` | `13.18` | `3.497` | `0.791` | `0.0498` | `0.0543` | `14.3%` | **`0.726`** | **`16.91`** | `0.01` |
| `real_stem` | A | v3 | 2D | `1.5888` | `5.60` | `3.200` | — | `0.0657` | — | — | — | `1.31` | `1.31` |
| `real_stem` | B | v3 | **3D** | `1.7340` | `28.93` | `3.804` | `0.680` | `0.1185` | — | — | — | `16.96` | `15.65` |
| `real_stem` | C | v3 | **3D** | `1.5800` | `9.02` | `2.314` | `0.600` | `0.1466` | — | — | — | `20.53` | `20.53` |
| `real_stem` | D | v3 | **3D** | **`1.7667`** | **`19.47`** | `3.200` | `0.756` | `0.1067` | — | — | — | `0.40` | `0.40` |
| `real_stem` | E | v3 | 2D | `1.5891` | `11.30` | `5.500` | — | `0.0647` | — | — | — | `2.39` | `1.07` |
| `real_stem` | F | v3 | 2D | `1.5970` | `11.91` | `3.200` | — | `0.0969` | — | — | — | `1.47` | `0.16` |
| `real_stem` | G | v3 | **3D** | **`1.7145`** | **`18.63`** | `3.681` | `0.747` | `0.1230` | — | — | — | `2.43` | `0.72` |
| `real_stem` | **Cons-3D** | `consensus` (v2) | **3D** | `1.6996` | `15.34` | `3.116` | `0.682` | `0.1031` | — | — | — | `48.53` | `0.01` |
| `real_stem` | **Cons-3D** | `consensus_v3` | **3D** | **`1.7235`** | `21.66` | `3.635` | `0.677` | `0.1068` | — | — | — | **`38.62`** | `0.01` |

*(Full 46-row `v1` + `v2` + `v3` + Consensus comparison lives in [`results/phase3/comparison_v1_v2_v3.csv`](results/phase3/comparison_v1_v2_v3.csv) and [`results/phase3/dashboard.html`](results/phase3/dashboard.html).)*

### Phase 4 & 5 — 4-Pillar Validation, OOD Stress Tests & Lessons Learned (`results/phase4/`)
- **Pillar 2 Forward 3D MD vs Held-Out STEM (`35..49`, `Si-C3 med = 1.598 Å`):** `track_D_v3` (`1.514 Å`, `W1 = 0.0914 Å`), `track_B_v2` (`1.514 Å`, `W1 = 0.0919 Å`), and `consensus_v3` (`1.507 Å`, `z = 0.715 Å`, `W1 = 0.1058 Å`) cleanly outperform 2D `track_A_v3_2d` (`1.466 Å`, `z = 0.454 Å`, `W1 = 0.1411 Å`).
- **Pillar 3 Analytical Erhart–Albe (`SiC-II` `Z=3`: `r0 = 1.750 Å, z = 0.522 Å, k_eff = 22.55 eV/Å², De = 3.81 eV`) & DFT Brackets:** `consensus_v3` (`F_RMSE = 4.694 eV/Å`), `track_D_v3` (`4.136 eV/Å`), and `track_B_v2` (`4.908 eV/Å`) pass all three DFT windows (`r0 / k / De`), whereas `track_A_v3_2d` fails `r0` (`1.589 Å`) and `k` (`5.60 eV/Å²`, `F_RMSE = 7.579 eV/Å`).
- **Pillar 4 OOD Generalization Suite (`results/phase4/ood_generalization.csv`):**
  - *OOD 1 Tensile (`0–24%`):* `erhart_albe = 6.88 eV/Å`, `consensus_v3 = 6.08 eV/Å`, `track_B_v2 = 6.14 eV/Å`, `track_D_v3 = 6.03 eV/Å`.
  - *OOD 2 Thermal Shock (`300–3500 K`):* All 6 remain intact (`< 0.15`); `consensus_v3` shows tightest bond cohesion (`Lindemann = 0.018 -> 0.062`) vs `track_A_v3_2d` (`0.030 -> 0.095`).
  - *OOD 3 Unseen Defects:* `Si-C4` relaxes planar (`z = 0.000 Å`, `1.81–1.84 Å`); under-coordinated `Si-C2` collapses to `1.523 Å` under `track_A_v3_2d` while `track_D_v3` (`1.740 Å`) & `consensus_v3` (`1.698 Å`) remain physical.
  - *OOD 4 Umbrella Inversion (`z_rel` symmetric to `0.00e+00 eV`):* `erhart_albe = 0.619 eV @ 0.573 Å`, `consensus_v2 = 0.949 eV @ 0.668 Å`, `consensus_v3 = 1.325 eV @ 0.764 Å`, vs `track_A_v3_2d = 0.047 eV @ 0.286 Å` (barrierless collapse).
- **Track D `v4` Many-Body Bond-Order & Strictly Temp-Free Ablation (`results/phase4/track_d_v4_summary.json`):**
  - *Digital Twin:* **`track_D_v4`** (`0.26–0.42 s`, `r0 = 1.747 Å`, `k = 17.25 eV/Å²` [`12.2%` err], **`tw_F_RMSE = 0.257 eV/Å`**) & **`track_D_v4_tfree`** (`0.49–0.56 s`, `r0 = 1.750 Å`, `k = 17.52`, **`tw_F_RMSE = 0.341 eV/Å`**) cut Force RMSE nearly **3×** vs `v3` (`0.727 eV/Å`) & `consensus_v3` (`0.726 eV/Å`).
  - *Real STEM & Validation:* `v4` (`0.59–0.79 s`, `r0 = 1.766 Å`, `k = 12.88 eV/Å²`, `De = 3.545 eV`, `z = 0.602 Å`, `gamma_bo = -0.092 -> r0_SiC4 = 1.698 Å`) & `v4_tfree` (`0.64–0.71 s`, `r0 = 1.771 Å`, `k = 12.99`, `De = 3.569`, `z = 0.607 Å`) satisfy all DFT windows, achieve best Pillar 2 forward-MD (`W1 = 0.0820 / 0.0795 Å`), halve OOD 4 umbrella overshoot (`1.819 -> 1.100 eV`), and stream at **`~38 ms/frame`** across Frames `1..35`.

---

## Future Work & Lessons Learned
1. **Defect-Ring Host C–C Bond-Order Relaxation (`Si-C4` Divacancy Transferability):** Although `Track D v4` discovers `r0(Z=4) = 1.698 Å` (`gamma_bo = -0.092`), fixed pristine `C–C` ring springs in `DigitalTwinParams` pull the 4 divacancy C neighbors outward toward `~1.805 Å` vs STEM `1.646 Å`. Jointly calibrating local defect-ring `C–C` softening alongside `Si–C` bond order is the clearest remaining physical upgrade.
2. **Planarity-Screened Angular Penalties (`OOD 4`):** Fitting global $(\lambda_{\text{Si}}, \cos\theta_0)$ cut the umbrella barrier from `1.82 -> 1.10 eV`; screening $\lambda_{\text{Si}}$ as $Z$/planarity changes (like Tersoff $b_{ijk}$) will bring the barrier cleanly down toward Erhart–Albe (`0.62 eV`).
3. **Beam-Induced Impulsive Excitation vs Thermal $T_\text{eff}$:** Replacing uniform thermal Langevin thermostats in `Track B` / forward MD with Poisson-timed knock-on impulse kicks (parameterized by $T_{\max}^{\text{C}} \approx 19.9\,\text{eV}$, $T_{\max}^{\text{Si}} \approx 8.5\,\text{eV}$ at `100 kV`) will better match heavy-tail STEM excursions.
4. **3D Tilt / EELS & GPU Hardware Support:** Sparse two-angle STEM tilt / core-loss EELS $sp^2/sp^3$ constraints will directly pin `De` vs `z_Si`, and installing CUDA-enabled `jaxlib` (`uv sync --extra dev --extra cuda` with active NVIDIA driver) will unlock `RTX 4070m` speedups on larger supercells and equivariant ACE/MLIP models.

---

## `NES-DiffTRe` vs. In-Loop Simulation-Free Engine: Knowledge Handoff (Phases 6–9 Context)

*(Self-contained engineering & physics reference distilled from `~/PhD Project` so a fresh session can execute Phases 6–9 directly without re-reading external PhD files.)*

### 1. Core Design Trade-Off Under Investigation
1. **Why Standard DiffTRe Struggles Here:** Standard Boltzmann DiffTRe (Thaler & Zavadlav 2021) regenerates equilibrated MD/MC trajectories from scratch (`Track B` analog: `16–41 s`) and suffers exponential ESS collapse as $\operatorname{Var}(\Delta U) \propto N_{\text{atoms}}$ (`PhD Study 1F`: `0.830 -> 0.059` from $N=64 \to 4{,}096$). Offline MBAR replay buffers (`01_mbar_trajectory_buffer.md`) still fail in high-dimensional HEA chemical space when $U_{\text{base}}$ lacks support in the true basin, and naive Denoising Score Matching (`Track E`) fails on 2D projection foreshortening, $T_{\text{eff}}$ inflation, and discrete swaps.
2. **Method A (`NES-DiffTRe` — In-Loop Short-Horizon Stationarity):** Uses **Spatial Subvolumes** ($\Omega_a$, `48–64` atoms, $\mathcal{O}(1)$ ESS) initialized from `C3`-sanitized 3D-lifted STEM frames, testing $K$-step (`K = 5–15`) dynamical stationarity ($\Delta \mathbf{O} = 0$, `C6` zero-energy-drift, `C8` virial/`T_conf`, `C9` prototypes, `C2` prior replay).
3. **Method B (`SimFree-Eq` — Zero In-Loop Simulation Engine):** Tests the hypothesis that in 2D graphene (where species don't swap rapidly every frame and the C honeycomb provides an intrinsic dynamometer), **static equilibrium physics (`Track D` Eshelby dipole + static force-balance + `C8` YBG/virial zero-stress on `C3`-sanitized 3D-lifted patches) + a compact static Contrastive Defect Ranking Bank + `C2` prior replay** can match or outperform `NES-DiffTRe` across accuracy and OOD transferability at a fraction of the compute cost (`0` inner-loop MD/MC rollouts).
4. **Control for Fair Attribution:** Both methods share the **exact same** `C1` residual potential (`U_EA + DeltaU` covering `Si-C` and defect-adjacent `C-C`), `C2` prior dataset, `C3` sanitized 3D subvolumes, validation suite, and uniform per-step telemetry logger (`results/phase6_compare/`).

### 2. Core Components & Empirical Lessons Carried Over from PhD Ablations
- **`C1` Residual $\Delta$-Learning ($U_{\boldsymbol{\theta}} = U_{\text{EA}} + \Delta U_{\boldsymbol{\theta}}$):** Start from our verified analytical Erhart–Albe `SiC-II` base (`src/gffd/tersoff_ea.py`), initialized identically to zero ($\Delta U_{\mathbf{0}} = 0$). Keeping $\Delta U_{\boldsymbol{\theta}}$ low-dimensional (`18–36` radial/coordination/angular basis weights) prevents overfitting on only `227` $\text{Si-C}_3$ and `79` $\text{Si-C}_4$ observations. Crucially, unlike `Track D v4`, include **defect-adjacent `C–C` bonds** in $\Delta U_{\boldsymbol{\theta}}$ so divacancy ring relaxation can reconcile `Si-C4` (`MD 1.805 Å` vs STEM `1.646 Å`).
- **`C2` Self-Distilled Prior Replay (KEEP — Essential):** Without prior anchoring, noisy/incomplete snapshots distort unconstrained directions. In PhD Study 1E, adding $\mathcal{L}_{\text{prior}} = \mathbb{E}_{\mathcal{D}_{\text{prior}}}[\|\mathbf{F}_{\boldsymbol{\theta}}-\mathbf{F}_{\text{base}}\|^2 + \gamma_s \|\boldsymbol{\sigma}_{\boldsymbol{\theta}}-\boldsymbol{\sigma}_{\text{base}}\|^2]$ on pristine/bulk states cut parameter error under RMC artifacts by **`60%`** (`0.695 -> 0.279`). Here, $\mathcal{D}_{\text{prior}}$ anchors pristine graphene `C–C` bond length (`1.420 Å`), 2D stiffness (`340 N/m`), vacancy energy, and high-strain tensile behavior (`OOD 1`).
- **`C3` Pre-Sanitization (KEEP + 3D Extension):** Raw STEM positions carry $\sigma_{\text{CRLB}} \approx 0.038\,\text{\AA}$ localization noise, which injects huge artificial repulsive forces (`F ~ 1.5–4 eV/Å`) and broadens $g(r)$ peaks. Gentle position-tethered pre-sanitization under $U_{\text{base}}^{\text{EA}}$ removes high-frequency overlap spikes while locking 2D topological motifs identically (`0.0%` change).
- **`C4/C5` Short-Horizon Trajectory Stationarity + `C8` Mechanical/Virial/YBG Anchors (KEEP — Essential):** In PhD Study 1C, `Boltzmann_MD` mispredicted spring stiffness by **`80.0%`** and `1Step_BPTT_Only` by **`54.0%`** (`115.5` vs `75.0`), whereas adding **`C8` ($\langle P_{\text{virial}}\rangle = 0$ + $T_{\text{conf}} = T_\ell$)** dropped stiffness error to **`5.0%`** (`78.7` vs `75.0`). Here, `C8` pairs virial zero-stress on the graphene sheet + $T_{\text{conf}}$ + `Track D v4` temperature-free Eshelby radial balance so bond stiffness $k$ stays calibrated even when $T_{\text{eff}}$ is uncertain.
- **`C6` Zero-Energy-Drift Anchor vs `C7` Log-Mobility Hinge (KEEP `C6`, SKIP `C7`):** PhD Study 1B's $2\times 2$ factorial proved **`C6` alone (`(E[DeltaU])^2`)** prevents over-stiffening ($c > 1$) and soft-trap collapse ($c < 1$) across all regimes (`frozen` err `0.087`), whereas **`C7` systematically hurt recovery (`0.087 -> 0.654`)** and is irrelevant without discrete Kawasaki swaps. **Do not include `C7`.**
- **2-Stage Optimization Curriculum:** PhD Risk Matrix highlights loss competition between `C2`, `C5`, and `C8`; solve via **Stage A** (`1-step BPTT + C2 + C8` fast scale alignment) followed by **Stage B** ($K$-step trajectory stationarity + `C6 + C9`).

### 3. Critical Differences & Skeptical Guardrails Specific to Graphene STEM
1. **Must Lift 2D STEM $\to$ 3D Before Computing Short-Horizon Drift:** Unlike 3D alloy RMC supercells, raw STEM only provides `(x, y)`. Initializing 3D MD at `z = 0` for buckled `Si-C3` creates giant unphysical vertical forces in step 1 (`z` popping out of plane). Always seed latent `z_Si` (`~0.60 Å` from `Track D v4`) before `K`-step stationarity checks.
2. **Athermal `100 kV` Beam Physics Breaks Naive Equilibrium Reweighting:** Under 100 kV irradiation ($T_{\max}^{\text{C}} \approx 19.9\,\text{eV}$, $T_{\max}^{\text{Si}} \approx 8.5\,\text{eV}$), `56.9%` of frame-to-frame Si steps are rare knock-on hops (`>= 0.6 Å`), NOT canonical thermal fluctuations. Strictly filter `NES-DiffTRe` subvolumes to **intra-well vibrational frames** (`disp < 0.60 Å` and stable motif ID), leaving inter-motif transitions to kinetic/MSM checks (`Track F`) or explicit impulsive kick simulations in Phase 8.
3. **No Direct Force/Energy Labels in Held-Out STEM (`35..49`):** Never overclaim "true experimental force accuracy" from 2D positions alone. Judge SOTA progress jointly across: (i) Blind Hidden-Truth Many-Body Digital Twin force RMSE + MD `W1`, (ii) Held-Out STEM `35..49` 3D MD `W1_c3` **and** `W1_c4` (solving the `1.805 vs 1.646 Å` bottleneck!), (iii) `C2` pristine graphene retention (`< 5%` drift), (iv) Analytical Erhart–Albe + DFT brackets (`r0, k, De, z, OOD 4` barrier), and (v) Independent sensitivity sweeps ($T_{\text{eff}}$, `v4_tfree`/mechanical-only ablation, and raw-image halo audit).
