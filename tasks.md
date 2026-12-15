# Tasks & Progress Tracker — Graphene Force-Field Discovery (`gffd`)

> **How to resume in a new session:** Read this file, `README.md`, and `git log -n 5 --oneline`. Never modify `project_info/`. Run everything via `uv run ...`.

## Current Status
- **Active Phase:** Phase 4 — 4-Pillar Independent Validation & Forward Simulation
- **Completed Phases:** Phase 0 (Repo bootstrap, `uv` + JAX environment, skills, literature review), Phase 1 (Raw-STEM audit, metric-tensor unwarping, drift registration, motif/trajectory extraction, JAX 3D Digital Twin), Phase 2 (Breadth-first implementation & benchmarking of Tracks A–G), Phase 3 (`v2` refinements across all 7 tracks A–G, Twin-calibrated 3D Consensus force field with $\pm 1\sigma$ UQ, self-contained interactive HTML dashboard)
- **Next Action:** Run Phase 4's 4-pillar independent validation (`scripts/04_phase4_validation.py`): forward Langevin MD rollouts on the discovered `Consensus 3D` and top `v2` potentials vs held-out STEM frames (`35..49`), Erhart–Albe (2005) SiC/graphene Tersoff & ASE/MLIP/DFT literature cluster relaxation checks (Explicit 3D vs 2D foreshortening audit + OU/MSM barrier checks), and Pareto calibration; then summarize into Phase 5 (`docs/final_report.md`, presentation notebook, and updated interactive HTML dashboard).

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

### Phase 3 — Deep Dive & Refinement of Top + Left-Field Approaches (`v1` vs `v2` & Consensus)
- [x] Refine all 7 tracks (`v2`) while keeping `v1` baselines intact (`run_track_{a..g}_v2`)
- [x] Unify held-out 3D→2D radial projection scoring in `score_against_heldout` and add wall-clock `runtime_s` instrumentation
- [x] Build Twin-calibrated Joint 3D Consensus (`src/gffd/methods/consensus.py`) with 16th–84th percentile ($\pm 1\sigma$) envelopes + explicit 2D vs 3D separation
- [x] Build 100% self-contained, zero-CDN interactive HTML dashboard (`src/gffd/dashboard.py` -> `results/phase3/dashboard.html`) & 3 Phase 3 summary PNGs (`src/gffd/plotting_phase3.py`)
- [x] Add Phase 3 unit/physics tests (`tests/test_phase3_refinements.py`) and pass `uv run ruff check` + `uv run pytest -v` (`24/24` passed)

### Phase 4 — 4-Pillar Independent Validation & Forward Simulation *(Updated with Phase 1–3 Learnings)*
- [ ] **Pillar 1 (Digital Twin Stress & Ablation):** Evaluate `Consensus 3D` and top `v2` potentials across held-out `Si-C3` vs `Si-C4` sub-motifs, localization-noise sensitivity, and 3D-to-2D radial projection accuracy
- [ ] **Pillar 2 (Forward JAX Langevin MD on Held-Out `35..49`):** Initialize JAX 3D MD simulations (`gffd/digital_twin.py` engine) from held-out STEM topology using `Consensus 3D` & `Track B v2` potentials; compare predicted 2D projected $g_{\text{Si-C}}(r)$, $g_{\text{C-C}}(r)$, $\text{C–Si–C}$ bond-angle distributions, and $\text{Si-C}_3$ buckling $z$ against frames `35..49` (leveraging Phase 1–3 finding that 3D→2D $z$-projection is essential to avoid artificial `0.12–0.18 Å` radial shift)
- [ ] **Pillar 3 (Analytical / Quantum & Empirical Benchmarks):** Relax $\text{Si-C}_3$ and $\text{Si-C}_4$ graphene supercells in ASE using Erhart–Albe (2005) SiC Tersoff + published DFT references (`r0_3D = 1.72–1.80 Å`, `z = 0.50–0.65 Å`) and verify Track F `v2` bootstrapped MSM Kramers barriers against DFT migration/coordination barriers (plus local MLIP/xTB cross-check if available)
- [ ] **Pillar 4 (Cross-Paradigm Triangulation Audit):** Quantify agreement between temperature-free mechanical tracks (`C_v2`, `D_v2`) and thermal/ML tracks (`B_v2`, `G_v2`, `A_v2`, `E_v2`, `F_v2`) and generate Pareto frontier & residual diagnostics

### Phase 5 — Final Report, Publication Figures, Updated Dashboard & Solution Notebook *(Updated)*
- [ ] Write `docs/final_report.md` and update `README.md` with final validated parameters (units in Å, eV, eV/Å, nN, eV/Å², N/m; explicit 2D vs 3D reporting)
- [ ] Integrate Phase 4 forward-MD & DFT/Tersoff benchmark overlays into the interactive HTML dashboard (`results/phase3/dashboard.html` -> `results/final/dashboard.html`)
- [ ] Create clean, self-contained walkthrough notebook in `notebooks/`
- [ ] Pass full `uv run ruff check` and `uv run pytest -v` and commit final release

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

### Phase 3 — `v1` vs `v2` Refinements & Joint 3D Consensus (`results/phase3/comparison_v1_v2.csv`)

- **Real STEM 3D Consensus (`B+C+D+G`, Twin-calibrated weights `0.266 / 0.103 / 0.372 / 0.259`):**
  - **$r_0^{\text{3D}} = 1.6996 \pm 0.0741\,\text{Å}$**, **$k^{\text{3D}} = 15.34 \pm 7.41\,\text{eV/Å}^2$ (`245.7 ± 118.7 N/m`)**, **$D_e^{\text{3D}} = 3.116 \pm 0.510\,\text{eV}$**, **$F_{\max} = 1.978 \pm 0.463\,\text{eV/Å}$ (`3.17 ± 0.74 nN`)**, **$z_{\text{Si-C3}} = 0.682 \pm 0.078\,\text{Å}$**
  - Explicit 2D-projected (`v2` Tracks A, E, F) summary: **$r_0^{\text{2D}} = 1.5813 \pm 0.0113\,\text{Å}$**, **$k^{\text{2D}} = 3.85 \pm 1.61\,\text{eV/Å}^2$**
- **Digital Twin 3D Consensus:** **$r_0^{\text{3D}} = 1.7688 \pm 0.0820\,\text{Å}$** (`|Δr0| = 0.0088 Å` vs `1.760 Å` truth), **$k^{\text{3D}} = 11.09 \pm 3.74\,\text{eV/Å}^2$**, **$D_e^{\text{3D}} = 3.155 \pm 0.619\,\text{eV}$** (vs `3.20 eV`), **Twin Force RMSE = `0.944 eV/Å`** (best overall!).

| Dataset | Track | Variant | 3D? | $r_0^{\text{Si-C}}$ (Å) | $k$ (eV/Å²) | $D_e$ (eV) | $z_{\text{Si}}$ (Å) | Held-Out $W_1$ (Å) | KS | $\|\Delta r_0\|$ Twin | $\|\Delta k\|/k$ Twin | Force RMSE | Time (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `digital_twin` | A | v1 -> v2 | 2D | `1.608 -> 1.591` | `6.76 -> 6.97` | `0.83 -> 0.60` | — | `0.0299 -> 0.0303` | `0.087 -> 0.098` | `0.012 -> 0.005` | `56.0% -> 54.7%` | `1.36 -> 1.41` | `7.51 -> 3.85` |
| `digital_twin` | B | v1 -> v2 | **3D** | `1.840 -> 1.852` | `13.07 -> 14.08` | `3.17 -> 3.38` | `0.81 -> 0.86` | `0.0526 -> 0.0580` | `0.115 -> 0.150` | `0.080 -> 0.092` | `15.0% -> 8.4%` | `1.19 -> 1.79` | `14.52 -> 35.90` |
| `digital_twin` | C | v1 -> v2 | **3D** | `1.950 -> 1.920` | `4.04 -> 2.99` | `4.12 -> 1.85` | `— -> 0.86` | `0.2104 -> 0.0494` | `0.515 -> 0.134` | `0.354 -> 0.160` | `73.7% -> 80.5%` | `2.14 -> 2.51` | `1.35 -> 1.16` |
| `digital_twin` | D | v1 -> v2 | **3D** | `1.794 -> 1.697` | `14.53 -> 12.98` | `3.20 -> 3.20` | `0.75 -> 0.49` | `0.1296 -> 0.0660` | `0.377 -> 0.191` | `0.198 -> 0.063` | `5.5% -> 15.6%` | `4.95 -> 1.55` | `0.40 -> 3.72` |
| `digital_twin` | E | v1 -> v2 | 2D | `1.524 -> 1.459` | `32.14 -> 16.28` | `4.38 -> 2.53` | — | `0.0659 -> 0.2365` | `0.164 -> 0.502` | `0.073 -> 0.138` | `109.0% -> 5.9%` | `1.94 -> 2.26` | `4.02 -> 3.00` |
| `digital_twin` | F | v1 -> v2 | 2D | `1.497 -> 1.659` | `5.90 -> 3.11` | `3.00 -> 3.20` | — | `0.1418 -> 0.0113` | `0.353 -> 0.046` | `0.100 -> 0.063` | `61.6% -> 79.8%` | `1.95 -> 2.01` | `0.11 -> 0.14` |
| `digital_twin` | G | v1 -> v2 | **3D** | `1.692 -> 1.727` | `6.15 -> 8.55` | `3.80 -> 3.44` | `0.58 -> 0.67` | `0.0605 -> 0.0673` | `0.174 -> 0.198` | `0.068 -> 0.033` | `60.0% -> 44.4%` | `2.55 -> 1.96` | `0.83 -> 1.77` |
| `digital_twin` | **Cons-3D** | `consensus` | **3D** | **`1.7688`** | **`11.09`** | **`3.155`** | **`0.674`** | `0.0507` | `0.1292` | **`0.0088`** | `27.9%` | **`0.944`** | `0.01` |
| `real_stem` | A | v1 -> v2 | 2D | `1.581 -> 1.576` | `2.12 -> 2.93` | `0.35 -> 0.60` | — | `0.0383 -> 0.0277` | `0.075 -> 0.079` | — | — | — | `1.99 -> 2.19` |
| `real_stem` | B | v1 -> v2 | **3D** | `1.803 -> 1.780` | `14.04 -> 14.79` | `3.28 -> 3.43` | `0.79 -> 0.78` | `0.0935 -> 0.0975` | `0.200 -> 0.209` | — | — | — | `12.13 -> 38.88` |
| `real_stem` | C | v1 -> v2 | **3D** | `1.357 -> 1.524` | `11.89 -> 9.11` | `1.75 -> 2.17` | `— -> 0.78` | `0.2453 -> 0.2699` | `0.571 -> 0.572` | — | — | — | `6.19 -> 6.26` |
| `real_stem` | D | v1 -> v2 | **3D** | `1.745 -> 1.713` | `15.61 -> 23.74` | `3.20 -> 3.20` | `0.86 -> 0.62` | `0.1442 -> 0.1136` | `0.401 -> 0.252` | — | — | — | `0.51 -> 0.58` |
| `real_stem` | E | v1 -> v2 | 2D | `1.602 -> 1.571` | `42.26 -> 6.11` | `12.0 -> 1.14` | — | `0.0243 -> 0.0331` | `0.073 -> 0.092` | — | — | — | `2.03 -> 2.36` |
| `real_stem` | F | v1 -> v2 | 2D | `1.350 -> 1.597` | `0.98 -> 2.50` | `1.00 -> 3.20` | — | `0.0759 -> 0.0245` | `0.178 -> 0.057` | — | — | — | `0.26 -> 0.25` |
| `real_stem` | G | v1 -> v2 | **3D** | `1.550 -> 1.668` | `2.43 -> 6.34` | `1.50 -> 3.17` | `0.40 -> 0.63` | `0.0575 -> 0.0798` | `0.135 -> 0.185` | — | — | — | `1.16 -> 1.27` |
| `real_stem` | **Cons-3D** | `consensus` | **3D** | **`1.6996`** | **`15.34`** | **`3.116`** | **`0.682`** | `0.1031` | `0.2322` | — | — | — | `0.02` |
