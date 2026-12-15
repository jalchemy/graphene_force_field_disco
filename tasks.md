# Tasks & Progress Tracker — Graphene Force-Field Discovery (`gffd`)

> **How to resume in a new session:** Read this file, `README.md`, and `git log -n 5 --oneline`. Never modify `project_info/`. Run everything via `uv run ...`.

## Current Status
- **Active Phase:** Phase 3 — Deep Dive & Refinement of Top + Left-Field Approaches
- **Completed Phases:** Phase 0 (Repo bootstrap, `uv` + JAX environment, skills, literature review), Phase 1 (Raw-STEM audit, metric-tensor unwarping, drift registration, motif/trajectory extraction, JAX 3D Digital Twin), Phase 2 (Breadth-first implementation & benchmarking of Tracks A–G on Digital Twin & Real STEM)
- **Next Action:** Refine top performers (**Track B** 3D forward-projection, **Track D** Eshelby elastic dipole, **Track A/G** joint latent-3D Bayesian model, and **Track E** DSM with fixed $k_B T_{\text{eff}}$ anchoring + asymptotic tail constraint) in Phase 3, then run Phase 4's 4-pillar independent validation (including local ASE/MLIP/Erhart–Albe Tersoff benchmarks and forward MD).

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
