# Graphene Force-Field Discovery (`gffd`)

**Uncovering quantitative interatomic interaction laws $U(r)$ and $F(r) = -dU/dr$ for $\text{Si–C}$, $\text{C–C}$, and $\text{Si–Si}$ directly from 50-frame atomic-resolution HAADF-STEM video of Si-doped graphene.**

> **Final Deliverables:**
> - **2-Page Final Report (Chosen `EBD` / `EBD-TFree` Solution):** [`docs/final_report.md`](docs/final_report.md) & [`docs/final_report.pdf`](docs/final_report.pdf)
> - **Full Pareto & Multi-Track Benchmark Report:** [`docs/pareto_report.md`](docs/pareto_report.md)
> - **2-Minute Presentation Slides:** [`docs/presentation_slides.html`](docs/presentation_slides.html) & [`docs/presentation_slides.pdf`](docs/presentation_slides.pdf)
> - **Executable Walkthrough Notebook:** [`notebooks/graphene_force_field_discovery.ipynb`](notebooks/graphene_force_field_discovery.ipynb)
> - **Interactive Phase 4+3 HTML Dashboard:** [`results/phase4/dashboard.html`](results/phase4/dashboard.html) (and Phase 3 archive [`results/phase3/dashboard.html`](results/phase3/dashboard.html))
> - **EBD (`Track D v4`) Real-Time STEM Learning Player:** [`results/phase4/track_d_v4_learning_viz.html`](results/phase4/track_d_v4_learning_viz.html) (plus animated [`GIF`](results/phase4/figures/05_track_d_v4_realtime_learning.gif) and [`storyboard PNG`](results/phase4/figures/05_track_d_v4_realtime_learning.png))
> - **Session Resume / Status:** Check [`tasks.md`](tasks.md) for complete phase history, empirical logs, and future-work roadmap.

---

## 1. Challenge & Key Physical Findings

From [`project_info/`](project_info/README.md), we are given:
- `3DStack13-1-exp.npy`: `(50, 512, 512, 1)` `float32` HAADF-STEM movie (Nion UltraSTEM 200 @ 100 kV, ~33.5 s/frame)
- `3DStack13-1-coord.npy`: 50 frames of extracted `[row, col, class]` atomic coordinates (`85,033` C and `970` Si observations total)

Our initial audit immediately revealed five critical physical factors that shape the entire discovery pipeline:
1. **2× Pixel-Scale Calibration Trap:** The nominal `16 nm / 512 px = 0.3125 Å/px` metadata would double all bond lengths. Pristine graphene C–C RDF peaks lie at `9.008 px` ($r_1 = 1.42\,\text{Å}$), `15.580 px` ($\sqrt{3}\,r_1$, ratio `1.7295`), and `18.028 px` ($2\,r_1$, ratio `2.0013`), calibrating the true scale to **`~0.1576 Å/px` (`~8.07 nm` FOV)**.
2. **Anisotropic Scan Distortion & Drift:** ~1.2% affine axis anisotropy across the 3 hexagonal bond directions plus `(-13, +10) px` cumulative drift across the 50 frames.
3. **Sub-Pixel Localization Noise ($\sigma_{\text{loc}}$):** Raw DCNN coordinates sit ~0.30–0.35 px off raw HAADF intensity centers, inflating apparent thermal variance and softening naive statistical potentials.
4. **3D Out-of-Plane Buckling vs. 2D Projection:** Substitutional $\text{Si-C}_3$ buckles out of plane ($z \approx 0.5\text{--}0.65\,\text{Å}$), shortening its 2D-projected bond length (~1.61–1.69 Å) relative to its 3D bond (~1.74–1.78 Å), whereas $\text{Si-C}_4$ is planar.
5. **100 kV Electron-Beam Effective Temperature ($T_{\text{eff}}$):** Dynamics are beam-driven rather than a 300 K thermal bath, making temperature-free mechanical methods (force balance, elastic dipoles) essential alongside statistical/ML methods.

---

## 2. Breadth-First Solution Architecture (7 Tracks)

We evaluate 7 complementary physics and ML approaches side by side before refining the strongest candidates:

| Track | Paradigm | Handles $T_{\text{eff}}$? | Handles Many-Body / 3D? | Module |
|---|---|---|---|---|
| **A** | Noise-Deconvolved Boltzmann Inversion & Motif-Stratified PMF | Anchored to C–C $k$ | Motif stratification | `src/gffd/methods/pmf_deconv.py` |
| **B** | Many-Body IBI / REM + 3D Tersoff / Stillinger–Weber Inversion | Anchored / Fitted | Full 3D + projection | `src/gffd/methods/ibi_bondorder.py` |
| **C** | **Athermal Force Balance ("Graphene-as-Dynamometer") & YBG** | **Temperature-free** | Uses C lattice as calibrated spring | `src/gffd/methods/force_balance.py` |
| **D** | **Eshelby / Kanzaki Elastic Dipole Strain-Field Inversion** | **Temperature-free** | Far-field $1/r$ continuum-atomistic | `src/gffd/methods/elastic_dipole.py` |
| **E** | Noise-Aware Equivariant Denoising Score Matching (JAX/Equinox) | Scaled via C–C / C–D | Full $E(2)$ many-body graph | `src/gffd/methods/score_matching.py` |
| **F** | Overdamped Langevin Force Matching & Markov State Model | Kinetic / $D$ calibrated | Separates jitter vs discrete hops | `src/gffd/methods/langevin_msm.py` |
| **G** | **Hierarchical Latent-$z$ Bayesian Inversion & Symbolic Law** | Anchored / Joint | Explicit latent 3D buckling $z_i$ | `src/gffd/methods/latent3d_symbolic.py` |

Every method is validated against **4 independent pillars**:
1. **Digital Twin STEM** synthetic blind ground-truth recovery (`src/gffd/digital_twin.py`)
2. **Held-Out Frames (`35..49`)** forward MD/MC generalization
3. **Quantum / Analytical Benchmarks** (DFT literature, Erhart–Albe 2005 Tersoff, local MLIP/xTB)
4. **Cross-Paradigm Triangulation** (temperature-free mechanical vs statistical/ML curves)

---

## 3. Phase 3 Refinements (`v1` -> `v2` -> `v3`), Joint 3D Consensus & Interactive Dashboard

Phase 3 implemented targeted physics refinements (`v2` and `v3`) across **all 7 tracks** while keeping `v1` baselines intact, unified 3D-to-2D projection scoring for held-out validation, recorded both marginal `self_runtime_s` and cumulative end-to-end `pipeline_runtime_s` (accounting for all prerequisite tracks in Consensus), and built parameter-weighted **Joint 3D Consensus Force Fields** (`src/gffd/methods/consensus.py`) with $\pm 1\sigma$ uncertainty bands:

- **`consensus_v3` Si–C Force Field (Digital Twin Blind Recovery):**
  - **Best overall Twin Force RMSE (`0.726 eV/Å`)**, beating `consensus` (`0.944 eV/Å`) and `v1` (`1.193 eV/Å`), with **`k_3D = 13.18 ± 5.48 eV/Å²`** (`211.1 ± 87.8 N/m`, `14.3%` error vs `15.38 eV/Å²` truth), **`r0_3D = 1.8143 ± 0.0224 Å`**, **`De_3D = 3.50 ± 0.53 eV`**, **`z_Si-C3 = 0.791 ± 0.027 Å`**.
  - **Cumulative pipeline runtime:** **`16.91 s`** (`agg = 0.011 s`, down ~2.8× from `v2` Consensus `46.96 s` thanks to JAX-gradient Track B `v3`).
- **`consensus_v3` Si–C Force Field (Real HAADF-STEM):**
  - **`r0_3D = 1.7235 ± 0.0484 Å`** (inside DFT range `1.72–1.80 Å`), **`k_3D = 21.66 ± 6.04 eV/Å²`** (`347.0 ± 96.8 N/m`), **`De_3D = 3.635 ± 0.43 eV`**, **`F_max = 3.035 eV/Å`** (`4.86 nN`), **`z_Si-C3 = 0.677 Å`**.
  - **Cumulative pipeline runtime:** **`38.62 s`** (`agg = 0.012 s`), compared against `48.53 s` for `v2` Consensus.
  - Explicitly contrasts against 2D-projected (`v3` Tracks A, E, F) estimates (`r0_2D = 1.5888–1.5970 Å`), reflecting $\sqrt{r_{\text{2D}}^2 + z^2}$ geometric foreshortening.
- **Key `v3` Breakthroughs Across Tracks A–G:**
  - **Track A (`v3` Curvature-Decoupled PMF):** Fixed `v2`'s `De = 0.60 eV` collapse (`De = 3.20 eV`, `k = 6.58 / 5.60 eV/Å²`, `r0_2D = 1.6008 / 1.5888 Å`, `1.31 s`).
  - **Track B (`v3` JAX-Grad 3D IBI):** Analytical `jax.value_and_grad` + L-BFGS-B cut runtime `~2.7×` (`40.95 s -> 15.65 s` STEM, `38.07 s -> 13.51 s` Twin).
  - **Track C (`v3` Noise-Deconvolved Standalone 3D Dynamometer):** Quadature localization deconvolution + autonomous `Si-C3/C4` $z$-buckling cut Real STEM $W_1$ from `0.2699 -> 0.1466 Å` (`De = 2.314 eV`, `z = 0.600 Å`, zero Track B dependency).
  - **Track D (`v3` Multipole Eshelby-Kanzaki):** Added $1/r + D/r^3 + \cos(3\theta)/r^2$ core terms (`F_RMSE = 0.727 eV/Å` on Twin; **`r0_3D = 1.7667 Å`, `k = 19.47 eV/Å²`, $W_1 = 0.1067\,\text{Å}$** on Real STEM in `0.40 s`).
  - **Track E (`v3` Quintic Smooth Multi-Atom DSM):** Removed `v2`'s `2.0 Å` tail cusp, halving Twin $W_1$ (`0.2365 -> 0.1212 Å`, `k = 11.80 / 11.30 eV/Å²`, `r0_2D = 1.546 / 1.589 Å`).
  - **Track F (`v3` Compliance-Calibrated OU + CT-MSM):** Dividing by the exact JAX 3D Hessian collective cage compliance (`c_cage = 0.210`) brought stiffness to **`14.80 eV/Å²`** (`3.8%` error vs Twin truth!) and **`11.91 eV/Å²`** on Real STEM (`1.47 s` pipeline).
  - **Track G (`v3` Dipole-Anchored Latent-3D + Symbolic):** Anchored by Track D's temperature-free `(r0, k)` prior (`F_RMSE = 1.026 eV/Å` on Twin; **`r0_3D = 1.7145 Å`, `k = 18.63 eV/Å²`, `De = 3.681 eV`** on Real STEM, `2.43 s` pipeline).

Explore all 46 records (`v1`, `v2`, `v3`, `consensus`, `consensus_v3` across Digital Twin & Real STEM), interactive force/residual curves, Pareto accuracy-vs-cumulative-compute trade-offs (`Cumulative Pipeline` vs `Self` timing toggle), and sortable metrics in the self-contained HTML dashboard:
- **Interactive Dashboard:** [`results/phase3/dashboard.html`](results/phase3/dashboard.html)
- **Tables & Summary Figures:** [`results/phase3/comparison_v1_v2_v3.csv`](results/phase3/comparison_v1_v2_v3.csv), [`results/phase3/consensus_summary.json`](results/phase3/consensus_summary.json), [`results/phase3/figures/`](results/phase3/figures/)

*(Phase 2 breadth-first baseline tables remain archived in [`results/phase2/`](results/phase2/).)*

---

## 4. Phase 4: Four-Pillar Independent Validation & OOD Generalization

All top `v3`/`v2` 3D candidates (`consensus_v3`, `consensus_v2`, `track_B_v2`, `track_D_v3`, `track_G_v3`) and the 2D contrast baseline (`track_A_v3_2d`) were evaluated against held-out STEM frames `35..49` under forward 3D JAX Langevin MD, an analytical JAX `x64` implementation of **Erhart–Albe (2005) `SiC-II` Tersoff** ([`src/gffd/tersoff_ea.py`](src/gffd/tersoff_ea.py)), quantum DFT reference windows, and four **out-of-domain (OOD)** stress tests ([`results/phase4/validation_summary.json`](results/phase4/validation_summary.json)):

| Model | Pillar 2 MD `Si-C3` 2D / `z` (Å) | Pillar 2 `W1` (`35..49`, Å) | Pillar 3 `F_RMSE` vs EA (eV/Å) | DFT Checks (`r0 / k / De`) | OOD 1 Peak Force (eV/Å) | OOD 2 Lindemann `3500 K` | OOD 3 `Si-C2` Edge (Å) | OOD 4 Umbrella Barrier / `z_eq` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Erhart–Albe (`Z=3` Ref)** | — | — | `0.000` | `Pass / Edge / Pass` | `6.878` | — | `1.760` | **`0.619 eV`** / `0.573 Å` |
| **`consensus_v3` (3D)** | `1.507 / 0.715` | `0.1058` | `4.694` | **`Pass / Pass / Pass`** | `6.077` | **`0.0624`** (intact) | `1.698` | `1.325 eV` / `0.764 Å` |
| **`track_D_v3` (Dipole 3D)** | **`1.514`** / `0.789` | **`0.0914`** | **`4.136`** | **`Pass / Pass / Pass`** | `6.030` | `0.0645` (intact) | **`1.740`** | `1.819 eV` / `0.859 Å` |
| **`track_B_v2` (3D IBI)** | **`1.514`** / `0.801` | `0.0919` | `4.908` | **`Pass / Pass / Pass`** | **`6.136`** | `0.0711` (intact) | `1.846` | `1.752 eV` / `0.859 Å` |
| **`track_G_v3` (Latent3D)** | `1.489 / 0.733` | `0.1169` | `5.298` | `Fail / Pass / Pass` | `6.037` | `0.0677` (intact) | `1.690` | `1.334 eV` / `0.764 Å` |
| **`consensus_v2` (3D)** | `1.491 / 0.678` | `0.1193` | `5.966` | `Fail / Pass / Pass` | `6.037` | `0.0722` (intact) | `1.668` | **`0.949 eV`** / **`0.668 Å`** |
| **`track_A_v3_2d` (2D)** | `1.466 / 0.454` | `0.1411` | `7.579` | **`Fail / Fail`** / Pass | `6.110` | `0.0951` (intact) | **`1.523`** *(collapses)* | **`0.047 eV`** *(flat)* / `0.286 Å` |

**Core Insights:**
1. **`Consensus v3`** (`r0 = 1.724 ± 0.048 Å`, `k = 21.66 ± 6.04 eV/Å²` [`347.0 N/m`], `De = 3.64 ± 0.43 eV`, `z = 0.677 Å`) satisfies all three DFT constraints simultaneously and cuts `F_RMSE` vs analytical Erhart–Albe by `21%` vs `v2` (`5.97 -> 4.69 eV/Å`).
2. **`Track D v3` (`0.395 s`)** is the single-track Pareto winner (`F_RMSE = 4.136 eV/Å`, held-out `W1 = 0.0914 Å`), proving that temperature-free mechanical force balance beats brute-force neural force matching (`Track C`, `20.5 s`) under STEM localization noise.
3. **2D Failure Proof:** Fitting in the projected 2D plane (`Track A v3`) fails DFT checks, contracts under-coordinated `Si-C2` edges (`1.523 Å`), and flattens out-of-plane umbrella bistability (`0.047 eV` vs `1.325 eV` for `Consensus v3`).

---

## 5. Track D `v4`: Many-Body 3D Bond-Order Engine, Temp-Free Ablation & Real-Time Learning

Building directly on `Track D v3`, **`Track D v4`** ([`src/gffd/methods/eshelby_bondorder.py`](src/gffd/methods/eshelby_bondorder.py)) upgrades the single-motif pair model to a coordination-aware **Abell/Tersoff-Morse bond-order + fitted 3-body angular** engine (`sic_gamma_bo`, `si_lambda`, `si_cos0`, `sisi_r0`), fusing 6-fold Fourier alignment, 48-atom vmapped C-lattice dynamometer slopes, exact 3D $\text{Si-C}_3$ force projection/vertical equilibrium, and multi-motif geometry (`Si-C3`, `Si-C4`, `Si-C2`, `Si-Si`):

| Dataset / Benchmark | `track_D_v3` (Pair) | **`track_D_v4` (Many-Body)** | **`track_D_v4_tfree` (Zero-$T$ Ablation)** | `consensus_v3` |
| :--- | :---: | :---: | :---: | :---: |
| **Digital Twin `r0` / `k` / `F_RMSE`** (`1.760 / 15.38`) | `1.820 / 10.65 / 0.727` | **`1.747 / 17.25 / 0.257`** *(2.8× cut!)* | **`1.750 / 17.52 / 0.341`** | `1.814 / 13.18 / 0.726` |
| **Real STEM `r0(Z=3)` / `z_Si` (Å)** *(DFT `1.72–1.80 / 0.50–0.65`)* | `1.767 / 0.756` | **`1.766 / 0.602`** *(both in DFT!)* | **`1.771 / 0.607`** *(both in DFT!)* | `1.724 / 0.677` |
| **Real STEM `k` / `De` / `r0(Z=4)`** | `19.47 / 3.20 fixed / —` | **`12.88 / 3.55 / 1.698 Å`** | **`12.99 / 3.57 / 1.697 Å`** | `21.66 / 3.64 / —` |
| **Pillar 2 Forward MD `W1` (`35..49`, Å)** | `0.0914` | **`0.0820`** *(beats Cons v3!)* | **`0.0795`** *(best overall!)* | `0.1058` |
| **OOD 4 Umbrella Barrier / `z_eq` (EA `0.619 / 0.573`)** | `1.819 eV / 0.859 Å` | **`1.100 eV / 0.764 Å`** | **`1.128 eV / 0.764 Å`** | `1.325 eV / 0.764 Å` |
| **Real STEM Runtime (s) / Streaming (ms/frame)** | `0.400 s` | **`0.594–0.793 s` (`~38 ms/fr`)** | **`0.641–0.708 s`** | `38.62 s` *(65× slower)* |

- **Strictly Temp-Free Consistency:** `v4_tfree` (zero $k_B T_{\text{eff}}$ anywhere, site-block bootstrap UQ) agrees with `v4` to within **`0.004 Å`** on `r0` and **`0.11 eV/Å²`** on `k`, confirming mechanical equilibrium drives accuracy.
- **Interactive Real-Time STEM Visualisation:** Open [`results/phase4/track_d_v4_learning_viz.html`](results/phase4/track_d_v4_learning_viz.html) to scrub frames `1..35` live and inspect Eshelby displacements + evolving $U(r; Z)$ curves ([`05_track_d_v4_realtime_learning.gif`](results/phase4/figures/05_track_d_v4_realtime_learning.gif)).

---

## 6. Lessons Learned & Future Work

- **Structural inductive bias over black-box regression:** Fusing mechanical Eshelby equilibrium, exact 3D projection, and 48-atom vmapped dynamometer slopes (`Track D v4`, `~0.6–0.8 s`) outperforms neural GNN force matching (`Track C`, `20.5 s`) and cuts Digital Twin 3D Force RMSE nearly 3× vs `v3`/`Consensus v3`.
- **Host C–C divacancy compliance (`Si-C4` residual):** Even when `Track D v4` infers $\gamma_{\text{bo}} = -0.092$ (`r0(Z=4) = 1.698 Å`), rigid host C–C springs around a graphene divacancy hold 3D MD `Si-C4` near `1.805 Å` vs STEM `1.646 Å`; future work should jointly parameterize **defect-ring C–C softening** alongside `Si–C`.
- **Transition-state angular screening & beam physics:** Screening $\lambda_{\text{Si}}$ near planarity will lower the `Si-C3` umbrella barrier (`1.10 -> ~0.62 eV`), while Poisson-timed `100 kV` electron knock-on kicks + sparse 3D tilt/EELS data + CUDA `jaxlib` will break remaining `De`/`z_Si` and athermal $T_{\text{eff}}$ approximations.

---

## 7. Repository Layout

```text
graphene_force_field_disco/
├── AGENTS.md                                       # Always-on workspace rules & physics guardrails
├── tasks.md                                        # Persistent cross-session progress, logs & roadmap
├── pyproject.toml                                  # uv + JAX/Optax/Equinox/ASE/nbconvert environment
├── project_info/                                   # READ-ONLY original challenge files & raw .npy stacks
├── .agents/skills/                                 # Workspace-local domain & JAX skills
├── docs/                                           # Literature review & journal-style final_report.md
├── notebooks/graphene_force_field_discovery.ipynb  # Executed end-to-end walkthrough notebook
├── src/gffd/                                       # Core library (JAX x64, tersoff_ea, validation, eshelby_bondorder, viz)
├── scripts/                                        # Reproducible phase entrypoints (01..05)
├── results/                                        # Phase 1..4 JSON/CSV metrics, PNGs/GIF & HTML dashboards
└── tests/                                          # pytest suite (36 tests across Phases 1..5)
```

---

## 8. Environment & Reproduction

```bash
# 1. Install dependencies (CPU JAX + dev tools)
uv sync --extra dev

# Optional: RTX 4070m CUDA acceleration (when NVIDIA CUDA driver is active)
# uv sync --extra dev --extra cuda

# 2. Run automated test suite & linter
uv run ruff check src tests scripts
uv run pytest -v

# 3. Run Phases 1–4 + Track D v4 & real-time visualisations end-to-end
MPLCONFIGDIR=/tmp/mpl uv run python scripts/01_phase1_audit_and_refine.py
MPLCONFIGDIR=/tmp/mpl uv run python scripts/02_phase2_breadth_first.py
MPLCONFIGDIR=/tmp/mpl uv run python scripts/03_phase3_refinement.py
MPLCONFIGDIR=/tmp/mpl uv run python scripts/04_phase4_validation.py
MPLCONFIGDIR=/tmp/mpl uv run python scripts/05_track_d_v4_and_viz.py

# 4. Explore outputs
# - Journal report:          docs/final_report.md
# - Walkthrough notebook:    notebooks/graphene_force_field_discovery.ipynb
# - Interactive HTML (4+3):  results/phase4/dashboard.html
# - Real-Time Learning Viz:  results/phase4/track_d_v4_learning_viz.html
```
