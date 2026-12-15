# Graphene Force-Field Discovery (`gffd`)

**Uncovering quantitative interatomic interaction laws $U(r)$ and $F(r) = -dU/dr$ for $\text{Si–C}$, $\text{C–C}$, and $\text{Si–Si}$ directly from 50-frame atomic-resolution HAADF-STEM video of Si-doped graphene.**

> **Session Resume / Status:** Check [`tasks.md`](tasks.md) for current phase status, empirical discoveries, scoreboard metrics, and exact next actions.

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

## 3. Phase 3 Refinements (`v1` -> `v2`), Joint 3D Consensus & Interactive Dashboard

Phase 3 implemented targeted physics refinements (`v2`) across **all 7 tracks** while keeping `v1` baselines side by side, unified 3D-to-2D projection scoring for held-out validation, and constructed a Twin-calibrated **Joint 3D Consensus Force Field** (`src/gffd/methods/consensus.py`) with 16th–84th percentile ($\pm 1\sigma$) epistemic uncertainty bands:

- **Consensus 3D Si–C Force Field (Digital Twin Blind Recovery):**
  - **`r0_3D = 1.7688 ± 0.0820 Å`** (`|Δr0| = 0.0088 Å` vs `1.760 Å` ground truth)
  - **`k_3D = 11.09 ± 3.74 eV/Å²`** (`177.7 ± 59.9 N/m`), **`De_3D = 3.155 ± 0.619 eV`** (vs `3.20 eV` truth), **`z_Si-C3 = 0.674 ± 0.156 Å`**
  - **Best overall Twin Force RMSE (`0.944 eV/Å`)**, beating every individual `v1` and `v2` track.
- **Consensus 3D Si–C Force Field (Real HAADF-STEM):**
  - **`r0_3D = 1.6996 ± 0.0741 Å`**, **`k_3D = 15.34 ± 7.41 eV/Å²`** (`245.7 ± 118.7 N/m`), **`De_3D = 3.116 ± 0.510 eV`**, **`F_max = 1.978 ± 0.463 eV/Å`** (`3.17 ± 0.74 nN`), **`z_Si-C3 = 0.682 ± 0.078 Å`**
  - Explicitly contrasts against the 2D-projected (`v2` Tracks A, E, F) consensus (**`r0_2D = 1.5813 ± 0.0113 Å`, `k_2D = 3.85 ± 1.61 eV/Å²`**), demonstrating consistent $\sqrt{r_{\text{2D}}^2 + z^2}$ geometric foreshortening.
- **Key `v1 -> v2` Method Breakthroughs:**
  - **Track B (`v2` 5-Observable 3D IBI):** Improved Digital Twin `|Δk|/k` from `15.0% -> 8.4%` (`14.08` vs `15.38 eV/Å²`); Real STEM `r0_3D = 1.7797 Å`, `k = 14.79 eV/Å²`, `De = 3.430 eV`, `z = 0.784 Å`.
  - **Track D (`v2` Lattice Green's Dipole):** Cut Digital Twin force RMSE from `4.951 -> 1.553 eV/Å` and Real STEM `W1` from `0.1442 -> 0.1136 Å` (`z = 0.620 Å`, `0.58 s`).
  - **Track E (`v2` Physics-Residual E(2) DSM):** Eliminated the `v1` `42.26 eV/Å²` / `12.0 eV` temperature-inflation blowup (`k_3D` error on Twin dropped from `109.0% -> 5.9%`; Real STEM `W1 = 0.0331 Å`).
  - **Track F (`v2` OU Cage Variance + Bootstrapped MSM):** Replaced decorrelated finite-difference drift with site-offset-invariant OU increments, dropping `W1` to **`0.0113 Å` (Digital Twin)** and **`0.0245 Å` (Real STEM)** (`r0_2D = 1.5970 Å`, `0.25 s`).
  - **Track G (`v2` Robust Outlier-Mixture Latent-3D):** Unpinned Real STEM from lower bounds (`r0`: `1.5500 -> 1.6684 Å`, `De`: `1.500 -> 3.171 eV`, `z = 0.626 Å`) and halved Digital Twin `|Δr0|` (`0.0681 -> 0.0331 Å`).
  - **Track C (`v2` 3-Body C–C–Si Dynamometer):** Cut `Si-C4` transverse 3-body bias `>10×` in equilibrium tests and improved Twin `W1` from `0.2104 -> 0.0494 Å`.

Explore all 30 variants (`v1`, `v2`, `consensus_3d` across Digital Twin & Real STEM), interactive force/residual curves, Pareto accuracy-vs-compute trade-offs, and sortable metrics in the self-contained HTML dashboard:
- **Interactive Dashboard:** [`results/phase3/dashboard.html`](results/phase3/dashboard.html)
- **Tables & Summary Figures:** [`results/phase3/comparison_v1_v2.csv`](results/phase3/comparison_v1_v2.csv), [`results/phase3/consensus_summary.json`](results/phase3/consensus_summary.json), [`results/phase3/figures/`](results/phase3/figures/)

*(Phase 2 breadth-first baseline tables remain archived in [`results/phase2/`](results/phase2/).)*

---

## 4. Repository Layout

```text
graphene_force_field_disco/
├── AGENTS.md                        # Always-on workspace rules & physics guardrails
├── tasks.md                         # Persistent cross-session progress & metric log
├── pyproject.toml                   # uv + JAX/Optax/Equinox/ASE environment
├── project_info/                    # READ-ONLY original challenge files & raw .npy stacks
├── .agents/skills/                  # Workspace-local domain & JAX skills
├── docs/                            # Literature review & final report
├── src/gffd/                        # Core library (JAX x64, preprocessing, motifs, tracks, validation)
├── scripts/                         # Reproducible phase entrypoints
├── notebooks/                       # Presentation notebooks
├── results/                         # JSON/CSV metrics & figures
└── tests/                           # pytest suite (physics, gradients, preprocessing, recovery)
```

---

## 5. Environment & Reproduction

```bash
# 1. Install dependencies (CPU JAX + dev tools)
uv sync --extra dev

# Optional: RTX 4070m CUDA acceleration (when NVIDIA CUDA driver is active)
# uv sync --extra dev --extra cuda

# 2. Run automated test suite
uv run pytest -v

# 3. Run Phase 1 audit, raw-STEM refinement, motif/trajectory extraction & Digital Twin generation
uv run python scripts/01_phase1_audit_and_refine.py

# 4. Run Phase 2 breadth-first benchmark across Tracks A-G (Digital Twin + Real STEM)
uv run python scripts/02_phase2_breadth_first.py

# 5. Run Phase 3 v1 vs v2 refinements, 3D consensus & generate interactive HTML dashboard
uv run python scripts/03_phase3_refinement.py
# Open results/phase3/dashboard.html in any browser (zero external CDN dependencies)
```
