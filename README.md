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

## 3. Phase 2 Breadth-First Summary (Real STEM & Digital Twin)

Running all 7 tracks blindly on the JAX 3D Digital Twin (`r0_3D = 1.760 Å`, `k = 15.38 eV/Å²`, `De = 3.20 eV`, 2D-proj `1.596 Å`) and Real STEM (`frames 0..34` train, `35..49` held-out) revealed clear complementary strengths:

- **Best 3D Potential & Force Recovery — Track B (`3D Forward-Projection + IBI`):** Achieved the lowest Digital Twin force RMSE (`1.193 eV/Å`, `15.0%` stiffness error) and inferred **$r_0^{\text{3D}} = 1.803\,\text{Å}$, $k = 14.04\,\text{eV/Å}^2$, $D_e = 3.28\,\text{eV}$, $z_{\text{Si-C3}} = 0.785\,\text{Å}$** on Real STEM — closely matching published DFT ranges (`1.73–1.80 Å`, `10–18 eV/Å²`).
- **Best Temperature-Free Stiffness Recovery — Track D (`Eshelby Elastic Dipole`):** Recovered Digital Twin stiffness within **`5.5%`** (`14.53` vs `15.38 eV/Å²`) without any effective-temperature assumption; on Real STEM (`150` isolated $\text{Si-C}_3$ sites) measured isotropic dipole **$P = 7.56 \pm 1.42\,\text{eV}$**, Kanzaki outward force **`3.29 eV/Å` (`5.27 nN`)**, **$r_0 = 1.745\,\text{Å}$, $k = 15.61\,\text{eV/Å}^2$**.
- **Best 2D Distribution & Neural Score Fit — Tracks A, G & E:** Track A recovered `1.608 Å` (vs `1.596 Å` 2D Twin truth) and `k_B T_eff = 0.1052 eV` on Real STEM (`W1 = 0.0383 Å`); Track E (`E(2)` DSM) achieved the lowest Real STEM held-out $W_1$ (`0.0243 Å`) while exposing a $\sigma$-smoothing temperature inflation to fix in Phase 3; Track G's symbolic BIC cleanly favored SINDy/Mie/Morse over LJ(12,6) and Buckingham.
- **Dynamical Regime Discovery — Track F (`Langevin + MSM`):** Out-of-sample drift $R^2 = -0.14$ proves the 33.5 s/frame STEM cadence lies in the discrete beam-driven hopping regime rather than overdamped continuous drift; the reversible MSM ranks $\text{Si-C}_3$ ($\pi = 33.3\%$, $\Delta F = 0$) < `Si_dimer` ($+0.015\,\text{eV}$) < $\text{Si-C}_2$ edge ($+0.047\,\text{eV}$) < $\text{Si-C}_4$ ($+0.110\,\text{eV}$) < $\text{Si-C}_1$ ($+0.207\,\text{eV}$).

Full per-track metrics and diagnostic plots live in [`results/phase2/scoreboard.csv`](results/phase2/scoreboard.csv) and [`results/phase2/figures/`](results/phase2/figures/).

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
```
