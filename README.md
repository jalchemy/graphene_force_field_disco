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

## 3. Repository Layout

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

## 4. Environment & Reproduction

```bash
# 1. Install dependencies (CPU JAX + dev tools)
uv sync --extra dev

# Optional: RTX 4070m CUDA acceleration (when NVIDIA CUDA driver is active)
# uv sync --extra dev --extra cuda

# 2. Run automated test suite
uv run pytest -v

# 3. Run Phase 1 audit, raw-STEM refinement, motif/trajectory extraction & Digital Twin generation
uv run python scripts/01_phase1_audit_and_refine.py
```
