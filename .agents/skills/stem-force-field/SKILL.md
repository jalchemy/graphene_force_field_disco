---
name: stem-force-field
description: >-
  Domain workflow and physics constraints for inferring interatomic potentials
  and force fields from atomic-resolution HAADF-STEM video of Si-doped graphene.
  Use when preprocessing STEM coordinates, classifying Si/C defects, fitting or
  calibrating U(r)/F(r) potentials, or running validation checks in this repo.
---

# STEM Force-Field Discovery Workflow

Use this runbook whenever working with the Si-doped graphene STEM dataset (`3DStack13-1-exp.npy`, `3DStack13-1-coord.npy`) or evaluating inferred `C-C`, `Si-C`, and `Si-Si` interaction laws.

## Critical Physics & Data Guardrails

1. **Pixel-Scale & Scan-Distortion Calibration**:
   - Do **not** trust the nominal `16 nm / 512 px = 0.3125 Å/px` metadata blindly.
   - Calibrate directly to pristine bulk graphene C–C 1st-NN ($1.42\,\text{Å}$), 2nd-NN ($\sqrt{3}\times 1.42\,\text{Å}$), and 3rd-NN ($2\times 1.42\,\text{Å}$) peaks (`~0.1576 Å/px`, `~8.07 nm` FOV) and apply the $2\times 2$ affine unwarping matrix to remove the ~1.2% scan-axis anisotropy.
2. **Sub-Pixel Localization Noise ($\sigma_{\text{loc}}$)**:
   - Raw DCNN coordinates exhibit ~0.30–0.35 px offset relative to raw HAADF intensity centers. Always work from Gaussian-refined, drift-registered coordinates (`results/phase1/refined_dataset.npz`) and propagate or deconvolve $\sigma_{\text{loc}}$ so statistical potentials are not artificially softened.
   - Beware bright Si PSF halos masking adjacent C atoms and occasional low-$Z$ edge anomalies flagged as Si.
3. **3D Out-of-Plane Buckling vs. 2D Projection**:
   - `Si-C3` (3-fold substitutional) buckles out of plane ($z \approx 0.5\text{--}0.65\,\text{Å}$), projecting a true 3D bond ($\sim 1.74\text{--}1.78\,\text{Å}$) down to $\sim 1.61\text{--}1.69\,\text{Å}$ in 2D.
   - `Si-C4` (4-fold divacancy) stays nearly planar.
   - `Si-C2` / `Si-C1` represent undercoordinated hole/edge motifs.
   - Always stratify analysis by local motif rather than pooling all Si sites blindly.
4. **100 kV Electron-Beam Effective Temperature ($T_{\text{eff}}$)**:
   - Fluctuations are beam-driven, not a 300 K thermal bath. Statistical methods (Boltzmann inversion, IBI, DSM) recover $\beta_{\text{eff}} U(r)$ and require energy/force scaling (e.g., anchoring to C–C stiffness or comparing directly against temperature-free mechanical force-balance / elastic-dipole methods).
5. **Mandatory 4-Pillar Validation**:
   - Any reported $U(r)$ or $F(r) = -dU/dr$ must be checked against:
     1. Digital Twin blind ground-truth recovery (`src/gffd/digital_twin.py`)
     2. Held-out frame (`35..49`) forward MD/MC generalization
     3. Quantitative DFT / Erhart–Albe Tersoff / MLIP benchmarks ([physics_benchmarks.md](./references/physics_benchmarks.md))
     4. Cross-paradigm triangulation (temperature-free vs statistical/ML methods).

## Verification Steps

- Inspect quantitative ranges against [references/physics_benchmarks.md](./references/physics_benchmarks.md).
- Run `uv run pytest` after modifying preprocessing, motif extraction, or potential models.
