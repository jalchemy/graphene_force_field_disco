# Graphene Force-Field Discovery from Atomic-Resolution HAADF-STEM Video

**Challenge 2.2 Summary Report** · *Distances in Å, energies in eV, forces in eV/Å ($1\,\text{eV/Å} = 1.602\,\text{nN}$), stiffnesses in eV/Å² ($1\,\text{eV/Å}^2 = 16.02\,\text{N/m}$).*

---

## 1. Motivation & Hidden Physical Traps

Atomic-resolution HAADF-STEM movies (`50` frames of Si-doped graphene at `100 kV`, `33.5 s/frame`) track individual C and Si atoms over time, but inferring a true 3D interatomic potential $U(r)$ and force law $F(r) = -\mathrm{d}U/\mathrm{d}r$ directly from raw coordinates fails unless three experimental traps are corrected first:

1. **Pixel-Scale & Scan-Distortion Trap:** Nominal metadata (`16 nm / 512 px = 0.3125 Å/px`) doubles all bond lengths. Aligning pristine graphene pair peaks (`9.008`, `15.580`, `18.028 px` to $1.420\,\text{\AA}$, $\sqrt{3}\,r_1$, $2\,r_1$) calibrates the true pitch to **`0.15695 Å/px`** (`8.036 nm` FOV) and reduces scan-coil anisotropy from **`1.905%` $\to$ `0.037%`**. HAADF $Z$-contrast (`Si/C = 2.71×`) isolates Si at `99.4%` purity with Cramér–Rao localization noise $\sigma_{\text{loc}} \approx 0.038\,\text{\AA}$.
2. **3D Out-of-Plane Buckling vs. 2D Foreshortening:** Planar $\text{Si-C}_4$ divacancies lie in the graphene sheet ($z = 0$), whereas 3-coordinated $\text{Si-C}_3$ sites buckle out of plane by $z_{\text{Si}} \approx 0.5\text{--}0.65\,\text{\AA}$. Any estimator that fits in 2D mistakes the shortened projection ($r_{2\text{D}} = \sqrt{r_{3\text{D}}^2 - z^2} \approx 1.597\,\text{\AA}$) for a shorter, overly soft bond.
3. **Athermal `100 kV` Beam Heating:** Electron knock-on collisions inject kinetic energy far above room temperature ($k_B T_{\text{eff}} \gg 25.8\,\text{meV}$), making temperature-dependent Boltzmann inversion ($U \propto -k_B T_{\text{eff}} \ln g(r)$) sensitive to uncertain $T_{\text{eff}}$.

---

## 2. Chosen Solution: The 3D Eshelby Bond-Order Dynamometer (`EBD`)

After systematically benchmarking seven discovery paradigms (`Tracks A–G`), iterative refinements (`v1` $\to$ `v3`), Bayesian Consensus, and residual $\Delta$-learning on a calibrated 3D Digital Twin (documented in full in [`docs/pareto_report.md`](pareto_report.md)), our chosen solution is the **3D Eshelby Bond-Order Dynamometer (`EBD`)** and its strictly temperature-free variant **`EBD-TFree`** (`track_D_v4` and `track_D_v4_tfree` in [`src/gffd/methods/eshelby_bondorder.py`](../src/gffd/methods/eshelby_bondorder.py)). `EBD` achieves the best accuracy–compute Pareto efficiency, solving real-STEM inference in **`~0.8–1.7 s`** (`~45 ms/frame` streaming) without in-loop MD rollouts.

### Physical Intuition & Carbon Lattice Dynamometer Derivation

Rather than relying on uncertain beam temperatures or noisy frame-to-frame velocities, `EBD` treats the surrounding graphene honeycomb—whose C–C bond length ($1.420\,\text{\AA}$) and stiffness ($k_{\text{CC}} \approx 42.3\,\text{eV/Å}^2$) are known—as a calibrated **mechanical spring balance ("Carbon Lattice Dynamometer")** operating across three coupled scales:

1. **Far-Field Eshelby–Kanzaki Strain Bridge:** When an oversized Si atom pushes outward on its $Z$ carbon neighbors, linear 2D elasticity predicts an isotropic far-field radial displacement field $u_r(r) = C / r$ for $r \in [1.35, 6.20]\,\text{\AA}$. Aligning an ideal honeycomb to the outer annulus gives $C$, and the calibrated honeycomb Green's constant $K_{\text{lat}} = 2\pi \mu_{2\text{D}}^{\text{eff}}$ converts $C$ directly into the elastic dipole $P_{\text{iso}} = 2\pi \mu_{2\text{D}}^{\text{eff}} C$ and the outward Kanzaki force per Si–C bond at observed neighbor radius $R_1$:
   $$F_K(R_1) = \frac{2 P_{\text{iso}}}{Z R_1}, \qquad \text{(independent of } k_B T_{\text{eff}}\text{).}$$
2. **Local 48-Atom Carbon Lattice Dynamometer ($\text{Si-C}_4$ Slope):** For each planar $\text{Si-C}_4$ center, we evaluate the restoring force $\mathbf{F}_i^{\text{C-net}}(\{\mathbf{R}_C\}) = -\nabla_{\mathbf{R}_i} U_{\text{CC}}$ exerted by the surrounding 48 carbon atoms alone (via `jax.vmap`). Static Newton equilibrium on each first-shell carbon atom $i$ requires $\mathbf{F}_{\text{Si}\to\text{C}_i} + \mathbf{F}_i^{\text{C-net}} = \mathbf{0}$. Regressing the inward radial force $F_{\text{rad}}(r_i) = -\mathbf{F}_i^{\text{C-net}} \cdot \hat{\mathbf{r}}_i$ against $r_i$—and dividing out errors-in-variables attenuation $\text{att} = 1 - 2\sigma_{\text{loc}}^2 / \mathrm{Var}(r)$—directly yields the $\text{Si-C}_4$ bond stiffness $k_4 = -\mathrm{d}F_{\text{rad}}/\mathrm{d}r$ without assuming $T_{\text{eff}}$.
3. **3D Pyramidal Projection & Coordination Bond-Order:** For $\text{Si-C}_3$ with 2D projected radius $r_1$ and out-of-plane height $z$, the 3D bond length is $r_{3\text{D}} = \sqrt{r_1^2 + z^2}$ and the 4-atom pyramidal energy combines an Abell–Tersoff bond-order Morse term ($b(Z) = e^{-\gamma_{\text{bo}}(Z - 3)}$) with a 3-body angular penalty:
   $$U_{\text{pyr}}(r_1, z) = 3 f_c(r_{3\text{D}})\, D_e\!\left(e^{-2\alpha(r_{3\text{D}}-r_0)} - 2 b(Z) e^{-\alpha(r_{3\text{D}}-r_0)}\right) + 3 f_c^2 \lambda_{\text{Si}}(\cos\theta - \cos\theta_0)^2, \quad r_{\text{eq}}(Z) = r_0 + \frac{\gamma_{\text{bo}}(Z-3)}{\alpha}.$$
   Enforcing vertical buckling equilibrium $F_z = -\partial U_{\text{pyr}}/\partial z = 0$ and radial Kanzaki balance $F_r = -\frac{1}{3}\partial U_{\text{pyr}}/\partial r_1 = F_K(R_1)$—jointly with $\text{Si-C}_4$ / $\text{Si-C}_2$ geometry and `k4`—determines $(r_0, D_e, \alpha, \gamma_{\text{bo}}, \lambda_{\text{Si}}, \cos\theta_0, z_{\text{Si}})$ in `EBD-TFree`, while `EBD` optionally adds a lightly weighted CRLB-deconvolved bond-length likelihood (`0.05` weight) to sharpen $D_e$ and uncertainty estimates.

![EBD Mechanism, Discovered Potentials, and Pareto Frontier](../results/phase4/figures/07_ebd_method_and_pareto.png)
*Fig. 1: (A) Real-STEM Carbon Lattice Dynamometer around an isolated $\text{Si-C}_3$ site showing measured Eshelby displacement vectors $\mathbf{u}(\mathbf{r})$ and $u_r(r) \sim C/r$ decay. (B) Discovered 3D potentials $U(r; Z=2,3,4)$ vs. Erhart–Albe `SiC-II` Tersoff, the DFT $r_0$ band (`1.72–1.80 Å`), and the 2D foreshortening trap (`Track A`). (C) Digital Twin accuracy–compute Pareto frontier placing `EBD` and `EBD-TFree` cleanly at the Pareto knee (full multi-track comparison in [`pareto_report.md`](pareto_report.md)).*

---

## 3. Quantitative Force Field & Independent Four-Pillar Validation

On real HAADF-STEM frames `0..34`, `EBD` and `EBD-TFree` agree to within `0.004 Å` on $r_0$ and `0.11 eV/Å²` on $k$, proving that mechanical lattice equilibrium—not assumed beam temperature—drives accuracy. Every $\text{Si-C}_3$ parameter falls inside published DFT windows (`r0 in [1.72, 1.80] Å`, `k in [10, 22] eV/Å²`, `De in [3.0, 4.2] eV`, `z in [0.50, 0.65] Å`):

| Interaction / Motif | Model | $r_0^{\text{3D}}$ ($\text{Å}$) | $k$ ($\text{eV/Å}^2$ / $\text{N/m}$) | $D_e$ ($\text{eV}$) | $z_{\text{Si}}$ ($\text{Å}$) | Key Quantitative Result / Validation |
|---|---|---|---|---|---|---|
| **$\text{Si-C}_3$ ($Z=3$)** | **`EBD`** (`track_D_v4`) | **`1.766 ± 0.016`** | **`12.88 ± 1.68`** / `206` | **`3.55`** | **`0.602`** | $\gamma_{\text{bo}} = -0.092$; Twin Force RMSE **`0.257 eV/Å`** |
| **$\text{Si-C}_3$ ($Z=3$)** | **`EBD-TFree`** (`v4_tfree`) | **`1.771 ± 0.061`** | **`12.99 ± 0.97`** / `208` | **`3.57`** | **`0.607`** | **Zero $k_B T_{\text{eff}}$**; best held-out `W1 = 0.0795 Å` |
| **$\text{Si-C}_4$ ($Z=4$)** | `EBD` / `EBD-TFree` | `1.698` / `1.697` | `15.47` / `15.82` | `4.26` | `0.000` | Planar divacancy bond contraction (`OOD 3` planar) |
| **$\text{Si-C}_2$ ($Z=2$) / $\text{Si–Si}$** | `EBD` (`v4`) | `1.834` / `2.202` | — | `2.95` / `2.20` | `0.502` / — | Stable edge & dimer geometry (vs 2D collapse) |
| **$\text{C–C}$ (Bulk / Near-Si)** | Phase 1 Metrology + EA | `1.420` / `1.458` | `42.3` / `678` | `5.00` | `0.000` | Near-Si C–C ring bonds are `2.7%` strained |

![EBD Independent Validation: Held-Out STEM, DFT, and All 4 OOD Stress Tests](../results/phase4/figures/08_ebd_validation_and_ood.png)
*Fig. 2: Independent validation of `EBD` and `EBD-TFree`. (A) Forward 3D JAX Langevin MD matches held-out STEM frames `35..49` (`W1 = 0.0820 / 0.0795 Å`, vs `0.1411 Å` for 2D `Track A`). (B) Both pass `3/3` DFT brackets alongside Erhart–Albe Tersoff. (C–F) Out-of-domain stress tests: smooth `0–24%` uniaxial tensile loading (`6.04–6.07` vs EA `6.88 eV/Å`), thermal shock integrity up to `3500 K` (Lindemann `< 0.072`, well below `0.15`), physically stable `Si-C4 / Si-C2 / Si-Si` topologies (whereas 2D `Track A` collapses `Si-C2` to `1.523 Å`), and symmetric $\text{Si-C}_3$ umbrella inversion (`1.10–1.13 eV`, cutting `v3`'s `1.82 eV` overshoot while 2D `Track A` collapses to `0.047 eV`).*

---

## 4. Summary & Conclusions

1. **Physical calibration and 3D deprojection are non-negotiable:** Correcting the `2×` pixel-scale error, `1.9%` scan anisotropy, and out-of-plane $\text{Si-C}_3$ buckling is essential—purely 2D models (`Track A`) fail DFT `r0` and `k` bounds, collapse under-coordinated `Si-C2` edges (`1.523 Å`), and lose the pyramidal inversion barrier (`0.047 eV`).
2. **Mechanical lattice equilibrium outperforms thermal and neural-force baselines:** By using the graphene honeycomb as a calibrated 3D dynamometer, **`EBD` / `EBD-TFree`** avoids `100 kV` beam-temperature ambiguity (`T_eff`), cuts Digital Twin 3D Force RMSE nearly `3×` (`0.727 -> 0.257 eV/Å`), achieves the best held-out forward-MD accuracy (`W1 = 0.0795 Å`), passes all DFT checks, and generalizes cleanly across extreme tensile strain, `3500 K` thermal shock, and unseen defects in under `1 s` on a single processor.
3. **Remaining physical frontiers:** Even with coordination bond-order splitting ($\gamma_{\text{bo}} = -0.092$), rigid pristine C–C host springs hold forward-MD $\text{Si-C}_4$ near `1.805 Å` vs STEM `1.646 Å`, and the umbrella barrier (`1.10 eV`) remains stiffer than Erhart–Albe (`0.62 eV`). Initial Phase 6–7 residual $\Delta$-learning experiments (`SimFree-Eq` vs `NES-DiffTRe`, detailed in [`docs/pareto_report.md`](pareto_report.md)) confirm that static equilibrium supervision also outperforms in-loop MD on defect-ring softening (`0.377` vs `0.398 eV/Å`, `3.3–4.6×` faster) and point the path toward joint defect-ring C–C compliance.

**Acknowledgements:** This project was conducted by a single human researcher working in close collaboration with Gemini AI as an interactive research and engineering assistant for code authoring/review, literature discovery, and result synthesis; all physical assumptions, scientific checks, validation criteria, and conclusions were verified and co-authored at every stage by the human author.
