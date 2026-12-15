# Quantitative Physics & DFT Benchmarks: Graphene and Si-Doped Graphene

Reference values for validating inferred C–C and Si–C interaction laws in `gffd`.

## Unit Conversions
- Length: $1\,\text{Å} = 0.1\,\text{nm}$
- Energy: $1\,\text{eV} \approx 96.485\,\text{kJ/mol} \approx 23.061\,\text{kcal/mol}$
- Force: $1\,\text{eV/Å} = 1.602176634\,\text{nN}$
- Spring / Force Constant: $1\,\text{eV/Å}^2 = 16.02176634\,\text{N/m}$
- Thermal Energy: $k_B = 8.617333262 \times 10^{-5}\,\text{eV/K}$ ($k_B T_{300\text{K}} \approx 0.02585\,\text{eV}$)

## Pristine Graphene (C–C) Reference Benchmarks
- **Equilibrium bond length ($r_0$)**: $1.420\,\text{Å}$ (2nd NN: $2.460\,\text{Å}$, 3rd NN: $2.840\,\text{Å}$)
- **Bond dissociation / cohesive scale ($D_e$)**: $\sim 4.9\text{--}5.4\,\text{eV}$ per bond (cohesive energy $\sim 7.4\text{--}7.9\,\text{eV/atom}$ at 3 half-bonds)
- **Stretching force constant ($k_{\text{C-C}}$)**: $\sim 25\text{--}30\,\text{eV/Å}^2$ ($\sim 400\text{--}480\,\text{N/m}$, from DFT & Raman G-band)
- **2D Elastic Constants**: 2D Young's modulus $E_{2D} \approx 340\,\text{N/m}$ ($\sim 21.2\,\text{eV/Å}^2$), Poisson's ratio $\nu \approx 0.165\text{--}0.19$

## Si-Doped Graphene Motifs (DFT & STEM Literature)
- **$\text{Si-C}_3$ (Substitutional 3-fold, buckled)**:
  - 3D Si–C bond length: $1.73\text{--}1.80\,\text{Å}$ (typically $\sim 1.75\text{--}1.78\,\text{Å}$)
  - Out-of-plane Si buckling height $z_{\text{Si}}$: $0.50\text{--}0.65\,\text{Å}$ above C basal plane
  - 2D-projected Si–C bond length: $\sim 1.62\text{--}1.69\,\text{Å}$
  - Pyramidal C–Si–C bond angle (3D): $\sim 108^\circ\text{--}113^\circ$ (2D projected mean $\sim 114^\circ\text{--}120^\circ$)
  - Bond-inversion (umbrella flip) barrier: $\sim 2.4\text{--}3.8\,\text{eV}$
- **$\text{Si-C}_4$ (Divacancy 4-fold, planar)**:
  - 3D/2D Si–C bond length: $1.72\text{--}1.95\,\text{Å}$ (typically $\sim 1.78\text{--}1.85\,\text{Å}$ depending on strain/symmetry)
  - Out-of-plane buckling: $\approx 0.0\,\text{Å}$ (planar $D_{2h}$/$D_{4h}$-like)
- **Si–C stretching stiffness ($k_{\text{Si-C}}$)**: softer than C–C, typically $\sim 10\text{--}18\,\text{eV/Å}^2$ ($\sim 160\text{--}290\,\text{N/m}$; bulk SiC $r_0 \approx 1.89\,\text{Å}$ is softer still, whereas compressed/strained planar $\text{Si-C}_3$ in graphene is stiffer).
- **Si–C bond energy ($D_e$)**: $\sim 3.0\text{--}4.0\,\text{eV}$ (Erhart–Albe / DFT defect binding scales).

## Classical Analytical Reference Forms
- **Morse Potential**:
  $$U(r) = D_e \left(1 - e^{-\alpha (r - r_0)}\right)^2 - D_e, \quad F(r) = -\frac{dU}{dr} = -2 D_e \alpha \left(1 - e^{-\alpha(r - r_0)}\right) e^{-\alpha(r - r_0)}$$
  Harmonic curvature at $r_0$: $k = U''(r_0) = 2 D_e \alpha^2$. Maximum tensile restoring force occurs at $r_{\text{infl}} = r_0 + \frac{\ln 2}{\alpha}$ with $|F_{\max}| = \frac{1}{2} D_e \alpha$.
- **Erhart & Albe (2005) Tersoff Si–C (TEA)**: See `docs/literature_review.md` and `src/gffd/validation/benchmarks.py`.
