# Literature Review: Force-Field Discovery from Atomic-Resolution STEM Data of Si-Doped Graphene

> **Provenance note:** Bibliographic metadata and abstracts in this document were retrieved and verified using the **`literature-search-arxiv`** and **`literature-search-openalex`** skills. All source URLs used are listed at the bottom of this document.

---

## 1. Dataset Origin & Electron-Beam Physics

1. **Dataset Source — Kalinin, Dyck, Jesse, Ziatdinov (2021)** (*Science Advances* **7**, eabd5084; `arXiv:2006.10267`):
   - Acquired on a **Nion UltraSTEM 200** operated at **100 kV** in HAADF mode (`50` frames, `~33.5 s/frame`, `512 × 512` pixels).
   - Used rotationally invariant variational autoencoders (rVAEs) to discover structural order parameters and beam-induced defect/edge dynamics in Si-doped graphene.
   - **Critical electron-beam physics:** At $100\,\text{kV}$ accelerating voltage, the maximum relativistic elastic energy transfer to a carbon nucleus ($M_{\text{C}} = 12\,\text{u}$) is $T_{\max}^{\text{C}} \approx 19.9\,\text{eV}$ (near the knock-on displacement threshold in pristine graphene, $\sim 18\text{--}22\,\text{eV}$, and above defect-edge displacement thresholds), while for silicon ($M_{\text{Si}} = 28\,\text{u}$) it is $T_{\max}^{\text{Si}} \approx 8.5\,\text{eV}$. Thus, observed atomic rearrangements are **electron-beam-driven** rather than pure 300 K thermal equilibrium fluctuations.

2. **Direct STEM Force Reconstruction — Chakraborty, Ziatdinov, Dyck, Jesse, White, Kalinin (2020)** (*J. Appl. Phys.* **127**, 224301; `arXiv:2002.05689`):
   - Studied Si impurity dynamics at monolayer graphene edges under continuous STEM irradiation.
   - Compared two approaches:
     1. **Potential of Mean Force (PMF)** via Boltzmann inversion of the pair radial distribution function $g(r)$: $W(r) = -k_B T_{\text{eff}} \ln g(r)$.
     2. **Langevin force matching** on tracked trajectories.
   - **Key lesson:** Static pairwise PMF suffers from crowding/many-body lattice correlations and unknown $T_{\text{eff}}$, whereas dynamical force matching and many-body corrections yield cleaner effective interactions.

3. **Statistical Mechanics & Bayesian Lattice Inversion — Vlcek, Valleti, Ziatdinov, Kalinin (2019–2021)** (`arXiv:1806.07475`, `arXiv:1909.09244`, `arXiv:2001.06854`):
   - Introduced statistical distance minimization (SDM) and Bayesian Hamiltonian parameter inversion with uncertainty quantification from atomic-resolution STEM/STM snapshots.
   - Demonstrates how to propagate observation noise and finite-sample uncertainty into posterior credible intervals over interaction parameters.

---

## 2. Si-Doped Graphene Structure, Buckling & Quantum/Empirical Benchmarks

1. **Direct Chemical Bonding & Buckling of Si in Graphene — Zhou et al. (2012)** (*Phys. Rev. Lett.* **109**, 206803) & **Ramasse et al. (2013)** (*Nano Lett.* **13**, 4989):
   - Substitutional Si adopts two primary coordination motifs:
     - **$\text{Si-C}_3$ (threefold, $sp^3$-like pyramidal):** Si sits **out of the graphene basal plane** by $z_{\text{Si}} \approx 0.50\text{--}0.65\,\text{Å}$ with true 3D Si–C bond length $r_0^{\text{3D}} \approx 1.73\text{--}1.80\,\text{Å}$. In normal-incidence 2D STEM projection, the apparent bond length shrinks to $r_{2\text{D}} = \sqrt{r_{3\text{D}}^2 - z_{\text{Si}}^2} \approx 1.62\text{--}1.69\,\text{Å}$!
     - **$\text{Si-C}_4$ (fourfold divacancy, $sp^2d$-like):** Si occupies a divacancy and remains **nearly planar** ($z_{\text{Si}} \approx 0\,\text{Å}$) with Si–C bond lengths $\sim 1.72\text{--}1.95\,\text{Å}$ depending on local lattice strain.
2. **Beam-Driven Si–C Bond Inversion — Susi et al. (2014)** (*Phys. Rev. Lett.* **113**, 115501):
   - Showed that 60 keV (and 100 keV) electrons induce direct Si–C bond inversions (Stone–Wales-like switches / out-of-plane umbrella flips) with effective barriers of $\sim 2.4\text{--}3.8\,\text{eV}$.
3. **Analytical Si–C Bond-Order Potential — Erhart & Albe (2005)** (*Phys. Rev. B* **71**, 035211):
   - The TEA Tersoff potential (`Si-C-I` / `Si-C-II`) provides a standard analytical bond-order benchmark capturing coordination-dependent bond length and stiffness across diamond, graphene/graphite, and $\text{SiC}$.
   - Standard pristine graphene reference benchmarks: $r_0^{\text{C-C}} = 1.420\,\text{Å}$, $D_e^{\text{C-C}} \approx 4.9\text{--}5.4\,\text{eV}$, $k_{\text{C-C}} \approx 25\text{--}30\,\text{eV/Å}^2$ ($400\text{--}480\,\text{N/m}$), $E_{2\text{D}} \approx 340\,\text{N/m}$, $\nu \approx 0.165\text{--}0.19$.

---

## 3. Methodological Foundations for Force-Field Discovery Without Force Labels

To search the solution space breadth-first and guard against pitfalls of naive Boltzmann inversion, our 7-track architecture draws on four distinct theoretical pillars:

1. **Many-Body Inverse Statistical Mechanics (Track B):** Iterative Boltzmann Inversion (IBI), Relative Entropy Minimization (REM), and direct 3D analytical potential inversion (Tersoff / Stillinger–Weber) remove the indirect lattice-network stiffness embedded in raw pair PMFs.
2. **Temperature-Free Mechanical & Continuum Inversion (Tracks C & D):**
   - *Athermal Force Balance ("Graphene-as-Dynamometer") & Yvon–Born–Green (YBG):* Broken hexagonal symmetry around Si defects lets known C–C bond + angular forces directly balance and measure $F_{\text{Si-C}}(r)$ in absolute $\text{eV/Å}$ without knowing $T_{\text{eff}}$.
   - *Eshelby / Kanzaki Elastic Dipole Inversion:* Far-field $1/r$ displacements $\mathbf{u}(\mathbf{r})$ of surrounding pristine C shells measure the defect elastic dipole tensor $P_{ij}$ in absolute $\text{eV}$ while bypassing PSF crowding right at the Si core.
3. **Score & Flow Matching Without Forces (Track E) — Köhler et al. (2023)** (*J. Chem. Theory Comput.*, `arXiv:2203.11167`) & **Arts et al. (2023)** (`arXiv:2302.00600`):
   - Denoising Score Matching (DSM) trains a conservative neural/descriptor potential $U_\theta(\mathbf{r})$ so $-\nabla_{\mathbf{r}} U_\theta$ matches the Stein score $\nabla_{\mathbf{r}} \log p_\sigma(\mathbf{r})$ of noise-perturbed coordinate snapshots — requiring zero precomputed force labels.
4. **Dynamical Langevin + Latent-3D Hierarchical Inference (Tracks F & G):**
   - Overdamped Langevin drift matching + Markov State Models (MSMs) separate continuous vibrational relaxation from rare beam-driven hopping/coordination switches across the 50 frames, while hierarchical latent-$z$ modeling explicitly deconvolves 3D $\text{Si-C}_3$ buckling from 2D STEM projection.

---

## 4. Verified Source URLs

### arXiv (`literature-search-arxiv`)
- `https://arxiv.org/abs/2002.05689` — Chakraborty et al. (2020), *J. Appl. Phys.* 127, 224301
- `https://arxiv.org/abs/2006.10267` — Kalinin, Dyck, Jesse, Ziatdinov (2021), *Sci. Adv.* 7, eabd5084
- `https://arxiv.org/abs/2203.11167` — Köhler et al. (2023), *J. Chem. Theory Comput.*
- `https://arxiv.org/abs/2302.00600` — Arts et al. (2023), *J. Chem. Theory Comput.*
- `https://arxiv.org/abs/1806.07475` — Vlcek et al. (2019), *ACS Nano*
- `https://arxiv.org/abs/1909.09244` — Vlcek et al. (2019)
- `https://arxiv.org/abs/2001.06854` — Valleti et al. (2020)

### OpenAlex / DOI (`literature-search-openalex`)
- `https://doi.org/10.1103/physrevb.71.035211` — Erhart & Albe (2005), *Phys. Rev. B* 71, 035211
- `https://doi.org/10.1103/physrevlett.109.206803` — Zhou et al. (2012), *Phys. Rev. Lett.* 109, 206803
- `https://doi.org/10.1021/nl304187e` — Ramasse et al. (2013), *Nano Lett.* 13, 4989
- `https://doi.org/10.1103/physrevlett.113.115501` — Susi et al. (2014), *Phys. Rev. Lett.* 113, 115501
- `https://doi.org/10.1063/5.0009413` — Chakraborty et al. (2020), *J. Appl. Phys.* 127, 224301
- `https://doi.org/10.1021/acs.jctc.3c00702` — Arts et al. (2023), *J. Chem. Theory Comput.*
