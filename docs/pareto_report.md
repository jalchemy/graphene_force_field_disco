# Pareto Report — Best Model for Si-Doped Graphene Force-Field Discovery (`gffd`)

*Performance vs. compute cost, with the testing history that led here. All numbers come from files in `results/` (cited inline). Distances are in Å, energies in eV, forces in eV/Å.*

## 1. Verdict

**Track D `v4` (`track_D_v4` / `track_D_v4_tfree`) is the best overall model on the Pareto front.** It is a many-body bond-order Eshelby/Kanzaki engine (`src/gffd/methods/eshelby_bondorder.py`). It runs in about 0.4–0.8 s on one CPU core and streams at about 38 ms per frame.

| Property | Track D `v4` | Compared with |
|---|---|---|
| Digital-Twin force RMSE | **0.257** (`v4`), 0.341 (`v4_tfree`) | `consensus_v3` 0.726, `track_D_v3` 0.727 |
| Real-STEM Si–C₃ `r0` / `z_Si` | 1.766 / 0.602 Å (both inside DFT windows) | `consensus_v3` 1.724 / 0.677 |
| Real-STEM `k` / `De` | 12.88 eV/Å² / 3.55 eV | `consensus_v3` 21.66 / 3.64 |
| Held-out forward-MD `W1` (frames 35–49) | **0.0820** (`v4`), **0.0795** (`v4_tfree`) | `consensus_v3` 0.1058, `track_D_v3` 0.0914 |
| Umbrella barrier (Erhart–Albe 0.62 eV) | 1.10 eV | `track_D_v3` 1.82, `consensus_v3` 1.33 |
| Runtime | **0.42–0.79 s** | `consensus_v3` 16.9–38.6 s, Track B 13–17 s, Track C 20.5 s |

`v4_tfree` uses no effective temperature (zero k_BT_eff) anywhere. It agrees with `v4` to within 0.004 Å on `r0` and 0.11 eV/Å² on `k`, so the result does not depend on the uncertain beam temperature.

## 2. Pareto frontier

Runtime is the self runtime on real STEM, except `consensus_v3`, which is cumulative. Accuracy is the Twin force RMSE, or the held-out `W1` where marked.

| Model | Cost (s) | Accuracy | On the front? |
|---|---|---|---|
| Track A `v3` (2D) | 1.3 | `W1` 0.0657; fails DFT `r0` and `k`; umbrella barrier collapses to 0.047 eV | Cheap but physically wrong. Dominated by `v4` on physics. |
| Track D `v3` | 0.4 | F_RMSE 0.727, `W1` 0.0914 | Dominated by `v4` (about 0.2 s more for about 3× lower F_RMSE). |
| **Track D `v4` / `v4_tfree`** | **0.4–0.8** | **F_RMSE 0.257 / 0.341, `W1` 0.082 / 0.0795** | **Yes — knee of the front.** |
| Track B `v3` | 13–17 | F_RMSE 3.07 (Twin), `W1` 0.1185 | Dominated. |
| Track C `v3` | 20.5 | `W1` 0.1466 | Dominated. |
| `consensus_v3` | 16.9 / 38.6 | F_RMSE 0.726, `W1` 0.1058 | Dominated: about 65× slower and less accurate than `v4`. |
| `SimFree-Eq` (Phase 6, residual on Erhart–Albe) | 12–17 | F_RMSE 0.377 on the many-body twin (Erhart–Albe baseline 0.549) | Best in its own family (see §4). |
| `NES-DiffTRe` (Phase 6) | 39–56 | F_RMSE 0.398 on the many-body twin | Dominated by `SimFree-Eq`. |

> [!NOTE]
> The Phase 6 numbers come from a different, harder hidden-truth many-body twin (175 atoms, Erhart–Albe truth with divacancy ring coupling). They are **not** on the same scale as the Phase 3–5 twin numbers. Within each benchmark the ranking is clear, but there is no cross-benchmark ranking. Phase 8, the real-STEM head-to-head of the Phase 6 methods against Track D `v4`, has **not been run**.

## 3. How we got here

| Phase | Work | Key finding |
|---|---|---|
| 1 | Audit and calibration. Scale is 0.15695 Å/px, not the nominal 0.3125. Scan anisotropy cut from 1.905% to 0.037%. Motif census and a 3D Digital Twin. | Si–C₃ buckles (z ≈ 0.5–0.8 Å), so the 2D bond (1.597 Å) is shorter than the 3D bond (about 1.75). |
| 2 | Seven paradigms (Tracks A–G) benchmarked on the Twin and on real STEM. | Temperature-free Track D recovers stiffness best (5.5% error). 2D-only methods are biased. |
| 3 | `v2` and `v3` refinements of every track, plus the 3D Consensus. | `consensus_v3` is best on Twin force RMSE (0.726) but costs 17–39 s. `track_D_v3` matches it in 0.4 s. |
| 4 | Four-pillar validation (Twin ablation, held-out MD, Erhart–Albe plus DFT brackets, four OOD tests). | 3D models pass all DFT brackets; the 2D Track A fails `r0` and `k` and collapses on Si–C₂ and the umbrella test. |
| 5 | Track D `v4`: bond-order, 3-body angular term, exact 3D force projection, zero-T ablation. | About 3× lower Twin force RMSE than `v3`. Best held-out `W1`. Runs in under 1 s. |
| 6–7 | Residual Δ-learning on Erhart–Albe (`C1`), prior replay (`C2`), 3D-lifted subvolumes (`C3`). Two trainers: `NES-DiffTRe` (in-loop simulation) and `SimFree-Eq` (none). | See §4. |

Tuning log (`results/phase6_compare/tuning_log.json`): the first Phase 6 round had `SimFree` at 1.55 and NES at 0.96 eV/Å force RMSE. Two bugs were found and fixed. One was 2nd-shell carbon leakage plus rim tension in the cutouts. The other was a false k₄ ceiling that fired at the Erhart–Albe value. After the fixes the RMSEs dropped to 0.377 (`SimFree-Eq`) and 0.398 (`NES-DiffTRe`).

## 4. Phase 6–7 head-to-head (hidden-truth many-body twin)

Source: `results/phase6_compare/twin_ablations_summary.json`.

| Run | Wall (s) | MD steps | Force RMSE all | Si–C₄ | `W1` c3 / c4 | C₂ drift |
|---|---|---|---|---|---|---|
| Erhart–Albe (no training) | 0 | 0 | 0.549 | 1.485 | 0.059 / 0.058 | 0% |
| `NES-DiffTRe` K=5 | 55.8 | 11,880 | 0.398 | 0.800 | 0.056 / 0.042 | 0.38% |
| `SimFree-Eq` | 16.7 | **0** | **0.377** | **0.535** | **0.037 / 0.014** | 0.61% |
| `SimFree-Eq` temperature-free | **12.1** | **0** | 0.377 | 0.535 | 0.037 / 0.014 | 0.61% |

- `SimFree-Eq` is better on force RMSE, `W1`, and the Si–C₄ ring, and about 3.3–4.6× faster, with zero in-loop simulation. The temperature-free variant gives identical accuracy, so the in-loop thermostat is unnecessary here.
- NES horizon sweep:

  | K | Force RMSE | Wall (s) |
  |---|---|---|
  | 1 | 0.515 | 22.6 |
  | 3 | 0.434 | 54.5 |
  | 5 | 0.398 | 55.8 |
  | 10 | 0.321 | 44.4 |

  Longer horizons help, but cost grows with MD steps. The Girsanov estimator gives 0.454 with 1,260 steps (ESS/M 0.94).
- SimFree ablations: removing YBG/virial doubles the error to 0.700, so it is essential. Removing the contrastive bank gives 0.440, so it helps. Removing the Eshelby term **improves** force RMSE to 0.314, so that term is currently a net negative. Removing `C2` changed nothing on this twin; the prior was not stressed.
- NES ablations: removing `C8` gives 0.287 in 26 s, better than full NES. Removing `C3` is worst at 0.599. `C6` has no effect.
- Sanitization (`C3`): 203 subvolumes, 0.0% motif drift, maximum xy shift 0.04 Å, and core F_max reduced from 79.8 to 38.6 eV/Å.

## 5. Caveats and open items

1. **Gate 7 was not met.** The target of Twin force RMSE below 0.25 eV/Å was not reached (best 0.377 / 0.398, or 0.287–0.314 in the untuned ablations). The Phase 6 methods do not yet beat Track D `v4`'s 0.257 on its own twin. `v4` would dominate `SimFree-Eq` on cost if that held on the same benchmark, but this has not been tested.
2. **Phase 8 (real-STEM benchmark) and Phase 9 (figures and dashboard) are not done.** `scripts/07_nes_vs_simfree_real_stem.py` and `src/gffd/plotting_nes_vs_simfree.py` exist but are untested, and no real-STEM Phase 6 results exist.
3. Si–C₃ umbrella barrier (1.10 eV) is still about 1.8× the Erhart–Albe value. Si–C₄ host-ring C–C softening is only addressed in Phase 6.
4. `r0` and `z` come from 3D deprojection and are model-dependent. The 2D projected Si–C₃ median is 1.598 Å.
5. All runs are CPU-only JAX (the GPU driver was unavailable), so absolute times will improve on GPU. The ranking should not change.

## 6. Recommendation

- **Deploy Track D `v4_tfree`** (no assumed temperature, 0.7 s, best held-out `W1`). Use `v4` if a tighter Twin force RMSE matters more.
- To keep improving, build on `SimFree-Eq` rather than `NES-DiffTRe`. Re-tune its Eshelby weight, run Phase 8 on real STEM, and compare against `v4` on a common benchmark.
- Reproduce with:
  - `uv run python scripts/05_track_d_v4_and_viz.py` for Track D `v4`.
  - `uv run python scripts/06_nes_vs_simfree_twin_ablations.py` for the Phase 6 twin study.
