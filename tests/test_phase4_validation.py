"""Unit and physics tests for Erhart-Albe Tersoff benchmark and Phase 4 validation/OOD suite."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from gffd.compute import init_jax
from gffd.digital_twin import DigitalTwinParams
from gffd.tersoff_ea import (
    build_sic3_and_sic4_patch,
    compute_erhart_albe_energy,
    compute_erhart_albe_sic_curves,
    relax_erhart_albe,
)
from gffd.validation import (
    make_candidate_params,
    run_pillar4_ood_generalization,
)


def test_erhart_albe_energy_autograd_matches_finite_difference():
    init_jax()
    patch = build_sic3_and_sic4_patch(a_cc=1.468)
    pos = jnp.asarray(patch["pos0"][:18], dtype=jnp.float64)
    sp = jnp.asarray(patch["species"][:18], dtype=jnp.int32)

    e0, g = jax.value_and_grad(compute_erhart_albe_energy)(pos, sp)
    assert np.isfinite(float(e0))
    assert float(e0) < 0.0

    eps = 1e-5
    p_plus = np.asarray(pos).copy()
    p_plus[0, 0] += eps
    p_minus = np.asarray(pos).copy()
    p_minus[0, 0] -= eps
    fd = (
        float(compute_erhart_albe_energy(jnp.asarray(p_plus), sp))
        - float(compute_erhart_albe_energy(jnp.asarray(p_minus), sp))
    ) / (2.0 * eps)
    assert np.isclose(float(g[0, 0]), fd, rtol=1e-5, atol=1e-5)


def test_erhart_albe_graphene_and_sic3_buckling():
    ea = compute_erhart_albe_sic_curves()
    assert 1.38 < ea["r0_cc_A"] < 1.50
    assert 1.70 < ea["r0_sic3_3d_A"] < 1.84
    assert ea["z_sic3_A"] > 0.25
    assert ea["de_effective_eV"] > 2.5
    assert np.all(np.isfinite(ea["u_sic_eV"]))
    assert np.all(np.isfinite(ea["f_sic_eV_A"]))


def test_erhart_albe_relaxation_lowers_energy():
    patch = build_sic3_and_sic4_patch(a_cc=1.468)
    sp = patch["species"]
    pos0 = patch["pos0"]
    e_init = float(compute_erhart_albe_energy(jnp.asarray(pos0), jnp.asarray(sp)))
    pos_rel, _ = relax_erhart_albe(pos0, sp, patch["is_pinned"], n_steps=120)
    e_fin = float(compute_erhart_albe_energy(jnp.asarray(pos_rel), jnp.asarray(sp)))
    assert e_fin <= e_init


def test_phase4_ood_suite_runs_cleanly_with_umbrella_symmetry():
    rec_3d = {
        "track_id": "consensus_3d",
        "variant": "consensus_v3",
        "is_3d_deprojected": True,
        "r0_sic_A": 1.73,
        "k_sic_eV_A2": 18.5,
        "de_sic_eV": 3.45,
        "buckling_z_A": 0.65,
    }
    cand = make_candidate_params(rec_3d, label="consensus_v3")
    assert isinstance(cand["params"], DigitalTwinParams)

    ood = run_pillar4_ood_generalization([cand])
    # OOD 1: Tensile peak force positive
    t1 = next(r for r in ood["ood1_tensile"]["summary"] if r["model"] == "consensus_v3")
    assert t1["peak_tensile_force_eV_A"] > 0.5
    # OOD 2: High temperature stays finite
    t2 = next(r for r in ood["ood2_high_temp"]["rows"] if r["model"] == "consensus_v3")
    assert t2["all_intact"] is True
    # OOD 3: Si-C4 planar, Si-C2 shorter or finite, Si-Si dimer larger than Si-C
    d_row = next(r for r in ood["ood3_defects"]["rows"] if r["model"] == "consensus_v3")
    assert d_row["sic4_z_A"] < 0.08
    assert d_row["sisi_dimer_r_A"] > d_row["sic2_r_A"]
    # OOD 4: Symmetric umbrella double-well E(+z) == E(-z) and positive barrier
    umb = next(r for r in ood["ood4_umbrella"]["summary"] if r["model"] == "consensus_v3")
    assert umb["symmetry_max_diff_eV"] < 1e-4
    assert umb["barrier_eV"] > 0.02
