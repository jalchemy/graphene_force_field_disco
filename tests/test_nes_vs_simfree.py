"""Gate 7 + Phase 9 validation tests for NES-DiffTRe vs. SimFree-Eq."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest

from gffd.compute import init_jax
from gffd.nes_difftre.benchmarks import evaluate_on_manybody_twin
from gffd.nes_difftre.prior_replay import (
    build_prior_replay_dataset,
    compute_property_retention_report,
)
from gffd.nes_difftre.residual_potential import ErhartAlbeResidualParams
from gffd.nes_difftre.subvolumes import (
    build_stem_subvolume_bank,
    generate_manybody_twin_dataset,
)
from gffd.nes_difftre.trainer_nes import NESConfig, train_nes_difftre
from gffd.nes_difftre.trainer_simfree import SimFreeConfig, train_simfree_eq


def test_simfree_and_nes_converge_on_manybody_twin():
    """Verify Gate 7: finite convergence, zero sim steps for SimFree-Eq, F_all < 0.42 eV/A, C2 <= 5%."""
    init_jax()
    twin = generate_manybody_twin_dataset(n_frames=50, seed=42)
    sv = build_stem_subvolume_bank(twin["train_frames"], scale_to_ea_lattice=False, seed=42)
    prior = build_prior_replay_dataset(mode="ea_native")
    ref_ret = compute_property_retention_report(ErhartAlbeResidualParams.zero(), include_ood1=True)

    # 1. Method B: SimFree-Eq (must perform strictly 0 MD/MC rollouts)
    sf = train_simfree_eq(sv, prior, SimFreeConfig(), train_frames=twin["train_frames"], ref_retention=ref_ret)
    assert sf["sim_steps_cum"] == 0
    assert all(row["sim_steps_cum"] == 0 for row in sf["history"])
    assert np.all(np.isfinite(sf["theta"]))
    assert all(np.isfinite(r["total_loss"]) and np.isfinite(r["grad_norm"]) for r in sf["history"])
    assert sf["retention_report"]["passes_5pct_gate"]
    sf_ev = evaluate_on_manybody_twin(sf["params"], twin, ref_retention=ref_ret, seed=42)
    assert sf_ev["force_rmse_all_eV_A"] < 0.42
    assert sf_ev["force_rmse_sic4_eV_A"] < 0.70

    # 2. Method A: NES-DiffTRe (BPTT K=5)
    nes = train_nes_difftre(sv, prior, NESConfig(), train_frames=twin["train_frames"], ref_retention=ref_ret)
    assert nes["sim_steps_cum"] > 0
    assert np.all(np.isfinite(nes["theta"]))
    assert all(np.isfinite(r["total_loss"]) and np.isfinite(r["grad_norm"]) for r in nes["history"])
    assert nes["retention_report"]["passes_5pct_gate"]
    nes_ev = evaluate_on_manybody_twin(nes["params"], twin, ref_retention=ref_ret, seed=42)
    assert nes_ev["force_rmse_all_eV_A"] < 0.42
    assert nes_ev["force_rmse_sic4_eV_A"] < 0.90

    # 3. Girsanov estimator smoke check (finite ESS/M in (0, 1])
    nes_g = train_nes_difftre(
        sv,
        prior,
        NESConfig(estimator_mode="girsanov_kstep", horizon_K=3, stage_a_steps=5, stage_b_steps=8),
        train_frames=twin["train_frames"],
        ref_retention=ref_ret,
    )
    ess_b = [r["ess_over_m"] for r in nes_g["history"] if r["stage"] == "B_girsanov"]
    assert len(ess_b) == 8
    assert all(0.0 < v <= 1.0 + 1e-9 for v in ess_b)


def test_nes_vs_simfree_dashboard_offline_valid():
    """Verify Phase 9 comparative HTML dashboard is zero-CDN self-contained with valid embedded JSON."""
    html_path = Path("results/phase6_compare/dashboard.html")
    if not html_path.exists():
        pytest.skip("Phase 9 dashboard not generated yet.")
    text = html_path.read_text(encoding="utf-8")
    assert "<!DOCTYPE html>" in text
    assert len(text) > 25000
    assert not re.search(r'<script[^>]+src=["\']https?://', text, re.IGNORECASE)
    assert not re.search(r'<link[^>]+href=["\']https?://', text, re.IGNORECASE)
    m = re.search(r"window\.DASHBOARD_DATA\s*=\s*(\{.*?\});\s*</script>", text, re.DOTALL)
    assert m is not None
    data = json.loads(m.group(1))
    assert "twin_summary" in data or "histories" in data
