"""Tests for JAX initialization and unit constants."""

from gffd.compute import EV_PER_A2_TO_NM, EV_PER_A_TO_NN, GRAPHENE_CC_A, init_jax


def test_init_jax_enables_x64():
    info = init_jax()
    assert info["x64_enabled"] is True
    assert info["backend"] in {"cpu", "gpu"}
    assert len(info["devices"]) >= 1


def test_physical_constants():
    assert abs(GRAPHENE_CC_A - 1.42) < 1e-6
    assert abs(EV_PER_A_TO_NN - 1.602176634) < 1e-9
    assert abs(EV_PER_A2_TO_NM - 16.02176634) < 1e-8
