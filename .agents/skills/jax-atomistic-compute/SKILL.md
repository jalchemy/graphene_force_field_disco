---
name: jax-atomistic-compute
description: >-
  JAX architecture, x64 precision, GPU/CPU initialization, differentiable potential
  API, and gradient/MD verification workflow for graphene force-field discovery.
  Use when writing JAX physics potentials, MD/MC simulators, score-matching models,
  or differentiable optimization scripts in src/gffd/.
---

# JAX Atomistic Compute Conventions

Use this guide when authoring or testing differentiable potentials, simulators, and optimization loops in `src/gffd/`.

## Initialization & Precision

1. Always call `gffd.compute.init_jax()` at script/module entrypoint before building JAX arrays:
   - Sets `jax_enable_x64 = True` (required for accurate finite differences, Hessian curvatures, and stiff covalent C–C bond forces).
   - Selects GPU (RTX 4070m) when CUDA runtime is healthy, and falls back cleanly to CPU without crashing when CUDA driver/runtime is unavailable.

## Differentiable Potential Contract

Every analytical or neural potential module in `src/gffd/` should expose pure JAX functions with signature:
- `energy_fn(positions: jax.Array, species: jax.Array, *params) -> jax.Array` returning scalar potential energy in $\text{eV}$ for `positions` of shape `(N, D)` in $\text{Å}$ (`D=2` or `3`).
- Derive forces strictly via automatic differentiation (`force_fn = jax.jit(jax.value_and_grad(energy_fn))` or `-jax.grad(energy_fn)`), never hand-coded force formulas in production optimization without an automated AD check.
- Use `jax.lax.scan` for Langevin MD / Metropolis MC rollouts so trajectories compile once and execute fast on GPU or 16-core CPU.

## Mandatory Verification Checks

1. **Finite-Difference Gradient Check**: Verify `max(|-grad(U) - F_fd|) < 1e-6` in `x64` for every new energy function.
2. **Symmetry Check**: Verify $E(R\mathbf{r} + \mathbf{t}) = E(\mathbf{r})$ ($E(2)/E(3)$ invariance) and $\mathbf{F}(R\mathbf{r} + \mathbf{t}) = R\mathbf{F}(\mathbf{r})$ (force equivariance).
3. **Stability Check**: Run short Langevin MD (`1000` steps) in `pytest` and verify zero `NaN`/`Inf` values and bounded energy.
