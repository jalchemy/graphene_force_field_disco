# Graphene Force-Field Discovery (`gffd`) — Repository Rules

## Session Continuity & Handoff
- At the start of any new session, read `tasks.md`, `README.md`, and run `git log -n 5 --oneline` to orient yourself on completed phases, current metrics, and exact next actions.
- Update `tasks.md` at the completion of every milestone or phase.

## Repository & Environment Discipline
- **Never modify `project_info/`**: treat `project_info/` and its `.npy` files as strictly read-only inputs.
- Always run Python, scripts, and tests through `uv run ...` so the project `.venv` (JAX, Optax, Equinox, SciPy, ASE, pytest) is used consistently.
- Run `uv run pytest` and ensure all tests pass before committing any phase or method change.

## Physics, Calibration & Compute Conventions
- **Never use the naive `16 nm / 512 px = 0.3125 Å/px` scale**: empirical pristine graphene C–C peaks sit at `9.008 px`, `15.580 px` ($\sqrt{3}$), and `18.028 px` ($2\times$), calibrating the true scale to `~0.1576 Å/px` (`~8.07 nm` FOV) plus a ~1.2% affine scan distortion correction.
- **Physical units**: report distances in $\text{Å}$, energies in $\text{eV}$, forces in $\text{eV/Å}$ (and/or $\text{nN}$, using `1 eV/Å = 1.602176634 nN`), and spring constants in $\text{eV/Å}^2$ (and/or $\text{N/m}$, `1 eV/Å^2 = 16.02176634 N/m`).
- **3D vs 2D distinction**: $\text{Si-C}_3$ substitutional sites buckle out of plane ($\sim 0.5\text{--}0.65\,\text{Å}$), shortening 2D projected Si–C bonds relative to 3D bond lengths, whereas $\text{Si-C}_4$ is planar. Always state whether reported curves/bond lengths are 2D-projected or 3D-deprojected.
- **JAX precision**: always initialize JAX via `gffd.compute.init_jax()` (enables `jax_enable_x64=True` and handles GPU-to-CPU fallback cleanly).
