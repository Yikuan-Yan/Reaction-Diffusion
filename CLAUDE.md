# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Scientific goal

Couple a **Gray–Scott reaction–diffusion (RD)** system to a **flow (advection) field** and study how the flow deforms the emergent chemical patterns (Turing-like stripes/spots). Each experiment starts from an ordered stripe pattern, lets RD develop it, then advects it with a prescribed velocity field (simple shear, spatially-varying shear, or a free vortex) to observe pattern reorganization. `Gray-Scott/Domain.py` is the analytical companion: it maps the Gray–Scott fixed points over the `(F, k)` parameter plane to locate the pattern-forming region.

## Layout

The physics lives in the `gsflow` package; each experiment is a thin `run_*.py` config script that imports it. **To change the model, edit `gsflow/` once — not every experiment.**

```
Gray-Scott/
  gsflow/
    core.py     # GrayScottParams, Laplacians, rd_substep, init conditions
    flows.py    # ShearFlow, VortexFlow  (callable flow(Z) -> advected Z)
    runner.py   # advance_frame / simulate (headless) / animate (GIF+display)
  run_baseline.py          run_shear.py            run_vortex.py
  run_grid_refinement.py   run_sinusoidal_shear.py run_flow_field_demo.py
  Domain.py                # standalone (F,k) fixed-point map — not part of gsflow
  tests/test_gsflow.py
```

## Environment & commands

No dependency manifest is committed. Runs on system Python (currently 3.13) with `numpy`, `scipy`, `matplotlib`. To recreate an isolated env, prefer `uv`:

```bash
uv venv && uv pip install numpy scipy matplotlib
```

Run experiments and tests **from inside `Gray-Scott/`** (so `import gsflow` resolves):

```bash
cd Gray-Scott
python run_shear.py            # RD + linear shear, saves a GIF and shows
python run_vortex.py           # RD + free vortex on a masked disk
python run_baseline.py         # RD only, no flow
python tests/test_gsflow.py    # regression + sanity checks (no pytest needed)
python Domain.py               # (F,k) fixed-point / stability scatter
```

**Headless (agent/CI):** the `run_*` scripts call `plt.show()`, which blocks without a display. Two options: set `MPLBACKEND=Agg` and rely on `save_path` for the GIF, or bypass the GUI entirely and call `gsflow.simulate(...)`, which runs the same split loop and returns the final `(U, V)` with no Matplotlib. `simulate` is also what the tests and any convergence study should use.

## Architecture

**One shared core, imported everywhere.** `gsflow/core.py` holds the model that used to be copy-pasted into every script:
- **Kinetics** (`rd_substep`, in place): `U += (Du·∇²U − U·V² + F(1−U))·dt`, `V += (Dv·∇²V + U·V² − (F+k)·V)·dt`, then `np.clip(U,V, 0, 1)`.
- **Laplacians** are *factories* returning a `lap(Z)` closure that bakes in `dx`: `periodic_laplacian(dx)` (5-point stencil via `np.roll`, periodic) and `masked_laplacian(mask, dx)` (sliced interior stencil zeroed outside a region, no wrap). Both divide by `dx²`, so `dx=1` reproduces the original no-`dx` scripts exactly.
- **Initial conditions:** `init_stripes` (ordered stripes + noise) and `init_square_seed` (classic central seed).

**Operator splitting is the central numerical strategy**, implemented once in `gsflow/runner.py::advance_frame`. Each frame runs `steps_per_frame` pure RD substeps, *then* applies exactly one advection step, gated by a `startflow < step < endflow` window. Reaction and advection march on **two independent clocks**: reaction uses `p.dt`, advection uses the flow's `dt_step`. Effective flow speed relative to reaction is set by their ratio times `steps_per_frame` — keep both time scales in mind when tuning.

**Flows are callables carrying their own geometry** (`gsflow/flows.py`), so swapping them is a one-line change in an experiment:
- `ShearFlow(grid, gamma_dot, dt_step, profile=...)`: row-wise `np.roll` + fractional linear interpolation on a periodic grid, pure NumPy. `profile="linear"` → `u_x=γ̇·y`; `profile="sin"` → `u_x=γ̇·sin(πy)`.
- `VortexFlow(grid, Gamma, dt_step, radius_frac=...)`: free vortex `v_θ=Γ/(2πr)` as a semi-Lagrangian backtrace via `scipy.ndimage.map_coordinates`. It owns the circular `.mask`; RD is restricted to the disk by passing `active=vf.mask` and `masked_laplacian(vf.mask)` — cells outside are frozen.

**Grid/step resolution.** `run_grid_refinement.py` sets `dx`/`dt` explicitly from `Fineness`/`CFL_coeff` for a refinement study; the other experiments keep `dx=1`, `dt=1`.

## Adding an experiment or a flow

- **New experiment:** copy a `run_*.py`, pick an initial condition + a flow + params, call `animate(...)` (or `simulate(...)` for headless). Nothing else to touch.
- **New flow field:** add a callable/class to `gsflow/flows.py` that takes `Z` and returns the advected array; if it acts on a subdomain, expose a `.mask` and pass `active=`/`masked_laplacian`.

## Conventions & gotchas

- **Verify equivalence before touching the core.** The refactor was proven bit-for-bit identical to the original scripts (seeded head-to-head, `max|Δ|=0`). If you change `core.py`/`flows.py`, re-run `tests/test_gsflow.py`; its determinism test pins seeded output.
- **`init_stripes` now seeds by default (`seed=0`)** for reproducibility — the original scripts left the noise unseeded. Pass `seed=None` to restore fully stochastic initial data.
- **Physical caveat on `clip`:** clamping `U`,`V` to `[0,1]` every substep hides explicit-scheme blow-up rather than preventing it. With `dt=1`, `dx=1`, `Du=0.16` the diffusion number is `0.16 ≤ 0.25`, marginally stable; re-check before raising `dt`/`Du` or coarsening the grid.
- **Generated GIFs are artifacts, not source.** Large demos (`gray_scott_shear.gif`, `gray_scott_vortex.gif`, >100 MB) are `.gitignore`d due to GitHub's file-size limit; only small/medium GIFs are committed. Don't commit newly rendered large GIFs.
