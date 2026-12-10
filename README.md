# Reaction–Diffusion Patterns Coupled to Flow

Exploratory 2D numerical simulations coupling the **Gray–Scott reaction–diffusion (RD)** system to imposed velocity fields—simple linear shear, spatially varying sinusoidal shear, and a free vortex—to observe how advection deforms, reorients, or suppresses emergent stripe patterns.

---

## Model

The chemical concentrations $U(x,y,t)$ and $V(x,y,t)$ evolve according to the Gray–Scott equations:

$$
\frac{\partial U}{\partial t} = D_u \nabla^2 U - U V^2 + F(1 - U), \qquad
\frac{\partial V}{\partial t} = D_v \nabla^2 V + U V^2 - (F + k) V,
$$

integrated in `Gray-Scott/gsflow/core.py` with a 5-point finite-difference Laplacian and explicit forward-Euler substeps (default parameters in flow runs: $D_u = 0.16$, $D_v = 0.08$, $F = 0.06$, $k = 0.0606$, $\Delta t = 1$, $200 \times 200$ grid).

Flow coupling uses operator splitting (`Gray-Scott/gsflow/runner.py`): each frame advances `steps_per_frame` pure RD substeps (default `50`), followed by a single advection step during the active flow window `startflow < step < endflow`:

- **Linear shear** (`ShearFlow(..., profile="linear")`): $u_x(y) = \dot{\gamma}\, y$ on a periodic grid (row-wise `np.roll` + fractional linear interpolation).
- **Sinusoidal shear** (`ShearFlow(..., profile="sin")`): $u_x(y) = \dot{\gamma}\sin(\pi y)$ on a periodic grid.
- **Free vortex** (`VortexFlow`): $v_\theta(r) = \Gamma / (2\pi r)$ inside a circular disk mask (semi-Lagrangian backtrace via `scipy.ndimage.map_coordinates`; cells outside the disk are frozen).

---

## Example Simulations

Each flow run starts from vertical sinusoidal stripes with small uniform noise (`init_stripes`). Below are lightweight compressed previews (`docs/previews/`) generated from full-resolution simulation runs:

### 1. Continuous Linear Shear — Stripe Reorientation (`run_shear.py`)
Vertical stripes tilt under steady shear, break up, and reorganize into horizontal stripes aligned with the flow direction.

![Continuous linear shear reorientation](docs/previews/linear_shear_alignment.gif)

### 2. Brief Sinusoidal Shear + Relaxation (`run_sinusoidal_shear.py`)
A short sinusoidal shear pulse ($0 < \text{step} < 800$) bends vertical stripes into smooth S-curves; during subsequent pure-RD relaxation (to $60{,}000$ steps), the curved stripes undergo zigzag modulation and settle into piecewise-straight chevron domain walls.

![Sinusoidal shear pulse and chevron relaxation](docs/previews/sinusoidal_shear_relaxation.gif)

### 3. Free Vortex on a Disk (`run_vortex.py`)
Stripes develop inside the circular disk before the vortex turns on at step $800$, winding the pattern into concentric arcs before erasing the interior structure.

![Free vortex winding on a circular disk](docs/previews/vortex_disk.gif)

### 4. Linear Shear Extinction (early parameter run, `gray_scott_shear1.gif`)
Under stronger effective shear / different kinetics, tilted stripes break into isolated spots and wash out into a homogeneous state.

![Linear shear extinction](docs/previews/linear_shear_extinction.gif)

---

## Repository Layout

```text
Reaction-Diffusion/
├── README.md
├── requirements.txt
├── docs/previews/                 # Compressed GIF previews displayed above
├── gray_scott_shear1.gif          # Full-res archive: linear shear extinction (400 frames)
├── gray_scott_shear2.gif          # Full-res archive: short linear shear, tilted stripes (60 frames)
├── gray_scott_shear3.gif          # Full-res archive: sinusoidal shear + relaxation (1200 frames)
└── Gray-Scott/
    ├── gsflow/
    │   ├── core.py                # GrayScottParams, periodic/masked Laplacians, rd_substep, initial conditions
    │   ├── flows.py               # ShearFlow, VortexFlow callables
    │   └── runner.py              # Operator-splitting loop: advance_frame, simulate (headless), animate
    ├── run_baseline.py            # Pure Gray–Scott from a central square seed
    ├── run_grid_refinement.py     # Explicit (dx, dt) scaling via Fineness and CFL_coeff
    ├── run_shear.py               # RD + continuous linear shear
    ├── run_sinusoidal_shear.py    # RD + sinusoidal shear pulse and long relaxation
    ├── run_vortex.py              # RD + free vortex on a masked circular disk
    ├── run_flow_field_demo.py     # Advection-only sanity check on a static test field
    ├── Domain.py                  # Standalone (F, k) homogeneous fixed-point scan
    └── tests/test_gsflow.py       # Determinism, boundedness, Laplacian, and flow sanity tests
```

---

## Quick Start

Install dependencies (Python 3.10+):

```bash
pip install -r requirements.txt
# or with uv:
# uv venv && uv pip install -r requirements.txt
```

Run experiments and tests from inside `Gray-Scott/`:

```bash
cd Gray-Scott
python tests/test_gsflow.py        # regression and sanity checks
python run_shear.py                # RD + linear shear
python run_sinusoidal_shear.py     # RD + sinusoidal shear pulse
python run_vortex.py               # RD + free vortex
python run_baseline.py             # pure RD baseline
python Domain.py                   # (F, k) fixed-point scan
```

For headless execution without Matplotlib windows, import `gsflow.simulate(...)` directly or run with `MPLBACKEND=Agg`.
