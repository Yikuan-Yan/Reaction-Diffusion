"""Gray-Scott with explicit dx/dt from a CFL target -- grid-refinement study.

Was: Gray-Scott2.py. dx, dt are derived from `Fineness` and `CFL_coeff` so the
explicit scheme stays stable as the grid is refined (Laplacian carries 1/dx^2).
Run:  python run_grid_refinement.py
"""

from gsflow import GrayScottParams, periodic_laplacian, init_stripes, animate

Fineness = 0.5
CFL_coeff = 0.64
Du = 0.16
dx = 4 * Du / CFL_coeff * Fineness
dt = 4 * Du / CFL_coeff * Fineness**2

p = GrayScottParams(Du=Du, Dv=0.08, F=0.060, k=0.062, dt=dt, dx=dx)
U, V = init_stripes(200, seed=0)

animate(
    U, V, p, periodic_laplacian(p.dx), total_steps=20000, steps_per_frame=50, show=True
)
