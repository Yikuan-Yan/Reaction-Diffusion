"""Baseline Gray-Scott, no flow -- central square seed, single U panel.

Was: Gray-Scott1.py. Run:  python run_baseline.py
"""

from gsflow import GrayScottParams, periodic_laplacian, init_square_seed, animate

p = GrayScottParams(Du=0.16, Dv=0.08, F=0.060, k=0.062, dt=1.0)
U, V = init_square_seed(200, r=20)

animate(
    U,
    V,
    p,
    periodic_laplacian(p.dx),
    panels=("U",),
    vmin=None,
    title="",
    total_steps=20000,
    steps_per_frame=50,
    show=True,
)
