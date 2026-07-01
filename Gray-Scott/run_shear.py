"""Gray-Scott stripes advected by simple (linear) shear u_x = gamma_dot * y.

Was: GS with Flow Field.py / test2.py / test3.py. Set `endflow` to a finite step
to shear only during a window (e.g. endflow=800 for a brief burst); the default
shears for the whole run. Run:  python run_shear.py
"""

from gsflow import GrayScottParams, periodic_laplacian, init_stripes, ShearFlow, animate

GRID = 200
p = GrayScottParams(Du=0.16, Dv=0.08, F=0.06, k=0.0606, dt=1.0)
U, V = init_stripes(GRID, seed=0)
flow = ShearFlow(GRID, gamma_dot=2, dt_step=0.02, profile="linear")

animate(
    U,
    V,
    p,
    periodic_laplacian(p.dx),
    flow=flow,
    startflow=0,
    endflow=float("inf"),
    total_steps=20000,
    steps_per_frame=50,
    save_path="gray_scott_shear.gif",
    dpi=150,
    show=True,
)
