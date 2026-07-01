"""Gray-Scott stripes advected by spatially varying shear u_x = gamma_dot*sin(pi*y).

Was: test.py. Flow acts only for steps in (startflow, endflow) -- here a short
burst -- then the pattern relaxes. Run:  python run_sinusoidal_shear.py
"""

from gsflow import GrayScottParams, periodic_laplacian, init_stripes, ShearFlow, animate

GRID = 200
p = GrayScottParams(Du=0.16, Dv=0.08, F=0.06, k=0.0606, dt=1.0)
U, V = init_stripes(GRID, seed=0)
flow = ShearFlow(GRID, gamma_dot=2, dt_step=0.02, profile="sin")

animate(
    U,
    V,
    p,
    periodic_laplacian(p.dx),
    flow=flow,
    startflow=0,
    endflow=800,
    total_steps=60000,
    steps_per_frame=50,
    save_path="gray_scott_sin_shear.gif",
    dpi=150,
    show=True,
)
