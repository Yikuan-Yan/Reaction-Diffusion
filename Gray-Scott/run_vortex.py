"""Gray-Scott on a disk, stirred by a free vortex v_theta = Gamma/(2*pi*r).

Was: test4.py. Reaction-diffusion and advection act only inside the vortex's
disk (`vf.mask`); the exterior is frozen. Flow starts at step `startflow` so a
pattern forms first, then gets wound up. Run:  python run_vortex.py
"""

from gsflow import GrayScottParams, masked_laplacian, init_stripes, VortexFlow, animate

GRID = 200
TOTAL = 30000
p = GrayScottParams(Du=0.16, Dv=0.08, F=0.06, k=0.0606, dt=1.0)
U, V = init_stripes(GRID, seed=0)
vf = VortexFlow(GRID, Gamma=100.0, dt_step=0.02, radius_frac=0.95)

animate(
    U,
    V,
    p,
    masked_laplacian(vf.mask),
    flow=vf,
    active=vf.mask,
    startflow=800,
    endflow=TOTAL,
    total_steps=TOTAL,
    steps_per_frame=50,
    save_path="gray_scott_vortex.gif",
    dpi=150,
    show=True,
)
