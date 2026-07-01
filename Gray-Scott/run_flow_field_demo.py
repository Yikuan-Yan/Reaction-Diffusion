"""Advection-only sanity demo: shear a static test field, no reaction-diffusion.

Was: FlowField.py. Useful for eyeballing the ShearFlow advection in isolation.
Run:  python run_flow_field_demo.py
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation

from gsflow import ShearFlow

N = 200
x = np.linspace(-1, 1, N)
X, Y = np.meshgrid(x, x)
Z = np.sin(3 * np.pi * X) * np.cos(3 * np.pi * Y)

flow = ShearFlow(N, gamma_dot=0.5, dt_step=0.02, profile="linear")

fig, ax = plt.subplots(figsize=(6, 6))
im = ax.imshow(Z, cmap="viridis", origin="lower", interpolation="bilinear")
ax.set_title("shear advection of a test field")
ax.axis("off")


def update(frame):
    global Z
    Z = flow(Z)
    im.set_data(Z)
    return (im,)


ani = animation.FuncAnimation(fig, update, frames=200, blit=True, interval=50)
plt.show()
