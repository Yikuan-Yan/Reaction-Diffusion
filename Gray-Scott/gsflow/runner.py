"""Operator-splitting driver shared by every experiment.

Per frame: run ``steps_per_frame`` reaction-diffusion substeps, then (if the
frame's step count falls in the (startflow, endflow) window) apply one advection
step. ``simulate`` is the headless path (used by tests); ``animate`` is the same
loop wrapped in a Matplotlib animation.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

from .core import rd_substep


def advance_frame(
    U,
    V,
    p,
    lap,
    frame,
    *,
    flow=None,
    active=None,
    startflow=0,
    endflow=float("inf"),
    steps_per_frame=50,
):
    """Advance one animation frame. Returns (U, V); after a flow step these are
    new arrays, so callers must rebind."""
    for _ in range(steps_per_frame):
        rd_substep(U, V, p, lap, active=active)
    t = frame * steps_per_frame
    if flow is not None and startflow < t < endflow:
        U = flow(U)
        V = flow(V)
    return U, V


def simulate(
    U,
    V,
    p,
    lap,
    *,
    flow=None,
    active=None,
    startflow=0,
    endflow=float("inf"),
    total_steps=20000,
    steps_per_frame=50,
):
    """Run the whole schedule headlessly and return the final (U, V)."""
    for frame in range(total_steps // steps_per_frame):
        U, V = advance_frame(
            U,
            V,
            p,
            lap,
            frame,
            flow=flow,
            active=active,
            startflow=startflow,
            endflow=endflow,
            steps_per_frame=steps_per_frame,
        )
    return U, V


def animate(
    U,
    V,
    p,
    lap,
    *,
    flow=None,
    active=None,
    startflow=0,
    endflow=float("inf"),
    total_steps=20000,
    steps_per_frame=50,
    panels=("U", "V"),
    vmin=0.0,
    vmax=1.0,
    cmap="inferno",
    interval=50,
    title="Gray-Scott",
    save_path=None,
    fps=20,
    dpi=None,
    show=True,
):
    """Animate the split RD + flow loop. Optionally save a GIF and/or show.

    ``panels`` selects which fields to draw ("U", "V"). ``vmin=None`` autoscales
    the color range instead of fixing it to [0, 1].
    """
    state = {"U": U, "V": V}
    n = len(panels)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 6))
    axes = np.atleast_1d(axes)
    ims = {}
    for ax, name in zip(axes, panels):
        kw = dict(cmap=cmap, interpolation="bilinear")
        if vmin is not None:
            kw.update(vmin=vmin, vmax=vmax)
        ims[name] = ax.imshow(state[name], **kw)
        ax.set_title(f"{name} concentration")
        ax.axis("off")

    def update(frame):
        U, V = advance_frame(
            state["U"],
            state["V"],
            p,
            lap,
            frame,
            flow=flow,
            active=active,
            startflow=startflow,
            endflow=endflow,
            steps_per_frame=steps_per_frame,
        )
        state["U"], state["V"] = U, V
        for name in panels:
            ims[name].set_data(state[name])
        t = frame * steps_per_frame
        fig.suptitle(f"{title} | Step {t}" if title else f"Step {t}")
        return tuple(ims.values())

    frames = total_steps // steps_per_frame
    anim = FuncAnimation(
        fig, update, frames=frames, interval=interval, blit=False, repeat=False
    )
    if save_path:
        anim.save(save_path, writer=PillowWriter(fps=fps), dpi=dpi)
    if show:
        plt.show()
    return anim
