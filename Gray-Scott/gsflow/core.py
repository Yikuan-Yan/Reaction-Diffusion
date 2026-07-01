"""Gray-Scott reaction-diffusion core.

One place for the model that every experiment shared by copy-paste before:
parameters, the Laplacian stencils, a single explicit substep, and the two
initial-condition generators.

Kinetics (U + 2V -> 3V, V -> P):
    dU/dt = Du * lap(U) - U*V^2 + F*(1 - U)
    dV/dt = Dv * lap(V) + U*V^2 - (F + k)*V
integrated with forward-Euler and clipped to [0, 1] each step.
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class GrayScottParams:
    """Model + discretization constants. dx defaults to 1 (the implicit grid of
    the original scripts); set dx/dt explicitly for a resolution study."""

    Du: float = 0.16
    Dv: float = 0.08
    F: float = 0.06
    k: float = 0.0606
    dt: float = 1.0
    dx: float = 1.0


def periodic_laplacian(dx=1.0):
    """5-point Laplacian with periodic boundaries. Returns a callable ``lap(Z)``.

    Identical values to the original modular-index stencil (np.roll only moves
    elements, it does not change them); dividing by dx*dx=1 is exact, so this
    also reproduces the no-dx scripts bit-for-bit.
    """
    d2 = dx * dx

    def lap(Z):
        return (
            np.roll(Z, 1, 0)
            + np.roll(Z, -1, 0)
            + np.roll(Z, 1, 1)
            + np.roll(Z, -1, 1)
            - 4.0 * Z
        ) / d2

    return lap


def masked_laplacian(mask, dx=1.0):
    """5-point Laplacian on the interior only, zeroed outside ``mask`` (no wrap).

    Reproduces the sliced-interior stencil used by the vortex experiment: the
    one-pixel border and everything outside the disk get a zero Laplacian.
    """
    d2 = dx * dx

    def lap(Z):
        out = np.zeros_like(Z)
        out[1:-1, 1:-1] = (
            Z[:-2, 1:-1]
            + Z[2:, 1:-1]
            + Z[1:-1, :-2]
            + Z[1:-1, 2:]
            - 4.0 * Z[1:-1, 1:-1]
        )
        out *= mask
        return out / d2

    return lap


def rd_substep(U, V, p, lap, active=None):
    """One explicit Gray-Scott step, updating U and V in place.

    ``lap`` is a Laplacian callable (periodic or masked). If ``active`` (a
    boolean mask) is given, only those cells react/diffuse -- used to freeze the
    region outside a masked domain, matching the vortex experiment.
    """
    Lu = lap(U)
    Lv = lap(V)
    UV2 = U * V * V
    dU = (p.Du * Lu - UV2 + p.F * (1.0 - U)) * p.dt
    dV = (p.Dv * Lv + UV2 - (p.F + p.k) * V) * p.dt
    if active is None:
        U += dU
        V += dV
    else:
        U[active] += dU[active]
        V[active] += dV[active]
    np.clip(U, 0.0, 1.0, out=U)
    np.clip(V, 0.0, 1.0, out=V)


def init_stripes(size, stripe_freq=6, noise_amp=0.02, seed=0):
    """U = 1 everywhere; V = ordered sinusoidal stripes + uniform noise.

    ``seed`` fixes the noise for reproducibility (the original scripts left it
    unseeded); pass ``seed=None`` to restore fully stochastic initial data.
    """
    if seed is not None:
        np.random.seed(seed)
    U = np.ones((size, size))
    x_lin = np.linspace(0, 2 * np.pi, size)
    X_tile = np.tile(x_lin, (size, 1))
    V = 0.25 * (1 + 0.5 * np.sin(stripe_freq * X_tile))
    V += noise_amp * (np.random.rand(size, size) - 0.5)
    return U, V


def init_square_seed(size, r=20, u_bg=1.0, u_seed=0.5, v_seed=0.25):
    """U = 1 with a central square of low U / high V -- the classic GS seed."""
    U = np.full((size, size), u_bg)
    V = np.zeros((size, size))
    c = size // 2
    U[c - r : c + r, c - r : c + r] = u_seed
    V[c - r : c + r, c - r : c + r] = v_seed
    return U, V
