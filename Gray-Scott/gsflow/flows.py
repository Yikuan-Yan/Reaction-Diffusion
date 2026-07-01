"""Flow (advection) fields applied once per frame after the reaction-diffusion
substeps -- the operator-splitting half that studies how flow reshapes patterns.

Each flow is a callable ``flow(Z) -> Z_advected`` carrying its own grid geometry,
so swapping flows in an experiment is a one-line change.
"""

import numpy as np
from scipy.ndimage import map_coordinates


class ShearFlow:
    """Horizontal shear on a periodic grid, applied row-by-row as an integer
    ``np.roll`` plus fractional linear interpolation.

    profile='linear' -> u_x = gamma_dot * y      (simple shear)
    profile='sin'    -> u_x = gamma_dot * sin(pi*y)  (spatially varying shear)

    y runs over linspace(-1, 1, grid_size); dt_step is the advection time per
    frame (a clock independent of the reaction dt -- see CLAUDE.md).
    """

    def __init__(self, grid_size, gamma_dot, dt_step, profile="linear"):
        y = np.linspace(-1, 1, grid_size)
        if profile == "linear":
            shift_phys = gamma_dot * y * dt_step
        elif profile == "sin":
            shift_phys = gamma_dot * np.sin(np.pi * y) * dt_step
        else:
            raise ValueError(f"unknown shear profile: {profile!r}")
        # physical shift in [-1, 1] -> pixel shift
        self.shift_pix = shift_phys * (grid_size - 1) / 2
        self.grid_size = grid_size

    def __call__(self, Z):
        Z_new = np.empty_like(Z)
        for j in range(self.grid_size):
            s = self.shift_pix[j]
            i_int = int(np.floor(s))
            frac = s - i_int
            row_int = np.roll(Z[j], -i_int)
            row_next = np.roll(row_int, -1)
            Z_new[j] = (1 - frac) * row_int + frac * row_next
        return Z_new


class VortexFlow:
    """Free (irrotational) vortex v_theta = Gamma / (2*pi*r) about the grid
    center, applied as a semi-Lagrangian backtrace via ``map_coordinates``.

    Acts only inside a disk of radius ``radius_frac`` * (half grid); cells
    outside ``.mask`` are frozen. Expose ``.mask`` so the driver can restrict the
    reaction-diffusion update to the same disk.
    """

    def __init__(self, grid_size, Gamma, dt_step, radius_frac=0.95):
        self.grid_size = grid_size
        self.Gamma = Gamma
        self.dt_step = dt_step
        self.center = (grid_size - 1) / 2
        self.radius = self.center * radius_frac
        self.y_idx, self.x_idx = np.indices((grid_size, grid_size))
        dist = np.sqrt(
            (self.x_idx - self.center) ** 2 + (self.y_idx - self.center) ** 2
        )
        self.mask = dist <= self.radius

    def __call__(self, Z):
        x_c = self.x_idx - self.center
        y_c = self.y_idx - self.center
        r = np.sqrt(x_c**2 + y_c**2)
        theta = np.arctan2(y_c, x_c)
        r_safe = np.where(r < 1e-3, 1e-3, r)
        v_theta = self.Gamma / (2 * np.pi * r_safe)
        # backtrace displacement in pixels (tangential direction, reversed)
        dx = -v_theta * np.sin(theta) * self.dt_step * (self.grid_size - 1) / 2
        dy = v_theta * np.cos(theta) * self.dt_step * (self.grid_size - 1) / 2
        x_new = self.x_idx + dx
        y_new = self.y_idx + dy
        Z_new = map_coordinates(Z, [y_new, x_new], order=1, mode="nearest")
        Z_new[~self.mask] = Z[~self.mask]
        return Z_new
