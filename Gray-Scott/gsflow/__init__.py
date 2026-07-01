"""gsflow -- Gray-Scott reaction-diffusion coupled to a flow field.

Shared core so a change to the model or the driver touches one place, not six
scripts. Experiments live in the ``run_*.py`` files at the package root.
"""

from .core import (
    GrayScottParams,
    periodic_laplacian,
    masked_laplacian,
    rd_substep,
    init_stripes,
    init_square_seed,
)
from .flows import ShearFlow, VortexFlow
from .runner import advance_frame, simulate, animate

__all__ = [
    "GrayScottParams",
    "periodic_laplacian",
    "masked_laplacian",
    "rd_substep",
    "init_stripes",
    "init_square_seed",
    "ShearFlow",
    "VortexFlow",
    "advance_frame",
    "simulate",
    "animate",
]
