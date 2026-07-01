"""Regression + sanity checks for gsflow. No pytest needed:

    python tests/test_gsflow.py

Guards the invariants that matter for this code: determinism under a seed,
no NaN/Inf, values stay in [0, 1], analytic Laplacian identities, and that a
flow leaves a spatially uniform field unchanged.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gsflow import (
    GrayScottParams,
    periodic_laplacian,
    masked_laplacian,
    init_stripes,
    ShearFlow,
    VortexFlow,
    simulate,
)

N = 64
SPF = 25


def test_laplacian_of_constant_is_zero():
    lap = periodic_laplacian(dx=0.7)
    Z = np.full((N, N), 3.14)
    assert np.allclose(lap(Z), 0.0), "periodic Laplacian of a constant must vanish"


def test_laplacian_matches_analytic_mode():
    # lap of sin(kx) on a periodic grid ~ -k^2 sin(kx); check the eigenvalue sign/scale
    n = 128
    x = np.linspace(0, 2 * np.pi, n, endpoint=False)
    dx = x[1] - x[0]
    Z = np.sin(x)[None, :] * np.ones((n, 1))
    lap = periodic_laplacian(dx=dx)
    got = lap(Z)
    # discrete eigenvalue for one Fourier mode: -(2 - 2 cos(k dx))/dx^2, k=1
    lam = -(2 - 2 * np.cos(dx)) / dx**2
    assert np.allclose(got, lam * Z, atol=1e-10), "1D-mode Laplacian eigenvalue wrong"


def test_determinism_and_boundedness():
    p = GrayScottParams(F=0.06, k=0.0606)
    U1, V1 = simulate(
        *init_stripes(N, seed=123),
        p,
        periodic_laplacian(p.dx),
        total_steps=4 * SPF,
        steps_per_frame=SPF,
    )
    U2, V2 = simulate(
        *init_stripes(N, seed=123),
        p,
        periodic_laplacian(p.dx),
        total_steps=4 * SPF,
        steps_per_frame=SPF,
    )
    assert np.array_equal(U1, U2) and np.array_equal(V1, V2), "same seed must reproduce"
    for A in (U1, V1):
        assert np.all(np.isfinite(A)), "NaN/Inf in output"
        assert A.min() >= 0.0 and A.max() <= 1.0, "fields left [0, 1]"


def test_shear_preserves_uniform_field():
    flow = ShearFlow(N, gamma_dot=2.0, dt_step=0.02, profile="linear")
    Z = np.full((N, N), 0.42)
    assert np.allclose(flow(Z), 0.42), "advecting a uniform field must not change it"


def test_vortex_freezes_exterior_and_stays_finite():
    vf = VortexFlow(N, Gamma=100.0, dt_step=0.02)
    p = GrayScottParams(F=0.06, k=0.0606)
    U, V = init_stripes(N, seed=7)
    ext_before = U[~vf.mask].copy()
    U, V = simulate(
        U,
        V,
        p,
        masked_laplacian(vf.mask),
        flow=vf,
        active=vf.mask,
        startflow=50,
        endflow=np.inf,
        total_steps=4 * SPF,
        steps_per_frame=SPF,
    )
    assert np.array_equal(U[~vf.mask], ext_before), (
        "exterior of the disk must stay frozen"
    )
    assert np.all(np.isfinite(U)) and np.all(np.isfinite(V)), "NaN/Inf in output"


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"PASS  {t.__name__}")
    print(f"\n{len(tests)} passed")
