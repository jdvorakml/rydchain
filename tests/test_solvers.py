import numpy as np
from numpy.typing import NDArray
from scipy.linalg import eigvalsh_tridiagonal, expm

from rydchain.solvers import (
    calc_ground_state_with_eigsh,
    calc_ground_state_with_lanczos,
    lanczos_step,
    propagate_lanczos,
)

tolerance = 1.0e-12
tolerance2 = 1.0e-8


def test_calc_ground_state_with_eigsh() -> None:

    A = np.array([[2.0, 1.0], [1.0, 2.0]])

    def apply(x: NDArray[np.float64]) -> NDArray[np.float64]:
        return A @ x

    e0, evec = calc_ground_state_with_eigsh(apply, 2)
    e0_expected = 1.0
    evec_expected = np.array([1.0, -1.0]) / np.sqrt(2.0)
    evec *= np.sign(evec @ evec_expected)

    np.testing.assert_allclose(e0, e0_expected, atol=tolerance)
    np.testing.assert_allclose(evec, evec_expected, atol=tolerance)


def test_calc_ground_state_with_lanczos() -> None:

    A = np.array([[2.0, 1.0], [1.0, 2.0]])

    def apply(x: NDArray[np.float64]) -> NDArray[np.float64]:
        return A @ x

    e0, evec = calc_ground_state_with_lanczos(apply, 2)
    e0_expected = 1.0
    evec_expected = np.array([1.0, -1.0]) / np.sqrt(2.0)
    evec *= np.sign(evec @ evec_expected)

    np.testing.assert_allclose(e0, e0_expected, atol=tolerance)
    np.testing.assert_allclose(evec, evec_expected, atol=tolerance)


def test_lanczos_on_random_matrix() -> None:

    rng = np.random.default_rng(seed=1)
    n = 10
    B = rng.random(n**2).reshape([n, n])
    A = B + B.conj().T

    def apply(x: NDArray[np.float64]) -> NDArray[np.float64]:
        return A @ x

    e0, evec = calc_ground_state_with_lanczos(apply, n)
    energies, vectors = np.linalg.eigh(A)
    evec2 = vectors[:, 0]
    evec2 *= np.sign(evec @ evec2)

    np.testing.assert_allclose(e0, energies[0], atol=tolerance)
    np.testing.assert_allclose(evec, evec2, atol=tolerance2)


def test_lanczos_step_on_complex_matrix() -> None:

    n = 10
    rng = np.random.default_rng(seed=1)
    B = rng.random((n, n)) + 1j * rng.random((n, n))
    A = B + B.conj().T

    def apply(x: NDArray[np.complex128]) -> NDArray[np.complex128]:
        return A @ x

    alpha = np.zeros(n)
    beta = np.zeros(n)
    vs = np.zeros((n, n), dtype=np.complex128)
    v0 = rng.random(n) + 1j * rng.random(n)
    vs[0] = v0 / np.linalg.norm(v0)

    for j in range(n):
        w = lanczos_step(apply, vs, alpha, beta, j)
        if j < n - 1:
            vs[j + 1] = w / beta[j]

    energies = eigvalsh_tridiagonal(alpha, beta[:-1])
    np.testing.assert_allclose(energies, np.linalg.eigvalsh(A), atol=tolerance)


def test_lanczos_propagator_on_random_matrix() -> None:

    n = 10
    dt = 0.5
    rng = np.random.default_rng(seed=1)
    B = rng.random((n, n)) + 1j * rng.random((n, n))
    A = B + B.conj().T
    v0 = rng.random(n) + 1j * rng.random(n)

    v_t = expm(-1j * A * dt) @ v0

    def apply(x: NDArray[np.complex128]) -> NDArray[np.complex128]:
        return A @ x

    v_t_lanczos = propagate_lanczos(apply, n, v0, dt)

    np.testing.assert_allclose(v_t, v_t_lanczos, atol=tolerance2)
