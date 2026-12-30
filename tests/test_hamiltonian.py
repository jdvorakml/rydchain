import numpy as np
import pytest
from scipy.linalg import expm

from rydchain.hamiltonian import RydbergChainHamiltonian
from rydchain.state import WaveFunction

tolerance = 1e-12
tolerance2 = 1e-8


def test_wrong_n_atoms() -> None:

    with pytest.raises(ValueError, match="n_atoms must be"):
        RydbergChainHamiltonian(-1, 1.0, 1.0, 1.0)

    with pytest.raises(ValueError, match="n_atoms must be"):
        RydbergChainHamiltonian(0, 1.0, 1.0, 1.0)


def test_wrong_size_for_apply() -> None:

    Omega = 2.0
    Delta = 1.0
    V = 10.0
    n_atoms = 2
    H = RydbergChainHamiltonian(n_atoms, Omega, Delta, V)
    x = np.ones(H.size + 1, dtype=float)
    with pytest.raises(ValueError, match="Coefficients x must have"):
        H.apply(x)


def test_apply_Hdiag() -> None:

    Omega = 0.0
    Delta = 1.0
    V = 10.0
    n_atoms = 2
    results = np.array([0.0, -1.0, -1.0, 8.0])
    H = RydbergChainHamiltonian(n_atoms, Omega, Delta, V)
    x = np.ones(H.size, dtype=float)
    y = H.apply(x)
    np.testing.assert_allclose(y, results, atol=tolerance)

    n_atoms = 3
    results = np.array([0.0, -1.0, -1.0, 8.0, -1.0, -1.84375, 8.0, 17.15625])
    H = RydbergChainHamiltonian(n_atoms, Omega, Delta, V)
    x = np.ones(H.size, dtype=float)
    y = H.apply(x)
    np.testing.assert_allclose(y, results, atol=tolerance)


def test_apply_Hoffdiag() -> None:

    Omega = 2.0
    Delta = 0.0
    V = 0.0
    n_atoms = 2
    x = np.array([1.0, 2.0, 3.0, 5.0])
    results = np.array([5.0, 6.0, 6.0, 5.0])
    H = RydbergChainHamiltonian(n_atoms, Omega, Delta, V)
    y = H.apply(x)
    np.testing.assert_allclose(y, results, atol=tolerance)


@pytest.mark.parametrize(
    "n_atoms, Omega, Delta, V",
    [
        (1, 3.189, -1.859, 1.423),
        (2, 3.189, -1.859, 1.423),
        (3, 3.189, -1.859, 1.423),
        (4, 3.189, -1.859, 1.423),
        (5, 3.189, -1.859, 1.423),
        (1, 11.02, -0.567, -3.655),
        (2, 11.02, -0.567, -3.655),
        (3, 11.02, -0.567, -3.655),
        (4, 11.02, -0.567, -3.655),
        (5, 11.02, -0.567, -3.655),
    ],
)
def test_apply_against_dense(
    n_atoms: int, Omega: float, Delta: float, V: float
) -> None:

    n = 1 << n_atoms
    rng = np.random.default_rng(seed=1)
    xRe = rng.random(n)
    xIm = rng.random(n)
    x = xRe + 1j * xIm

    H = RydbergChainHamiltonian(n_atoms, Omega, Delta, V)
    y1 = H.apply(x)

    y2 = H.to_dense() @ x

    np.testing.assert_allclose(y1, y2, atol=tolerance)


@pytest.mark.parametrize(
    "n_atoms, Omega, Delta, V",
    [
        (1, 3.189, -1.859, 1.423),
        (2, 3.189, -1.859, 1.423),
        (3, 3.189, -1.859, 1.423),
        (4, 3.189, -1.859, 1.423),
        (5, 3.189, -1.859, 1.423),
        (1, 11.02, -0.567, -3.655),
        (2, 11.02, -0.567, -3.655),
        (3, 11.02, -0.567, -3.655),
        (4, 11.02, -0.567, -3.655),
        (5, 11.02, -0.567, -3.655),
    ],
)
def test_ground_state_eigsh_vs_dense(
    n_atoms: int, Omega: float, Delta: float, V: float
) -> None:

    H = RydbergChainHamiltonian(n_atoms, Omega, Delta, V)

    energy, wf = H.ground_state(method="eigsh")
    energy2, wf2 = H.ground_state(method="dense")

    evec = wf.coefficients
    evec2 = wf2.coefficients
    evec2 *= np.sign(evec @ evec2)

    np.testing.assert_allclose(energy, energy2, atol=tolerance)
    np.testing.assert_allclose(evec, evec2, atol=tolerance2)


def test_unknown_method_for_ground_state() -> None:

    H = RydbergChainHamiltonian(3, 4.0, 2.0, 1.0)
    with pytest.raises(ValueError, match="unknown method"):
        H.ground_state(method="super_fast")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "n_atoms, Omega, Delta",
    [
        (1, 3.189, -1.859),
        (2, 3.189, -1.859),
        (3, 3.189, -1.859),
        (4, 3.189, -1.859),
        (5, 3.189, -1.859),
        (1, 11.02, -0.567),
        (2, 11.02, -0.567),
        (3, 11.02, -0.567),
        (4, 11.02, -0.567),
        (5, 11.02, -0.567),
    ],
)
def test_ground_state_for_independent_atoms(
    n_atoms: int, Omega: float, Delta: float
) -> None:

    V = 0.0
    H = RydbergChainHamiltonian(n_atoms, Omega, Delta, V)

    energy, _ = H.ground_state(method="eigsh")

    energy_expected = 0.5 * n_atoms * (-Delta - np.sqrt(Omega**2 + Delta**2))
    np.testing.assert_allclose(energy, energy_expected, atol=tolerance)


@pytest.mark.parametrize(
    "n_atoms, Omega, Delta, V",
    [
        (1, 3.189, -1.859, 1.423),
        (2, 3.189, -1.859, 1.423),
        (3, 3.189, -1.859, 1.423),
        (4, 3.189, -1.859, 1.423),
        (5, 3.189, -1.859, 1.423),
        (1, 11.02, -0.567, -3.655),
        (2, 11.02, -0.567, -3.655),
        (3, 11.02, -0.567, -3.655),
        (4, 11.02, -0.567, -3.655),
        (5, 11.02, -0.567, -3.655),
    ],
)
def test_ground_state_lanczos_vs_eigsh(
    n_atoms: int, Omega: float, Delta: float, V: float
) -> None:

    H = RydbergChainHamiltonian(n_atoms, Omega, Delta, V)

    energy, wf = H.ground_state(method="eigsh")
    energy2, wf2 = H.ground_state(method="lanczos")

    evec = wf.coefficients
    evec2 = wf2.coefficients
    evec2 *= np.sign(evec @ evec2)

    np.testing.assert_allclose(energy, energy2, atol=tolerance)
    np.testing.assert_allclose(evec, evec2, atol=tolerance2)


@pytest.mark.parametrize(
    "n_atoms, Omega, Delta, V",
    [
        (5, 11.02, -0.567, -3.655),
    ],
)
def test_lanczos_not_converged(
    n_atoms: int, Omega: float, Delta: float, V: float
) -> None:

    H = RydbergChainHamiltonian(n_atoms, Omega, Delta, V)
    with pytest.warns(RuntimeWarning, match="not converged"):
        H.ground_state(method="lanczos", max_iter=1)


def test_propagate_one_atom() -> None:

    n_atoms = 1
    Omega = 1.0
    Delta = 0.0
    V = 0.0

    H = RydbergChainHamiltonian(n_atoms, Omega, Delta, V)

    psi_0 = WaveFunction(np.array([1.0, 0.0]))
    dt = 0.5
    psi_t = H.propagate_one_step(psi_0, dt)
    prob = psi_t.excitation_probability(0)

    def expected_probability(t: float) -> float:
        return np.sin(Omega * t * 0.5) ** 2

    np.testing.assert_allclose(prob, expected_probability(dt), atol=tolerance)

    nsteps = 100
    dt = 0.5
    psi_0 = WaveFunction(np.array([1.0, 0.0]))
    psi_t = H.propagate(psi_0, dt, nsteps)
    prob = psi_t.excitation_probability(0)

    np.testing.assert_allclose(prob, expected_probability(nsteps * dt), atol=tolerance)

def test_propagate_against_dense() -> None:
    H = RydbergChainHamiltonian(5, 1.0, 1.0, 10.0)
    psi_0 = WaveFunction.from_configuration([1, 0, 1, 0, 1])
    dt, nsteps = 0.5, 20
    psi_t = H.propagate(psi_0, dt, nsteps)
    expected = expm(-1j * H.to_dense() * dt * nsteps) @ psi_0.coefficients
    np.testing.assert_allclose(psi_t.coefficients, expected, atol=tolerance2)    
