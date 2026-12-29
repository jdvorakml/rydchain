import numpy as np
import pytest

from rydchain.state import WaveFunction

tolerance = 1e-12


@pytest.mark.parametrize("n", [1, 2, 5, 10])
def test_state_size_is_two_to_N(n: int) -> None:

    # ground state
    coefs = np.full(2**n, 0.0, dtype=np.float64)
    coefs[0] = 1.0
    wf = WaveFunction(coefs)

    assert wf.n_atoms == n


def test_state_with_wrong_coef_size() -> None:

    with pytest.raises(ValueError, match="number of coefficients must be"):
        WaveFunction(np.array([0.0, 0.0, 0.0, 1.0, 0.0]))


def test_state_norm() -> None:

    coefs = np.array([1.0, 1.0]) / np.sqrt(2.0)
    wf = WaveFunction(coefs)
    assert np.isclose(wf.norm(), 1.0, atol=tolerance)

    coefs = np.array([1.0, 1.0, 1.0, 1.0])
    with pytest.warns(UserWarning):
        wf = WaveFunction(coefs)
        assert np.isclose(wf.norm(), 2.0, atol=tolerance)


def test_complex_state() -> None:

    coefs = np.array([1.0, 1j]) / np.sqrt(2.0)
    wf = WaveFunction(coefs)
    assert np.isclose(wf.norm(), 1.0, atol=tolerance)

    coefs = np.array([1.0, 1j]) / np.sqrt(2.0)
    wf = WaveFunction(coefs)
    assert np.isclose(wf.excitation_probability(0), 0.5, atol=tolerance)


def test_excitation_probability() -> None:

    # one atom, ground state
    coefs = np.array([1.0, 0.0])
    wf = WaveFunction(coefs)
    assert np.isclose(wf.excitation_probability(0), 0.0, atol=tolerance)
    # one atom, excitation state
    coefs = np.array([0.0, 1.0])
    wf = WaveFunction(coefs)
    assert np.isclose(wf.excitation_probability(0), 1.0, atol=tolerance)
    # one atom, half and half
    coefs = np.array([1.0, 1.0]) / np.sqrt(2.0)
    wf = WaveFunction(coefs)
    assert np.isclose(wf.excitation_probability(0), 0.5, atol=tolerance)

    with pytest.raises(ValueError, match="index i must be"):
        wf.excitation_probability(-1)

    with pytest.raises(ValueError, match="index i must be"):
        wf.excitation_probability(wf.n_atoms)


def test_excitation_probabilities() -> None:

    # two atoms, atom 0 excited
    coefs = np.array([0.0, 1.0, 0.0, 0.0])
    wf = WaveFunction(coefs)
    probs = wf.excitation_probabilities()
    assert np.isclose(probs[0], 1.0, atol=tolerance)
    assert np.isclose(probs[1], 0.0, atol=tolerance)
