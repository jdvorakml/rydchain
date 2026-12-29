"""Wavefunction of the atom chain and the quantities measured from it.

The order of the coefficients is defined in `rydchain.basis`.
"""

import warnings

import numpy as np
from numpy.typing import NDArray

# Real for ground states, complex for time evolution.
type Coefficients = NDArray[np.float64 | np.complex128]


class WaveFunction:
    """Wavefunction of N two-level atoms, stored as all 2**N coefficients.

    Parameters
    ----------
    coefficients : ndarray of float64 or complex128
        One-dimensional array of length ``2**N``. It is neither copied nor
        normalized.
    tol : float, optional
        Largest deviation of the norm from 1 that is accepted without a warning.

    Attributes
    ----------
    coefficients : ndarray of float64 or complex128
        The array passed to the constructor.

    Raises
    ------
    ValueError
        If the number of coefficients is not ``2**N`` with N >= 1.

    Warns
    -----
    UserWarning
        If the norm differs from 1 by more than `tol`.

    Examples
    --------
    Two atoms, with atom 0 in the Rydberg state:

    >>> wf = WaveFunction(np.array([0.0, 1.0, 0.0, 0.0]))
    >>> wf.n_atoms
    2
    >>> wf.excitation_probabilities()
    array([1., 0.])
    """

    def __init__(self, coefficients: Coefficients, tol: float = 1e-12) -> None:
        size = coefficients.size
        if size < 2 or size & (size - 1) != 0:
            raise ValueError(f"number of coefficients must be 2**N, got {size}")
        self.coefficients = coefficients

        norm = self.norm()
        if np.abs(norm - 1.0) > tol:
            warnings.warn(
                f"State is not normalized to 1 (norm = {norm:.12e})", stacklevel=2
            )

    @property
    def n_atoms(self) -> int:
        """Number of atoms, N."""
        return self.coefficients.size.bit_length() - 1

    def excitation_probability(self, i: int) -> float:
        """Return the probability that atom `i` is in the Rydberg state.

        This is the expectation value

            <n_i> = <psi|n_i|psi> = sum of |psi[s]|**2 over all s with s_i = 1.

        The state is assumed to be normalized.

        Parameters
        ----------
        i : int
            Index of the atom, from 0 to ``n_atoms - 1``.

        Returns
        -------
        float
            Excitation probability of atom `i`.

        Raises
        ------
        ValueError
            If `i` is out of range.
        """
        if i < 0 or i > self.n_atoms - 1:
            raise ValueError(f"index i must be 0 <= i < n_atoms, got {i}")
        # which indices give configurations with s_i = 1
        excited = np.where(np.bitwise_and(np.arange(self.coefficients.size) >> i, 1))
        prob = np.sum(np.abs(self.coefficients[excited]) ** 2)
        return float(prob)

    def excitation_probabilities(self) -> NDArray[np.float64]:
        """Return the excitation probabilities of all atoms.

        Returns
        -------
        ndarray of float64
            Element ``i`` is the excitation probability of atom ``i``.
        """
        probs = [self.excitation_probability(i) for i in range(self.n_atoms)]
        return np.array(probs, dtype=np.float64)

    def norm(self) -> float:
        """Return the norm of the wavefunction, sqrt(<psi|psi>)."""
        return float(np.linalg.norm(self.coefficients))
