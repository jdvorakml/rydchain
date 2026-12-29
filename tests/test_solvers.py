import numpy as np
from numpy.typing import NDArray

from rydchain.solvers import calc_ground_state_with_eigsh

tolerance = 1.0e-12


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
