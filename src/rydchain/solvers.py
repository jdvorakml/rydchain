"""Solvers for the lowest eigenvalue and eigenvector of a real symmetric matrix.

The matrix is never needed itself, only a function that multiplies it by a vector.
The solvers know nothing about atoms and work on plain arrays.
"""

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray
from scipy.sparse.linalg import LinearOperator, eigsh

# Function that takes a vector x and returns the product H @ x as a new array.
type MatVec = Callable[[NDArray[np.float64]], NDArray[np.float64]]


def calc_ground_state_with_eigsh(
    apply: MatVec, size: int, v0: None | NDArray[np.float64] = None, tol: float = 1e-12
) -> tuple[float, NDArray[np.float64]]:
    """Calculate the lowest eigenvalue and its eigenvector with SciPy's `eigsh`.

    `eigsh` uses the implicitly restarted Lanczos method from ARPACK.

    Parameters
    ----------
    apply : callable
        Function that returns the product of the matrix and a vector of length
        `size`. The matrix must be real and symmetric, which is not checked.
    size : int
        Number of rows of the matrix.
    v0 : ndarray of float64, optional
        Start vector of length `size`. By default a random vector with a fixed
        seed, so that repeated calls give the same result.
    tol : float, optional
        Relative accuracy of the eigenvalue at which the iteration stops. Zero
        means machine precision.

    Returns
    -------
    energy : float
        Lowest eigenvalue.
    vector : ndarray of float64
        Eigenvector of length `size`, normalized to 1. Its sign is arbitrary.

    Raises
    ------
    ValueError
        If `v0` has the wrong length.
    scipy.sparse.linalg.ArpackNoConvergence
        If the iteration does not converge.
    """
    if v0 is None:
        v0 = np.random.default_rng(0).standard_normal(size)
    else:
        if v0.size != size:
            raise ValueError(f"v0 must be of size {size}, got {v0.size}")

    op = LinearOperator((size, size), matvec=apply, dtype=np.float64)

    energies, vectors = eigsh(op, k=1, which="SA", tol=tol, v0=v0)

    return float(energies[0]), vectors[:, 0]
