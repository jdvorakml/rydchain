"""Solvers for the ground state and the time evolution of a Hamiltonian.

The ground state solvers need a real symmetric matrix H, the time evolution also
works for a complex Hermitian one. The matrix is never needed itself, only a
function that multiplies it by a vector. The solvers know nothing about atoms and
work on plain arrays.

`lanczos_step` is the common building block of `calc_ground_state_with_lanczos` and
`propagate_lanczos`.
"""

import warnings
from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import eigh_tridiagonal
from scipy.sparse.linalg import LinearOperator, eigsh

# Function that takes a vector x and returns the product H @ x as a new array.
type MatVec = Callable[[NDArray[np.float64]], NDArray[np.float64]]
# The same for complex vectors.
type CMatVec = Callable[[NDArray[np.complex128]], NDArray[np.complex128]]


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


def calc_ground_state_with_lanczos(
    apply: MatVec,
    size: int,
    v0: None | NDArray[np.float64] = None,
    tol: float = 1e-10,
    max_iter: int = 300,
    reorthogonalize: bool = True,
    verbose: bool = False,
) -> tuple[float, NDArray[np.float64]]:
    """Calculate the lowest eigenvalue and its eigenvector with the Lanczos method.

    Every iteration calls `apply` once and adds one vector to an orthonormal basis,
    in which the matrix is tridiagonal. The lowest eigenpair of this small matrix
    approximates the one of the full matrix. There are no restarts: all basis
    vectors are kept, which takes ``8 * min(max_iter, size) * size`` bytes.

    Parameters
    ----------
    apply : callable
        Function that returns the product of the matrix and a vector of length
        `size`, as a new array. The matrix must be real and symmetric, which is not
        checked.
    size : int
        Number of rows of the matrix.
    v0 : ndarray of float64, optional
        Start vector of length `size`. It does not have to be normalized, but must
        not be zero. By default a random vector with a fixed seed, so that repeated
        calls give the same result.
    tol : float, optional
        The iteration stops when the norm of the residual, ``|H @ x - energy * x|``,
        is below this value. It must be positive. The energy is then at least this
        close to an eigenvalue.
    max_iter : int, optional
        Largest number of iterations, at least 1. No more than `size` are done.
    reorthogonalize : bool, optional
        Make each new basis vector orthogonal to all previous ones. Without it,
        rounding errors gradually destroy the orthogonality. This saves time, but
        can take more iterations. How soon it matters depends on the matrix. Small
        matrices may then not converge within `size` iterations.
    verbose : bool, optional
        Print the last iteration, counted from 0, and the residual on convergence.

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

    Warns
    -----
    RuntimeWarning
        If the iteration does not converge. The best result so far is returned.
    """
    if v0 is None:
        v0 = np.random.default_rng(0).standard_normal(size)
    else:
        if v0.size != size:
            raise ValueError(f"v0 must be of size {size}, got {v0.size}")

    n = min(max_iter, size)
    alpha = np.zeros(n, dtype=float)
    beta = np.zeros(n, dtype=float)
    vs = np.empty((n, size), dtype=np.float64)
    vs[0, :] = v0 / np.linalg.norm(v0)

    for j in range(n):
        w = lanczos_step(apply, vs, alpha, beta, j, reorthogonalize=reorthogonalize)
        eval, evec = eigh_tridiagonal(alpha[0 : j + 1], beta[0:j])
        residual = beta[j] * np.abs(evec[-1, 0])
        if residual < tol:
            if verbose:
                print(f"iter = {j}: residual = {residual:.12e}")
            return float(eval[0]), evec[:, 0] @ vs[0 : j + 1]
        if j < n - 1:
            vs[j + 1] = w / beta[j]

    warnings.warn(
        f"Lanczos not converged in {n} iterations, residual = {residual:.4e}",
        RuntimeWarning,
        stacklevel=2,
    )
    return float(eval[0]), evec[:, 0] @ vs[0 : j + 1]


def lanczos_step[T: (np.float64, np.complex128)](
    apply: Callable[[NDArray[T]], NDArray[T]],
    vs: NDArray[T],
    alpha: NDArray[np.float64],
    beta: NDArray[np.float64],
    j: int,
    reorthogonalize: bool = True,
) -> NDArray[T]:
    """Do one step of the Lanczos iteration.

    With the basis vectors v_0, ..., v_j, it calculates

        w = H @ v_j - alpha_j * v_j - beta_{j-1} * v_{j-1},

    without the last term for j = 0, and beta_j = ``|w|``. In the basis of the v_k,
    H is the tridiagonal matrix with ``alpha[: j + 1]`` on the diagonal and
    ``beta[:j]`` next to it.

    The next basis vector is ``w / beta[j]``. The caller has to store it in
    ``vs[j + 1]``, after checking for convergence, because ``beta[j]`` is zero when
    the basis cannot be extended any further.

    Parameters
    ----------
    apply : callable
        Function that returns the product of the matrix and a vector as a new
        array, which is then modified. The matrix must be real symmetric or complex
        Hermitian, which is not checked.
    vs : ndarray of float64 or complex128
        Basis vectors in rows. Rows 0 to `j` must be orthonormal. Not modified.
    alpha : ndarray of float64
        Diagonal of the tridiagonal matrix. Element `j` is set.
    beta : ndarray of float64
        Off-diagonal of the tridiagonal matrix. Element ``j - 1`` is used and
        element `j` is set.
    j : int
        Index of the step, from 0.
    reorthogonalize : bool, optional
        Make `w` orthogonal to all previous basis vectors, not only to the last two,
        to remove the effect of rounding errors.

    Returns
    -------
    ndarray of float64 or complex128
        The vector w, not normalized.
    """
    w = apply(vs[j])
    alpha[j] = np.vdot(vs[j], w).real
    if j == 0:
        w -= alpha[j] * vs[j, :]
    else:
        w -= alpha[j] * vs[j, :] + beta[j - 1] * vs[j - 1]

    if reorthogonalize:
        w -= vs[0 : j + 1].T @ (vs[0 : j + 1].conj() @ w)

    beta[j] = np.linalg.norm(w)

    return w


def propagate_lanczos(
    apply: CMatVec,
    size: int,
    v0: NDArray[np.complex128],
    dt: float,
    tol: float = 1e-10,
    max_iter: int = 300,
    reorthogonalize: bool = True,
    verbose: bool = False,
) -> NDArray[np.complex128]:
    """Propagate a state by one time step with the Lanczos method.

    It calculates

        v(dt) = exp(-i * H * dt) @ v0

    for a Hamiltonian H that is constant during the step, with hbar = 1. In the
    Lanczos basis, H is a small tridiagonal matrix, whose exponential follows from its
    eigenvalues and eigenvectors. There is no other approximation, so `dt` does not
    have to be small, but a larger `dt` needs more iterations. All basis vectors are
    kept, which takes up to ``16 * min(max_iter, size) * size`` bytes.

    Parameters
    ----------
    apply : callable
        Function that returns the product of H and a complex vector of length `size`,
        as a new array. H must be real symmetric or complex Hermitian, which is not
        checked.
    size : int
        Number of rows of H.
    v0 : ndarray of complex128
        Initial state of length `size`. It does not have to be normalized, but must
        not be zero. Not modified.
    dt : float
        Time step. A negative value propagates backwards in time.
    tol : float, optional
        The iteration stops when the norm of the residual ``i * dv/dt - H @ v`` at the
        end of the step, relative to the norm of `v0`, is below this value. This is an
        estimate of the error, not a strict limit. It must be positive.
    max_iter : int, optional
        Largest number of iterations, at least 1. No more than `size` are done.
    reorthogonalize : bool, optional
        Make each new basis vector orthogonal to all previous ones, to remove the
        effect of rounding errors.
    verbose : bool, optional
        Print the last iteration, counted from 0, and the residual on convergence.

    Returns
    -------
    ndarray of complex128
        State after the time `dt`. It has the same norm as `v0`, even if the
        iteration did not converge, so the norm does not show how accurate it is.

    Raises
    ------
    ValueError
        If `v0` has the wrong length.

    Warns
    -----
    RuntimeWarning
        If the iteration does not converge. The best result so far is returned.
    """
    if v0.size != size:
        raise ValueError(f"v0 must be of size {size}, got {v0.size}")

    n = min(max_iter, size)
    alpha = np.zeros(n, dtype=float)
    beta = np.zeros(n, dtype=float)
    vs = np.empty((n, size), dtype=np.complex128)
    norm = np.linalg.norm(v0)
    vs[0, :] = v0 / norm
    for j in range(n):
        w = lanczos_step(apply, vs, alpha, beta, j, reorthogonalize=reorthogonalize)
        theta, u = eigh_tridiagonal(alpha[0 : j + 1], beta[0:j])
        c = u @ (np.exp(-1j * theta * dt) * u[0])

        residual = beta[j] * np.abs(c[-1])
        if residual < tol:
            if verbose:
                print(f"iter = {j}: residual = {residual:.12e}")
            return norm * (c @ vs[0 : j + 1])
        if j < n - 1:
            vs[j + 1] = w / beta[j]

    warnings.warn(
        f"Lanczos not converged in {n} iterations, residual = {residual:.4e}",
        RuntimeWarning,
        stacklevel=2,
    )
    return norm * (c @ vs[0 : j + 1])
