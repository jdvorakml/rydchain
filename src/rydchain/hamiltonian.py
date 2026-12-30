"""Hamiltonian of the Rydberg atom chain and its action on a wavefunction.

The order of the basis states is defined in `rydchain.basis`.
"""

from typing import Literal

import numpy as np
from numpy.typing import NDArray

from rydchain.solvers import (
    calc_ground_state_with_eigsh,
    calc_ground_state_with_lanczos,
    propagate_lanczos,
)
from rydchain.state import Coefficients, WaveFunction


class RydbergChainHamiltonian:
    """Hamiltonian of a chain of N equally spaced atoms driven by a laser.

    In the rotating frame, in the rotating-wave approximation, and with hbar = 1,

        H = Omega/2 * sum_i sigma^x_i - Delta * sum_i n_i
            + sum_{i<j} V / |i - j|**6 * n_i * n_j,

    where n_i is 1 if atom i is in the Rydberg state and 0 otherwise, and
    sigma^x_i swaps the ground and Rydberg states of atom i. The ends of the chain
    are open, and all pairs of atoms interact.

    The matrix is not stored, only its diagonal with ``2**N`` elements. The
    parameters cannot be changed. Create a new object for different values.

    Parameters
    ----------
    n_atoms : int
        Number of atoms, N.
    Omega : float
        Rabi frequency, the strength of the coupling to the laser.
    Delta : float
        Detuning, the laser frequency minus the transition frequency.
    V : float
        Interaction of two nearest neighbours in the Rydberg state. Positive
        values are repulsive.

    Raises
    ------
    ValueError
        If `n_atoms` is not positive.

    Examples
    --------
    The laser couples the ground state of two atoms to the states with one
    excited atom:

    >>> H = RydbergChainHamiltonian(2, Omega=1.0, Delta=1.0, V=10.0)
    >>> H.apply(np.array([1.0, 0.0, 0.0, 0.0]))
    array([0. , 0.5, 0.5, 0. ])
    """

    def __init__(self, n_atoms: int, Omega: float, Delta: float, V: float) -> None:

        if n_atoms < 1:
            raise ValueError(f"n_atoms must be positive integer, got {n_atoms}")
        self._n_atoms = n_atoms
        self._Omega = Omega
        self._Delta = Delta
        self._V = V

        self._Hdiag = self._calc_diag()

    @property
    def n_atoms(self) -> int:
        """Number of atoms, N."""
        return self._n_atoms

    @property
    def size(self) -> int:
        """Number of basis states, ``2**N``."""
        return 1 << self.n_atoms

    def _calc_diag(self) -> NDArray[np.float64]:
        """Return the diagonal, the detuning and interaction energy of each state."""
        y1 = np.zeros(self.size, dtype=int)
        y2 = np.zeros(self.size, dtype=float)
        for i in range(self.n_atoms):
            n_i = (np.arange(self.size) >> i) & 1
            y1 += n_i
            for j in range(i):
                n_j = (np.arange(self.size) >> j) & 1
                y2 += 1.0 / (i - j) ** 6 * n_i * n_j

        return -self._Delta * y1 + self._V * y2

    def apply_diag(self, x: Coefficients) -> Coefficients:
        """Apply the detuning and interaction terms to a coefficient vector.

        Parameters
        ----------
        x : ndarray of float64 or complex128
            Coefficients of the wavefunction, of length `size`. Not modified.

        Returns
        -------
        ndarray of float64 or complex128
            New array of the same length.

        Raises
        ------
        ValueError
            If `x` has the wrong length.
        """
        if x.size != self.size:
            raise ValueError(f"Coefficients x must have size {self.size}, got {x.size}")
        return self._Hdiag * x

    def apply_offdiag(self, x: Coefficients) -> Coefficients:
        """Apply the laser coupling to a coefficient vector.

        It connects each basis state to the N states that differ from it in one atom.

        Parameters
        ----------
        x : ndarray of float64 or complex128
            Coefficients of the wavefunction, of length `size`. Not modified.

        Returns
        -------
        ndarray of float64 or complex128
            New array of the same length.

        Raises
        ------
        ValueError
            If `x` has the wrong length.
        """
        if x.size != self.size:
            raise ValueError(f"Coefficients x must have size {self.size}, got {x.size}")
        y = np.zeros_like(x)
        if self._Omega == 0.0:
            return y
        s = np.arange(self.size)
        for i in range(self.n_atoms):
            y += x[s ^ (1 << i)]  # type: ignore[arg-type]

        return 0.5 * self._Omega * y

    def apply(self, x: Coefficients) -> Coefficients:
        """Apply the Hamiltonian to a coefficient vector.

        Parameters
        ----------
        x : ndarray of float64 or complex128
            Coefficients of the wavefunction, of length `size`. Not modified.

        Returns
        -------
        ndarray of float64 or complex128
            New array of the same length.

        Raises
        ------
        ValueError
            If `x` has the wrong length.
        """
        return self.apply_diag(x) + self.apply_offdiag(x)

    def to_dense(self) -> NDArray[np.float64]:
        """Return the Hamiltonian as a dense matrix.

        It is built from Kronecker products, independently of `apply`, so it can be
        used to check it. Only for small chains: the matrix takes 134 MB for 12 atoms
        and 16 times more for every 2 additional atoms.

        Returns
        -------
        ndarray of float64
            Symmetric matrix of shape ``(size, size)``.
        """
        n = self.size
        n_atoms = self.n_atoms
        pH = np.zeros((n, n), dtype=np.float64)
        n_op = np.array([[0.0, 0.0], [0.0, 1.0]])
        sigma_x = np.array([[0.0, 1.0], [1.0, 0.0]])
        for i in range(n_atoms):
            pH += single_atom_operator(n_op, i, n_atoms)
        H = -self._Delta * pH

        pH = np.zeros((n, n), dtype=np.float64)
        for i in range(n_atoms):
            n_i = single_atom_operator(n_op, i, n_atoms)
            for j in range(i):
                n_j = single_atom_operator(n_op, j, n_atoms)
                pH += 1.0 / (i - j) ** 6 * n_i @ n_j
        H += self._V * pH

        pH = np.zeros((n, n), dtype=np.float64)
        for i in range(n_atoms):
            pH += single_atom_operator(sigma_x, i, n_atoms)
        H += 0.5 * self._Omega * pH

        return H

    def ground_state(
        self,
        method: Literal["eigsh", "dense", "lanczos"] = "eigsh",
        tol: float = 1.0e-10,
        max_iter: int = 300,
        reorthogonalize: bool = True,
        verbose: bool = False,
    ) -> tuple[float, WaveFunction]:
        """Calculate the ground state, the eigenstate with the lowest energy.

        Parameters
        ----------
        method : {"eigsh", "dense", "lanczos"}, optional
            ``"eigsh"`` (SciPy) and ``"lanczos"`` (own implementation) are iterative
            and need only `apply`. ``"dense"`` diagonalizes the full matrix from
            `to_dense`. It is meant for checking the other methods on small chains.
        tol : float, optional
            Relative accuracy of the energy for ``"eigsh"``, largest norm of the
            residual for ``"lanczos"``. Not used by ``"dense"``.
        max_iter : int, optional
            Largest number of iterations. Only used by ``"lanczos"``.
        reorthogonalize : bool, optional
            Keep the basis vectors orthogonal despite rounding errors. Only used by
            ``"lanczos"``.
        verbose : bool, optional
            Print the residual on convergence. Only used by ``"lanczos"``.

        Returns
        -------
        energy : float
            Ground state energy, in the units of the parameters.
        state : WaveFunction
            Normalized ground state. The overall sign is arbitrary. If several
            states share the lowest energy, it is one of them or a combination.

        Raises
        ------
        ValueError
            If `method` is unknown.
        scipy.sparse.linalg.ArpackNoConvergence
            If ``"eigsh"`` does not converge.

        Warns
        -----
        RuntimeWarning
            If ``"lanczos"`` does not converge. The best result so far is returned.

        See Also
        --------
        rydchain.solvers.calc_ground_state_with_eigsh
        rydchain.solvers.calc_ground_state_with_lanczos

        Examples
        --------
        >>> H = RydbergChainHamiltonian(2, Omega=1.0, Delta=1.0, V=10.0)
        >>> energy, state = H.ground_state()
        >>> round(energy, 6)
        -1.408207
        """
        match method:
            case "eigsh":
                energy, evector = calc_ground_state_with_eigsh(
                    self.apply,  # type: ignore[arg-type]
                    self.size,
                    tol=tol,
                )
            case "dense":
                energies, evectors = np.linalg.eigh(self.to_dense())
                energy = float(energies[0])
                evector = evectors[:, 0]
            case "lanczos":
                energy, evector = calc_ground_state_with_lanczos(
                    self.apply,  # type: ignore[arg-type]
                    self.size,
                    tol=tol,
                    max_iter=max_iter,
                    reorthogonalize=reorthogonalize,
                    verbose=verbose,
                )
            case _:
                raise ValueError(f"unknown method {method}")

        return energy, WaveFunction(evector)

    def propagate_one_step(
        self,
        state: WaveFunction,
        dt: float,
        tol: float = 1.0e-10,
        max_iter: int = 300,
        reorthogonalize: bool = True,
        verbose: bool = False,
    ) -> WaveFunction:
        """Propagate a state by one time step.

        The step is done with the Lanczos method, so `dt` does not have to be small.
        A larger `dt` needs more iterations and more memory.

        Parameters
        ----------
        state : WaveFunction
            Initial state. Not modified.
        dt : float
            Time step, in units of 1 over the units of the parameters. A negative
            value propagates backwards in time.
        tol : float, optional
            Largest residual at the end of the step. An estimate of its error.
        max_iter : int, optional
            Largest number of Lanczos iterations in the step.
        reorthogonalize : bool, optional
            Keep the Lanczos vectors orthogonal despite rounding errors.
        verbose : bool, optional
            Print the residual on convergence.

        Returns
        -------
        WaveFunction
            State after the time `dt`, with complex coefficients.

        Raises
        ------
        ValueError
            If `state` has a different number of atoms.

        Warns
        -----
        RuntimeWarning
            If the Lanczos iteration does not converge. The result is then
            inaccurate, although its norm is right.

        See Also
        --------
        rydchain.solvers.propagate_lanczos
        """
        psi_t = propagate_lanczos(
            self.apply,  # type: ignore[arg-type]
            self.size,
            state.coefficients.astype(np.complex128),
            dt,
            tol=tol,
            max_iter=max_iter,
            reorthogonalize=reorthogonalize,
            verbose=verbose,
        )
        return WaveFunction(psi_t)

    def propagate(
        self,
        state: WaveFunction,
        dt: float,
        nsteps: int,
        tol: float = 1.0e-10,
        max_iter: int = 300,
        reorthogonalize: bool = True,
        verbose: bool = False,
        istep_print: int = 20,
    ) -> WaveFunction:
        """Propagate a state by several equal time steps.

        Only the final state is returned. To measure something during the evolution,
        call `propagate_one_step` in a loop.

        Parameters
        ----------
        state : WaveFunction
            Initial state. Not modified.
        dt : float
            Length of one time step, see `propagate_one_step`.
        nsteps : int
            Number of time steps.
        tol : float, optional
            Largest residual at the end of each step. An estimate of its error.
        max_iter : int, optional
            Largest number of Lanczos iterations in each step.
        reorthogonalize : bool, optional
            Keep the Lanczos vectors orthogonal despite rounding errors.
        verbose : bool, optional
            Print the progress, and the residual of every step.
        istep_print : int, optional
            Number of steps between two progress messages. Only used if `verbose` is
            true.

        Returns
        -------
        WaveFunction
            State after the time ``nsteps * dt``. If `nsteps` is 0, it is `state`
            itself.

        Raises
        ------
        ValueError
            If `state` has a different number of atoms.

        Warns
        -----
        RuntimeWarning
            If the Lanczos iteration does not converge in one of the steps.

        Examples
        --------
        With Omega = 1 and no detuning, one atom is excited after the time pi:

        >>> H = RydbergChainHamiltonian(1, Omega=1.0, Delta=0.0, V=0.0)
        >>> ground = WaveFunction.from_configuration([0])
        >>> excited = H.propagate(ground, dt=np.pi / 10, nsteps=10)
        >>> round(excited.excitation_probability(0), 6)
        1.0
        """
        if verbose:
            print("Propagation starts:")
        for i in range(nsteps):
            state = self.propagate_one_step(
                state,
                dt,
                tol=tol,
                max_iter=max_iter,
                reorthogonalize=reorthogonalize,
                verbose=verbose,
            )
            if verbose and (i + 1) % istep_print == 0:
                print(f"[{i + 1}/{nsteps}] steps done")

        return state


def single_atom_operator(
    op: NDArray[np.float64], i: int, n_atoms: int
) -> NDArray[np.float64]:
    """Return the matrix of an operator that acts on a single atom of the chain.

    Parameters
    ----------
    op : ndarray of float64
        Matrix of shape (2, 2), in the order ground state, Rydberg state.
    i : int
        Index of the atom, from 0 to ``n_atoms - 1``.
    n_atoms : int
        Number of atoms in the chain.

    Returns
    -------
    ndarray of float64
        Matrix of shape ``(2**n_atoms, 2**n_atoms)``.
    """
    matrix = np.eye(1)
    for atom in range(n_atoms):
        matrix = np.kron(op if atom == i else np.eye(2), matrix)
    return matrix
