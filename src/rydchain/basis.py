"""Basis states of the atom chain.

The wavefunction of N atoms is

    |psi> = sum_s psi[s] |s_0 s_1 ... s_{N-1}>,

where s_i is 1 if atom i is in the Rydberg state and 0 if it is in the ground
state. The sum runs over all 2**N configurations.

The index s of a coefficient is the configuration read as a binary number. Atoms
are counted from 0, and atom 0 is the lowest bit:

    s = s_0 * 2**0 + s_1 * 2**1 + ... + s_{N-1} * 2**(N-1)

The binary number therefore reads in the opposite order to the ket. For N = 3:

    index  binary  |s_0 s_1 s_2>
    0      000     |0 0 0>
    1      001     |1 0 0>
    2      010     |0 1 0>
    3      011     |1 1 0>
    ...
    7      111     |1 1 1>
"""

from collections.abc import Sequence


def index_to_configuration(index: int, n_atoms: int) -> tuple[int, ...]:
    """Convert a basis index to the configuration of the atoms.

    Parameters
    ----------
    index : int
        Index of the basis state, from 0 to ``2**n_atoms - 1``.
    n_atoms : int
        Number of atoms in the chain.

    Returns
    -------
    tuple of int
        Element ``i`` is 1 if atom ``i`` is in the Rydberg state, otherwise 0.

    Raises
    ------
    ValueError
        If `n_atoms` is not positive or `index` is out of range.

    Examples
    --------
    >>> index_to_configuration(1, 3)
    (1, 0, 0)
    """
    if n_atoms < 1:
        raise ValueError(f"n_atoms must be positive integer, got {n_atoms}")

    if index < 0 or index > 2**n_atoms - 1:
        raise ValueError(
            f"index must be 0 <= index < 2**n_atoms = {2**n_atoms}, got {index}"
        )

    return tuple((index >> i) & 1 for i in range(n_atoms))


def configuration_to_index(configuration: Sequence[int]) -> int:
    """Convert a configuration of the atoms to the basis index.

    This is the inverse of `index_to_configuration`.

    Parameters
    ----------
    configuration : sequence of int
        Element ``i`` is 1 if atom ``i`` is in the Rydberg state, otherwise 0.

    Returns
    -------
    int
        Index of the basis state.

    Raises
    ------
    ValueError
        If `configuration` is empty or contains a value other than 0 or 1.

    Examples
    --------
    >>> configuration_to_index((1, 0, 0))
    1
    """
    if len(configuration) == 0:
        raise ValueError("configuration must not be empty")
    index = 0
    for i, s in enumerate(configuration):
        if s not in (0, 1):
            raise ValueError(f"value can be 0 or 1 but got {s} for {i}-th atom")
        index += s * 2**i

    return index
