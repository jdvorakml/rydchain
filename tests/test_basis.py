from collections.abc import Sequence

import pytest

from rydchain import basis


def test_index_to_configuration() -> None:

    n_atoms = 3
    assert basis.index_to_configuration(0, n_atoms) == (0, 0, 0)
    assert basis.index_to_configuration(1, n_atoms) == (1, 0, 0)
    assert basis.index_to_configuration(2, n_atoms) == (0, 1, 0)
    assert basis.index_to_configuration(3, n_atoms) == (1, 1, 0)
    assert basis.index_to_configuration(4, n_atoms) == (0, 0, 1)
    assert basis.index_to_configuration(5, n_atoms) == (1, 0, 1)
    assert basis.index_to_configuration(6, n_atoms) == (0, 1, 1)
    assert basis.index_to_configuration(7, n_atoms) == (1, 1, 1)


def test_n_atoms_must_be_positive() -> None:
    with pytest.raises(ValueError, match="n_atoms must be"):
        basis.index_to_configuration(7, 0)


@pytest.mark.parametrize("index", [-1, 8])
def test_index_out_of_range(index: int) -> None:
    with pytest.raises(ValueError, match="index must be"):
        basis.index_to_configuration(index, 3)


def test_configuration_to_index() -> None:
    assert basis.configuration_to_index((0, 0, 0)) == 0
    assert basis.configuration_to_index((1, 0, 1, 0, 1)) == 21


@pytest.mark.parametrize("n_atoms", [1, 2, 5])
def test_round_trip(n_atoms: int) -> None:
    for index in range(2**n_atoms):
        assert (
            basis.configuration_to_index(basis.index_to_configuration(index, n_atoms))
            == index
        )


def test_empty_configuration() -> None:
    with pytest.raises(ValueError, match="configuration must not be"):
        basis.configuration_to_index(())


@pytest.mark.parametrize("configuration", [(0, 4, 1), (-1, 0, 1)])
def test_excitation_out_of_0_1(configuration: Sequence[int]) -> None:
    with pytest.raises(ValueError, match="value can be 0 or 1"):
        basis.configuration_to_index(configuration)
