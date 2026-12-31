# rydchain

Ground states and dynamics of Rydberg atom chains in Python with NumPy and SciPy libraries.

`rydchain` simulates a chain of $N$ equally spaced atoms driven by a laser. Each atom
is either in its ground state or in a highly excited Rydberg state, and atoms in the
Rydberg state repel each other. The Hamiltonian, with $\hbar = 1$, is

$$
H = \frac{\Omega}{2} \sum_i \sigma^x_i - \Delta \sum_i n_i
    + \sum_{i<j} \frac{V}{|i-j|^6} \, n_i n_j ,
$$

where $n_i$ is 1 if atom $i$ is in the Rydberg state and 0 otherwise. The parameters are

- $\Omega$: Rabi frequency, the strength of the coupling to the laser,
- $\Delta$: detuning, the laser frequency minus the transition frequency between the ground and Rydberg levels,
- $V$: interaction of two nearest neighbors in the Rydberg state.

## Implementation

- All $2^N$ basis states are included, without further approximations. The Hamiltonian
  is applied without storing its matrix.
- Ground state with a custom implementation of the Lanczos method, with SciPy, or by
  dense diagonalization.
- Time evolution with the Lanczos method.
- The solvers are tested against each other and against analytical results.

## Installation

Python 3.12 or newer is required.

```bash
git clone https://github.com/jdvorakml/rydchain.git
cd rydchain
python3 -m venv .venv && source .venv/bin/activate
pip install .
```

## Usage

```python
from rydchain.hamiltonian import RydbergChainHamiltonian
from rydchain.state import WaveFunction

# Ground state
H = RydbergChainHamiltonian(n_atoms=13, Omega=1.0, Delta=2.0, V=10.0)
energy, ground_state = H.ground_state(method="lanczos")
print(ground_state.excitation_probabilities())

# Time evolution, starting with every second atom excited
H = RydbergChainHamiltonian(n_atoms=5, Omega=1.0, Delta=0.0, V=10.0)
state = WaveFunction.from_configuration([1, 0, 1, 0, 1])
state = H.propagate(state, dt=0.5, nsteps=10)
print(state.excitation_probabilities())
```

## Examples

### Ordered ground states

![Excitation probabilities of the atoms in the ground state](examples/figures/ground_state.png)

The plot above shows the probability that each atom is in the Rydberg state.
The number of atoms $N$ is given above each panel, and $\Omega = 1$ in all of them.

- **Effect of the detuning $\Delta$ (left column):**
  a positive $\Delta$ favors excited atoms, but the interaction $V$ prevents two
  neighbors from being excited together (Rydberg blockade). The result is a pattern
  with every second atom excited (panel a). The chain has inversion symmetry, which
  implies a symmetric excitation pattern. The first and last atoms are more likely to
  be excited because they have only one neighbor. With an even number of atoms, a
  perfectly alternating pattern cannot have both ends excited. It must contain a defect,
  two neighboring atoms in the ground state. The defect can be at different positions,
  which washes out the pattern in the middle and leads to a U shape (panel b).
- **Effect of the interaction strength $V$ (right column):** without interaction,
  all atoms are excited equally (panel c). A stronger
  interaction blocks more distant neighbors too, so that every second, third or fourth
  atom is excited (panels e, f, and g).

The figure is created by [plot_ground_state.py](scripts/plot_ground_state.py). It needs
Matplotlib, which is installed with the development tools.

## Development

```bash
pip install -e . --group dev

pytest
mypy
ruff check .
ruff format --check .
```

## License

[MIT](LICENSE)
