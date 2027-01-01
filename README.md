# rydchain
[![CI](https://github.com/jdvorakml/rydchain/actions/workflows/ci.yml/badge.svg)](https://github.com/jdvorakml/rydchain/actions/workflows/ci.yml)

Ground states and dynamics of Rydberg atom chains in Python with NumPy and SciPy.

`rydchain` simulates a chain of $N$ equally spaced atoms driven by a laser. Each atom
is either in its ground state or in a highly excited Rydberg state, and atoms in the
Rydberg state repel each other. Such chains were studied in an experiment with up to 51
atoms ([Bernien et al., Nature 551, 579 (2017)](https://doi.org/10.1038/nature24622)).
The Hamiltonian, with $\hbar = 1$, is

```math
H = \frac{\Omega}{2} \sum_i \sigma^x_i - \Delta \sum_i n_i
    + \sum_{i \lt j} \frac{V}{|i-j|^6} \, n_i n_j ,
```

where $n_i$ is 1 if atom $i$ is in the Rydberg state and 0 otherwise. The parameters are

- $\Omega$: Rabi frequency, the strength of the coupling to the laser,
- $\Delta$: detuning, the laser frequency minus the transition frequency between the
  ground and Rydberg levels,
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
  with every second atom excited (panel a). At resonance ($\Delta = 0$), excited atoms
  are not favored, and the probability is almost constant except near the ends. The
  atom chain has inversion symmetry, which implies a symmetric excitation pattern. The
  first and last atoms are more likely to be excited because they have only one neighbor.
  With an even number of atoms, a perfectly alternating pattern cannot have both ends
  excited. It must contain a defect, two neighboring atoms in the ground state. The
  defect can be at different positions, which washes out the pattern in the middle and
  leads to a U shape (panel b).
- **Effect of the interaction strength $V$ (right column):** without interaction,
  all atoms are excited equally (panel c). A stronger interaction blocks more
  distant neighbors too, so that every second, third, or fourth atom is excited (panels e, f, and g).

The figure is created by [plot_ground_state.py](scripts/plot_ground_state.py).

### Dynamics after a quench

![Excitation probabilities of the atoms in time](examples/figures/quench.png)

The laser is suddenly turned on, in resonance with the atoms ($\Delta = 0$). The plot
shows how the excitation probability of each atom changes in time, for 13 atoms with
$\Omega = 1$ and $V = 10$. The two panels differ only in the initial state.

- **All atoms in the ground state (panel a):** all atoms start to be excited at once,
  but the blockade does not allow it for two neighbors. The oscillations die out quickly,
  and the probabilities stay close to 0.27, or 0.4 for the first and last atom.
- **Every second atom excited (panel b):** the pattern comes from the blockade. As the
  excited atoms return to the ground state, their neighbors can get excited. The pattern
  is inverted at $t \approx 5$ and returns at $t \approx 9$. This repeats and fades
  slowly. Such oscillations were also observed in the experiment with 51 atoms
  ([Bernien et al., 2017](https://doi.org/10.1038/nature24622)).

The figure is created by [plot_quench.py](scripts/plot_quench.py).

### Preparing the ordered state with a slow sweep

![Excitation probabilities of the atoms during a sweep of the detuning](examples/figures/sweep.png)

The ordered state can be prepared by changing the laser slowly. All atoms start in the
ground state, which is the lowest energy state at negative $\Delta$. The detuning is then
increased to positive values, where the pattern with every second atom excited has the
lowest energy. The plot shows the pulse (top) and the excitation
probabilities of 13 atoms with $V = 10$ (bottom).

- **Slow sweep (panels a and c):** the atoms mostly follow the state with the lowest
  energy, and the pattern appears when $\Delta$ becomes positive. It is strongest at the
  ends of the chain.
- **Fast sweep (panels b and d):** the same pulse, but 4 times shorter. The atoms cannot
  follow, and there is almost no pattern in the middle of the chain.

The experiment with 51 atoms
([Bernien et al., 2017](https://doi.org/10.1038/nature24622)) used a similar sweep to
prepare the ordered state.

The Hamiltonian now depends on time. In each short time step, it is replaced by its value
in the middle of the step.

The figure is created by [plot_sweep.py](scripts/plot_sweep.py).

The packages needed for the plots are installed with the development tools.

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
