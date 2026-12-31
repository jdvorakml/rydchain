"""Plot the excitation probabilities of the atoms in time after a quench.

The laser is suddenly turned on, in resonance with the atoms (Delta = 0). The two
panels show two initial states: all atoms in the ground state, and every second atom
excited. The figure is saved to `examples/figures`.

Run from the root of the repository: ``python scripts/plot_quench.py``
"""

import os

import colorcet
import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

from rydchain.hamiltonian import RydbergChainHamiltonian
from rydchain.state import WaveFunction


def collect_data(
    H: RydbergChainHamiltonian, state: WaveFunction, dt: float, nsteps: int
) -> NDArray[np.float64]:
    """Return the excitation probabilities, one row for each time."""
    probs = [state.excitation_probabilities()]
    for i in range(nsteps):
        if (i + 1) % 10 == 0:
            print(f"{i + 1}/{nsteps} steps done")
        state = H.propagate_one_step(state, dt)
        probs.append(state.excitation_probabilities())
    return np.array(probs)


def main(figdir: str) -> None:
    """Propagate both initial states and save the figure to the folder `figdir`."""
    Omega = 1.0
    V = 10.0
    Delta = 0.0
    n_atoms = 13
    dt = 0.25
    nsteps = 120

    atoms = np.arange(1, n_atoms + 1)
    H = RydbergChainHamiltonian(n_atoms, Omega, Delta, V)

    times = dt * np.arange(nsteps + 1)
    # first case - all atoms are in the ground state before the laser is turned on
    psi0 = WaveFunction.from_configuration([0 for _ in range(n_atoms)])
    probs2D = collect_data(H, psi0, dt, nsteps)

    # second case - every other atom excited
    configuration = [1 - i % 2 for i in range(n_atoms)]
    print(configuration)
    psi0_2 = WaveFunction.from_configuration(configuration)
    probs2D_2 = collect_data(H, psi0_2, dt, nsteps)

    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(8, 5), layout="constrained")
    panels = [
        ("Panel (a): all atoms in the ground state at t = 0", probs2D),
        ("Panel (b): every second atom excited at t = 0", probs2D_2),
    ]
    for ax, (title, probs) in zip(axes, panels, strict=True):
        im = ax.pcolormesh(
            times,
            atoms,
            probs.T,
            vmin=0,
            vmax=1,
            shading="nearest",
            cmap=colorcet.cm["linear_worb_100_25_c53"],
        )
        ax.set_title(title, loc="left", fontsize="small")
        ax.set_yticks(atoms[::2])
        ax.set_ylabel("atom")
    axes[-1].set_xlabel(r"time ($1/\Omega$)")
    fig.colorbar(im, ax=axes, label="excitation probability")

    fig.savefig(os.path.join(figdir, "quench.png"), dpi=250)


if __name__ == "__main__":
    figdir = "examples/figures"
    os.makedirs(figdir, exist_ok=True)

    main(figdir)
