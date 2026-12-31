"""Plot the excitation probabilities of the atoms in the ground state.

Left: different detunings Delta, for an odd and an even number of atoms.
Right: different interactions V. The figure is saved to `examples/figures`.

Run from the root of the repository: ``python scripts/plot_ground_state.py``
"""

import os
import string

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

from rydchain.hamiltonian import RydbergChainHamiltonian


def collect_data(
    n_atoms: int,
    Omega: float,
    params: list[tuple[float, float]],
) -> tuple[list[float], list[NDArray[np.float64]]]:
    """Return the ground state energies and excitation probabilities.

    Each element of `params` is one calculation with the values (Delta, V).
    """
    energies = []
    probabilities = []
    for Delta, V in params:
        H = RydbergChainHamiltonian(n_atoms, Omega, Delta, V)
        print(
            f"Calculating ground state for N={n_atoms}, Omega = {Omega:.2f}"
            f", Delta = {Delta:.2f}, V = {V:.2f}"
        )
        e0, state = H.ground_state()
        probs = state.excitation_probabilities()
        energies.append(e0)
        probabilities.append(probs)
    print("...done")

    return energies, probabilities


def main(figdir: str) -> None:
    """Calculate the ground states and save the figure to the folder `figdir`."""
    Omega = 1.0
    V = 10.0
    n_atoms = 13
    params = [(Delta, V) for Delta in [-2.0, 0.0, 1.0, 2.0]]
    energies, probabilities = collect_data(n_atoms, Omega, params)
    x = np.arange(1, n_atoms + 1)

    n_atoms = 14
    energies2, probabilities2 = collect_data(n_atoms, Omega, params)
    x2 = np.arange(1, n_atoms + 1)

    n_atoms = 13
    Delta = 3.0
    params3 = [(Delta, V) for V in [0.0, 1.0, 10.0, 200.0, 1000.0]]
    energies3, probabilities3 = collect_data(n_atoms, Omega, params3)
    x3 = np.arange(1, n_atoms + 1)

    fig = plt.figure(figsize=(10, 5), layout="constrained")
    left, right = fig.subfigures(1, 2)  # type: ignore[misc]

    panels = [f"Panel ({p})" for p in string.ascii_lowercase]
    # left: different Delta, odd and even number of atoms
    axes = left.subplots(2, 1, sharey=True)
    chains = [(x, probabilities), (x2, probabilities2)]
    ip = 0
    for ax, (xs, probs_list) in zip(axes, chains, strict=True):
        for (Delta, _), probs in zip(params, probs_list, strict=True):
            ax.plot(xs, probs, "o-", markersize=4, label=rf"$\Delta$ = {Delta:g}")
        ax.set_title(
            f"{panels[ip]}: N = {len(xs)}, V = {V:g}", loc="left", fontsize="small"
        )
        ip += 1
        ax.set_xticks(xs)
        ax.set_ylim(-0.05, 1.05)
    axes[-1].set_xlabel("atom")
    left.supylabel("excitation probability", fontsize="medium")
    handles, labels = axes[0].get_legend_handles_labels()
    left.legend(handles, labels, loc="outside upper center", ncols=4, frameon=False)

    # right: different V
    axes = right.subplots(len(params3), 1, sharex=True, sharey=True)
    for ax, (Delta, V3), probs in zip(axes, params3, probabilities3, strict=True):
        ax.bar(x3, probs)
        ax.set_ylim(0, 1)
        ax.set_title(
            rf"{panels[ip]}: N = {len(x3)}, $\Delta$ = {Delta:g}, V = {V3:g}",
            loc="left",
            fontsize="small",
        )
        ip += 1
    axes[-1].set_xticks(x3)
    axes[-1].set_xlabel("atom")
    right.supylabel("excitation probability", fontsize="medium")

    fig.savefig(os.path.join(figdir, "ground_state.png"), dpi=250)


if __name__ == "__main__":
    figdir = "examples/figures"
    os.makedirs(figdir, exist_ok=True)

    main(figdir)
