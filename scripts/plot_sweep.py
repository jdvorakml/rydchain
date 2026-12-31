"""Plot the excitation probabilities of the atoms during a sweep of the detuning.

All atoms start in the ground state. The laser is turned on, its detuning Delta changes
from negative to positive values, and the laser is turned off. The two columns show a
slow and a fast sweep, with the pulse on top and the atoms below. The figure is saved to
`examples/figures`.

Run from the root of the repository: ``python scripts/plot_sweep.py``
"""

import os

import colorcet
import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

from rydchain.hamiltonian import RydbergChainHamiltonian
from rydchain.state import WaveFunction


def pulse(t: float, t_total: float) -> tuple[float, float]:
    """Return Omega and Delta at the time t."""
    ramp = 0.1 * t_total
    Omega = min(1.0, t / ramp, (t_total - t) / ramp)
    x = min(max((t - ramp) / (t_total - 2 * ramp), 0.0), 1.0)
    Delta = -3.0 + 6.0 * x
    return Omega, Delta


def collect_data(
    n_atoms: int,
    state: WaveFunction,
    dt: float,
    nsteps: int,
    V: float,
) -> NDArray[np.float64]:
    """Return the excitation probabilities, one row for each time."""
    probs = [state.excitation_probabilities()]
    t_total = dt * nsteps
    for i in range(nsteps):
        if (i + 1) % 10 == 0:
            print(f"{i + 1}/{nsteps} steps done")

        # The Hamiltonian depends on time. The time-ordered exponential over one step
        # is approximated by the midpoint rule, exp(-i * H(t + dt/2) * dt).
        Omega, Delta = pulse((i + 0.5) * dt, t_total)
        H = RydbergChainHamiltonian(n_atoms, Omega, Delta, V)
        state = H.propagate_one_step(state, dt)
        probs.append(state.excitation_probabilities())
    return np.array(probs)


def main(figdir: str) -> None:
    """Calculate both sweeps and save the figure to the folder `figdir`."""
    V = 10.0
    n_atoms = 13
    dt = 0.05
    sweeps = [("slow", 40.0), ("fast", 10.0)]  # name, total time

    atoms = np.arange(1, n_atoms + 1)
    psi0 = WaveFunction.from_configuration([0] * n_atoms)

    fig, axes = plt.subplots(
        2,
        2,
        sharex="col",
        sharey="row",
        figsize=(10, 5),
        height_ratios=[1, 2],
        layout="constrained",
    )
    for i, (name, t_total) in enumerate(sweeps):
        print(f"Calculating the {name} sweep")
        nsteps = round(t_total / dt)
        times = dt * np.arange(nsteps + 1)
        probs = collect_data(n_atoms, psi0, dt, nsteps, V)
        print("At the end:", probs[-1].round(2))

        # the pulse
        ax = axes[0, i]
        Omegas, Deltas = zip(*[pulse(t, t_total) for t in times], strict=True)
        ax.plot(times, Omegas, label=r"$\Omega$")
        ax.plot(times, Deltas, label=r"$\Delta$")
        ax.axhline(0.0, color="gray", linewidth=0.5)
        ax.set_yticks([-3, 0, 3])
        ax.set_title(
            f"Panel ({'ab'[i]}): pulse of the {name} sweep",
            loc="left",
            fontsize="small",
        )

        # excitation probabilities
        ax = axes[1, i]
        im = ax.pcolormesh(
            times,
            atoms,
            probs.T,
            vmin=0,
            vmax=1,
            shading="nearest",
            cmap=colorcet.cm["linear_worb_100_25_c53"],
        )
        ax.set_title(
            f"Panel ({'cd'[i]}): atoms during the {name} sweep",
            loc="left",
            fontsize="small",
        )
        ax.set_yticks(atoms[::2])
        ax.set_xlim(0.0, t_total)
        ax.set_xlabel(r"time ($1/\Omega_\mathrm{max}$)")

    axes[0, 0].set_ylabel(r"$\Omega$, $\Delta$")
    axes[0, 0].legend(frameon=False, loc="lower right", ncols=2)
    axes[1, 0].set_ylabel("atom")
    fig.colorbar(im, ax=axes[1, :], label="excitation probability")

    fig.savefig(os.path.join(figdir, "sweep.png"), dpi=250)


if __name__ == "__main__":
    figdir = "examples/figures"
    os.makedirs(figdir, exist_ok=True)

    main(figdir)
