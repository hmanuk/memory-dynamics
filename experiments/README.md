# Experiments

Work in progress built on the demo's scripts. Each experiment is a notebook with its own script beside it, and both may still change.

| Experiment | Files | What it does |
|---|---|---|
| Avalanches | `avalanches.ipynb`, `avalanches.py` | Bursts of sign changes: their sizes, their reach, and their energy. |

## How this folder works

- The demo in the repository's root does not use anything in this folder, and its scripts are not changed for an experiment.
- A notebook here uses the root's scripts by putting the root on `sys.path` in its first cell:

```python
import sys
sys.path.insert(0, '..')    # the repository's root
import instances, dynamics
import avalanches           # the script beside the notebook
```

- `..` is taken from the folder Python is started in. Jupyter starts a notebook in the notebook's own folder, so a notebook here needs nothing more; a plain Python session has to be started in this folder.
- A script here needs a name that no script in the root has, since the root comes first on `sys.path`.
- An experiment's figures are drawn in its own script, with the style imported from the root's `plotting.py`, and saved to `media/` in this folder.
- To add an experiment: a notebook and a script of the same name, figures named after it, and a row and a section in this file. The root's `requirements.txt` covers this folder.

## Avalanches

Spins often change sign in bursts that pass from spin to spin along the bonds. `avalanches.ipynb` finds these avalanches, following the definition of Sipling, Zhang & Di Ventra (2025), and measures their sizes, how far they reach across the lattice, and what they do to the energy.

<p align="center"><img src="media/avalanche.png" width="960" alt="One of the largest avalanches of the demo notebook's first run, drawn on the lattice; on the right the energy and the size of every avalanche over simulation time"></p>

**a)** One of the two largest avalanches of the demo notebook's first run: 15 spins change sign within a simulation time of 12. The large dots are its spins, darker the later they first change sign; here a dark ring marks only the first of them. An orange glow marks the bonds that were violated just before it started. The line above the lattice gives the window $w$, the simulation time $t_0$ of the avalanche's first sign change, its size $n$, its reach $r$ (the largest lattice distance from its first spin to another of its spins), and the energy change $\Delta E$ it makes.

**b)** The energy above the ground state. **c)** The size $n$ of every avalanche at the simulation time it starts. The dashed line marks the avalanche of a.

From this folder:

```python
import sys
sys.path.insert(0, '..')    # the repository's root
import instances, dynamics, avalanches

# The first run of the demo notebook
instance = instances.planted_loops(L=16, alpha=0.3, seed=0)
result = dynamics.run(instance)
# Every sign change after simulation time t = 60 (this leaves out the first descent from the random start)
flips = avalanches.flips(instance, result, after_t=60)
# The avalanches they form: sign changes linked along bonds, at most w apart in simulation time
found = avalanches.find(instance, flips, w=5)
# Plot one of the largest, and the sizes of all of them
avalanches.show_run(instance, result, flips, found)
```

Reference:

- Sipling C., Zhang Y.-H., Di Ventra M. (2025). Memory-induced long-range order in dynamical systems. *Phys. Rev. E* 112,
  014124. [doi:10.1103/vwk9-79f7](https://doi.org/10.1103/vwk9-79f7),
  [arXiv:2405.06834](https://arxiv.org/abs/2405.06834)
