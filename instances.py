"""Ising instances on a 2D lattice: planted frustrated loops, whose lowest energy is known.

An instance is an L x L lattice of spins sigma_i = +-1 that wraps around at its edges, with a bond J_ij between some
neighboring spins. Its energy is E = - sum over bonds of J_ij sigma_i sigma_j.

Contents (numpy only)
  Instance          the bonds J, the lowest energy E_gs, and one setting with that energy
  planted_loops     a random instance built from frustrated loops (Hen et al. 2015)
  energy            the Ising energy of a setting of +-1 spins
  has_bond          which spins have at least one bond
"""
from dataclasses import dataclass

import numpy as np


@dataclass(eq=False)        # == is identity: the generated == would compare the arrays and raise
class Instance:
    """A 2D Ising lattice of L x L spins that wraps around at its edges.

    J[0][r, c] is the bond between spin (r, c) and the spin below it, (r + 1, c); J[1][r, c] the bond between (r, c) and
    the spin to its right, (r, c + 1). J > 0 asks the two spins to agree, J < 0 to disagree, J = 0 means no bond.
    """
    J: np.ndarray           # shape (2, L, L)
    E_gs: float             # the lowest possible energy
    solution: np.ndarray    # the planted solution: one +-1 setting with energy E_gs, shape (L, L)

    @property
    def L(self):
        """The lattice size: the instance has L x L spins."""
        return self.J.shape[1]


def energy(sigma, instance):
    """Ising energy of a setting of +-1 spins.

    Args:
        sigma (int array, shape (L, L)): the +-1 spins.
        instance (Instance): the Ising instance.

    Returns:
        float: the energy E = - sum over bonds of J_ij sigma_i sigma_j.
    """
    return -sum((instance.J[d] * sigma * np.roll(sigma, -1, d)).sum() for d in range(2))


def planted_loops(L=16, alpha=0.3, seed=0):
    """Planted frustrated loops (Hen et al. 2015), built as in Sheldon et al. (2019).

    Constructed from round(alpha * L**2) random loops, each at least 6 bonds long, that are added together. Each loop is
    the closed part of a random walk that stops when it first returns to a site it has visited, with no backtracking. At
    most one bond is violated in each loop. By construction, the all +1 state is a ground state. A random relabeling
    (gauge transformation) of the spins hides that solution.

    Args:
        L (int): the lattice size, 3 or more.
        alpha (float): the number of loops per spin.
        seed (int): random seed for the loops and the relabeling.

    Returns:
        Instance: the bonds J, the lowest energy E_gs, and the planted solution.
    """
    if L < 3:
        raise ValueError('L must be at least 3: smaller lattices hold no loop of 6 bonds')
    n_loops = round(alpha * L * L)
    if n_loops < 1:
        raise ValueError(f'alpha: {alpha} gives no loop on a {L} x {L} lattice (round(alpha * L**2) is 0)')
    rng = np.random.default_rng([seed, 11])
    J = np.zeros((2, L, L))
    lengths = []
    for _ in range(n_loops):
        loop = _random_loop(L, rng)
        negative = rng.integers(len(loop))
        for k, site in enumerate(loop):
            d, low = _bond(site, loop[(k + 1) % len(loop)], L)
            J[(d,) + low] += -1.0 if k == negative else 1.0
        lengths.append(len(loop))
    t = rng.choice([-1, 1], size=(L, L))                # the hidden relabeling
    for d in range(2):
        J[d] = J[d] * t * np.roll(t, -1, d)
    instance = Instance(J, float(-sum(n - 2 for n in lengths)), t)
    assert abs(energy(t, instance) - instance.E_gs) < 1e-9
    return instance


def _random_loop(L, rng, lmin=6):
    """A random loop of at least lmin bonds, as a list of sites (r, c): the closed part of a walk."""
    moves = [(1, 0), (-1, 0), (0, 1), (0, -1)]
    while True:
        site = tuple(int(a) for a in rng.integers(L, size=2))
        path, seen, last = [site], {site: 0}, None
        while True:
            move = moves[rng.integers(4)]
            if last is not None and move == (-last[0], -last[1]):      # no step straight back
                continue
            site, last = ((site[0] + move[0]) % L, (site[1] + move[1]) % L), move
            if site in seen:
                loop = path[seen[site]:]                               # keep the closed part
                break
            seen[site] = len(path)
            path.append(site)
        if len(loop) >= lmin:
            return loop


def _bond(a, b, L):
    """The index (d, (r, c)) of the bond between neighboring sites a and b, stored in J[d][r, c]."""
    for d, (p, q) in enumerate(zip(a, b)):
        if p != q:
            return (d, a) if (p + 1) % L == q else (d, b)


def has_bond(instance):
    """Which spins have at least one bond.

    Args:
        instance (Instance): the Ising instance.

    Returns:
        bool array, shape (L * L,): True for each spin that has a bond; spin (r, c) is at index r * L + c.
    """
    on = instance.J != 0
    return (on[0] | on[1] | np.roll(on[0], 1, 0) | np.roll(on[1], 1, 1)).ravel()
