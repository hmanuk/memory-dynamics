"""Memory dynamics: the simplified memcomputing model of Sheldon, Traversa & Di Ventra (Phys. Rev. E 100, 053311, 2019).

Each Ising spin sigma_i = +-1 becomes a continuous spin s_i in [-1, 1], read out by its sign, and each bond gets a
memory x_ij in [0, 1]:

    ds_i/dt  = sum_j [ J_ij x_ij s_j - (1/2) (1 - x_ij) |J_ij| (s_i - sgn(J_ij) s_j) ]
    dx_ij/dt = beta x_ij (1 - x_ij) ( |J_ij| C_ij - gamma ),      C_ij = (1 - sgn(J_ij) s_i s_j) / 2

Contents
  run               memory dynamics on an instance, recorded over simulation time
  signs             the +-1 spins that continuous spins stand for
"""
import numpy as np

from instances import energy


def signs(s):
    """The +-1 spins that continuous spins stand for.

    Args:
        s (float array, any shape): continuous spins.

    Returns:
        int array, same shape as s: their signs, +-1, with sgn(0) = +1.
    """
    return np.where(s >= 0, 1, -1)


def _rhs(s, x, J, beta, gamma):
    """The right-hand sides ds/dt and dx/dt of the two equations in the module docstring."""
    ds, dx = np.zeros_like(s), np.empty_like(x)
    for d in range(2):
        Jd, abs_J, sign_J = J[d], np.abs(J[d]), np.sign(J[d])
        sj = np.roll(s, -1, d)                              # the neighbor across each bond
        xd = x[d]
        gradient, rigidity = Jd * xd, 0.5 * (1 - xd) * abs_J
        ds += gradient * sj - rigidity * (s - sign_J * sj)                    # the force on spin (r, c) ...
        ds += np.roll(gradient * s - rigidity * (sj - sign_J * s), 1, d)      # ... and on its neighbor across the bond
        dx[d] = beta * xd * (1 - xd) * (0.5 * abs_J * (1 - sign_J * s * sj) - gamma)
    return ds, dx


def run(instance, beta=1 / 518, gamma=0.7, memory_init=0.99, seed=0, max_t=40_000, record_every_t=1.0, dt=0.1):
    """Memory dynamics on an instance.

    Args:
        instance (Instance): the Ising instance.
        beta (float): the memory's rate (beta = 0 freezes every memory).
        gamma (float): the memory's tolerance: a bond's memory rises while |J_ij| C_ij > gamma, and sinks otherwise.
        memory_init (float): every memory's value at t = 0, strictly between 0 and 1.
        seed (int): sets the random continuous spins at t = 0, each uniform in [-1, 1].
        max_t (float): the simulation time at which the run gives up; it stops earlier at its first ground state
            (checked every 1/dt time steps and at every record).
        record_every_t (float): the simulation time between records, rounded to whole time steps, plus a record
            at the end.
        dt (float): the Euler time step.

    Returns:
        dict:
            t (float array, shape (records,)): the simulation time of each record, from 0 to t_end.
            E (float array, shape (records,)): the energy above the ground state at each record.
            s (float array, shape (records, L, L)): the continuous spins.
            x (float array, shape (records, 2, L, L)): the memories, laid out as J (0 where there is no bond).
            solved (bool): whether the run reached a ground state.
            t_end (float): the simulation time at which the run stopped.
            beta, gamma, memory_init, seed, max_t, record_every_t, dt: the settings.
    """
    if not 0 < memory_init < 1:
        raise ValueError('memory_init: give a value strictly between 0 and 1 (a memory at 0 or 1 never moves)')
    if not dt > 0:
        raise ValueError('dt: give a time step above 0')
    if not max_t >= 0:
        raise ValueError('max_t: give a simulation time of 0 or more')
    if not record_every_t > 0:
        raise ValueError('record_every_t: give a simulation time above 0')
    L = instance.L
    rng = np.random.default_rng([seed, 1])
    s = rng.uniform(-1, 1, (L, L))
    mask = (instance.J != 0).astype(float)
    x = memory_init * mask                              # a missing bond has no memory, and x stays 0 there
    # time steps between ground-state checks, and between records
    check, keep = max(1, round(1.0 / dt)), max(1, round(record_every_t / dt))
    t, E, ss, xs = [], [], [], []
    solved, steps = False, int(round(max_t / dt))
    for n in range(steps + 1):
        if n % check == 0 or n % keep == 0 or n == steps:
            e = energy(signs(s), instance) - instance.E_gs
            solved = bool(e <= 1e-9)
            if n % keep == 0 or solved or n == steps:
                t.append(float(n * dt))
                E.append(e)
                ss.append(s.astype(np.float32))
                xs.append(x.astype(np.float32))
            if solved or n == steps:
                break
        ds, dx = _rhs(s, x, instance.J, beta, gamma)
        s, x = np.clip(s + dt * ds, -1, 1), np.clip(x + dt * dx, 0, mask)
    return dict(t=np.array(t), E=np.array(E), s=np.array(ss), x=np.array(xs), solved=solved, t_end=t[-1],
                beta=beta, gamma=gamma, memory_init=memory_init, seed=seed, max_t=max_t, record_every_t=record_every_t,
                dt=dt)
