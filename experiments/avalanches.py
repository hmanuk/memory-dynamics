"""Avalanches: bursts of sign changes that pass from spin to spin during a run of memory dynamics.

Two sign changes are linked if they are at most a window w apart in simulation time and are on the same spin or on two
spins that share a bond. An avalanche is a set of sign changes connected by such links, and its size n counts each of
its spins once. This follows Sipling, Zhang & Di Ventra (Phys. Rev. E 112, 014124, 2025), with bonds in place of
lattice neighbors. The window is a choice, and the sizes depend on it: compare several, next to `shuffled`.

This is an experiment built on the scripts in the repository's root (dynamics.py and plotting.py). Put the root on
sys.path before importing this script, as the first cell of avalanches.ipynb does.

Contents
  flips             every sign change of a run: its simulation time, its spin, and the energy change it makes
  find              the avalanches that those sign changes form
  shuffled          the same sign changes with their spins shuffled: the avalanches that chance alone makes
  size_distribution P(n), the share of avalanches at each size, on logarithmic bins
  show_run          Figure: one avalanche on the lattice, and the energy and every avalanche's size over the run
  show_statistics   Figure: the sizes, reach, and energy changes of the avalanches of many runs
"""
from numbers import Integral

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgba
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, NullFormatter, NullLocator

from dynamics import signs
# the demo's style, its lattice picture, and the helpers its own figures are drawn with
from plotting import (AQUA, AXIS, ENERGY_LABEL, GRID, INK, INK2, MUTED, STYLE, SURFACE, WIDTH, Lattice, _colorbar,
                      _energy_axis, _glow_handle, _legend, _num, _save)

# ---------------------------------------------------------------------- finding avalanches


def _neighbors(instance):
    """For each spin (flat index), the spins it shares a bond with, and the strengths of those bonds."""
    L, J = instance.L, instance.J
    index = np.arange(L * L).reshape(L, L)
    spins, bonds = [[] for _ in range(L * L)], [[] for _ in range(L * L)]
    for d in range(2):
        on = J[d] != 0
        for p, q, j in zip(index[on].tolist(), np.roll(index, -1, d)[on].tolist(), J[d][on].tolist()):
            spins[p].append(q)
            bonds[p].append(j)
            spins[q].append(p)
            bonds[q].append(j)
    return spins, bonds


def flips(instance, result, after_t=60.0):
    """Every sign change of a run, read off its records (result: the output of dynamics.run on this instance).

    after_t         sign changes up to this simulation time are left out; the default skips the first descent from the
                    random start at the default settings

    A sign change is seen when a spin's sign differs between two consecutive records, and it gets the simulation time
    of the later one. So a spin that changes sign and changes back between two records is missed, and times are sharp
    only to the simulation time between records. At the default settings, records 1.0 apart (the default of
    dynamics.run) miss no sign change after the first descent in the runs we checked; what they do to the window is
    said in `find`.

    Returns a dict of arrays with one entry per sign change, in order of simulation time: t (the simulation time of the
    record that first shows it), spin (the flat index r * L + c of the spin), and dE (the change of the Ising energy it
    makes, with the changes of one record applied in order of spin), plus the setting after_t and the lattice size L."""
    if result['s'].shape[1:] != instance.J.shape[1:]:
        raise ValueError('result: give a run of this instance (the lattices differ in size)')
    up = result['s'].reshape(len(result['s']), -1) >= 0                 # the sign of every spin at every record
    record, spin = np.nonzero(up[1:] != up[:-1])
    t = result['t'][1:][record]
    spins, bonds = _neighbors(instance)
    now, dE = signs(result['s'][0]).ravel().tolist(), np.zeros(len(t))
    for i, p in enumerate(spin.tolist()):
        dE[i] = 2 * now[p] * sum(j * now[q] for q, j in zip(spins[p], bonds[p]))
        now[p] = -now[p]
    keep = t > after_t + 1e-9                       # 1e-9: record times are sums of time steps, a hair off
    return dict(t=t[keep], spin=spin[keep], dE=dE[keep], after_t=after_t, L=instance.L)


def find(instance, flips, w=5.0):
    """The avalanches of a run: sets of sign changes that are close in space and in simulation time.

    flips           the sign changes, as `flips` or `shuffled` returns them
    w               the window: the longest simulation time between two linked sign changes

    Two sign changes are linked if they are at most w apart and are on the same spin or on two spins that share a bond.
    An avalanche is a set of sign changes connected by such links. No window stood out as the natural one in our runs:
    a longer window joins avalanches together, so compare several. The times are those of the records, so w is sharp
    only to the simulation time between records: for a window near that, record the run more finely. A run cuts its
    last avalanche short where it stops, and after_t can cut the first.

    Returns a dict with one entry per avalanche, in order of their first sign change:
      t         the simulation time of its first sign change
      duration  the simulation time from its first sign change to its last
      size      n, the number of different spins that change sign
      reach     r, the largest distance from its first spin to another of its spins, in lattice steps (rows plus
                columns, the short way around the edges); its first spin is that of its first sign change in `flips`,
                which for the output of avalanches.flips is the lowest index if several change sign in one record
      dE        the change of the Ising energy that its sign changes make together
      flips     a list: for each avalanche, the indices of its sign changes in `flips`, in order of simulation time
    and the settings w and L."""
    if not w >= 0:
        raise ValueError('w: give a simulation time of 0 or more')
    t, spin, dE = np.asarray(flips['t'], float), np.asarray(flips['spin'], int), np.asarray(flips['dE'], float)
    L = instance.L
    if np.any(np.diff(t) < 0):
        raise ValueError('flips: give the sign changes in order of simulation time, as avalanches.flips returns them')
    if flips.get('L', L) != L or (len(spin) and not 0 <= spin.min() <= spin.max() < L * L):
        raise ValueError('flips: give the sign changes of a run of this instance (the lattices differ in size)')
    spins, _ = _neighbors(instance)
    parent = list(range(len(t)))                    # union-find over the sign changes

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    latest = {}                                     # each spin's latest sign change so far
    for i, (when, p) in enumerate(zip(t.tolist(), spin.tolist())):
        for q in [p] + spins[p]:
            j = latest.get(q)
            # linking to the latest is enough: an earlier one inside the window is linked to it already
            if j is not None and when - t[j] <= w + 1e-9:       # 1e-9: as in flips
                a, b = root(i), root(j)
                parent[max(a, b)] = min(a, b)       # the root of a set is its first sign change
        latest[p] = i
    roots = np.array([root(i) for i in range(len(t))], int)
    order = np.argsort(roots, kind='stable')        # avalanches in order of their first sign change
    starts = np.flatnonzero(np.r_[True, roots[order][1:] != roots[order][:-1]]) if len(t) else np.zeros(0, int)
    members = np.split(order, starts[1:]) if len(t) else []
    out = dict(t=[], duration=[], size=[], reach=[], dE=[])
    for m in members:
        row, col = np.divmod(np.unique(spin[m]), L)
        d_row, d_col = np.abs(row - spin[m[0]] // L), np.abs(col - spin[m[0]] % L)
        out['t'].append(t[m[0]])
        out['duration'].append(t[m[-1]] - t[m[0]])
        out['size'].append(len(row))
        out['reach'].append(int((np.minimum(d_row, L - d_row) + np.minimum(d_col, L - d_col)).max()))
        out['dE'].append(dE[m].sum())
    out = {key: np.array(value, int if key in ('size', 'reach') else float) for key, value in out.items()}
    return dict(out, flips=members, w=w, L=L)


def shuffled(flips, seed=0):
    """The same sign changes with their spins shuffled among them (seed: of the shuffle). Every sign change keeps its
    simulation time, and every spin keeps how often it changes sign, but which spins change sign together is left to
    chance. The avalanches that `find` makes of these are the ones that chance alone links at that window. dE has no
    meaning here and is NaN."""
    spin = np.random.default_rng([seed, 2]).permutation(np.asarray(flips['spin']))
    return dict(flips, spin=spin, dE=np.full(len(spin), np.nan))


def size_distribution(sizes, bins_per_decade=5):
    """P(n) of avalanche sizes (whole numbers, 1 or more) on logarithmic bins of whole numbers: about bins_per_decade
    of them for each factor of 10 in size, and fewer among the smallest sizes, where edges that round to the same whole
    number merge.

    Returns two arrays, one entry per bin that holds an avalanche: the geometric middle of the bin's sizes, and the
    share of all avalanches in the bin divided by the number of sizes it covers (with the default bins, P at n = 1 is
    the share of size 1)."""
    if not bins_per_decade > 0:
        raise ValueError('bins_per_decade: give a number above 0')
    sizes = np.asarray(sizes)
    if not len(sizes):
        return np.zeros(0), np.zeros(0)
    if sizes.min() < 1:
        raise ValueError('sizes: give whole numbers, 1 or more')
    # bin edges at whole numbers, the last one above the largest size
    decades = np.arange(0, np.log10(sizes.max() + 1) + 1 / bins_per_decade, 1 / bins_per_decade)
    edges = np.unique(np.round(10 ** decades).astype(int))
    counts, _ = np.histogram(sizes, edges)
    lo, hi = edges[:-1], edges[1:] - 1              # a bin holds the whole numbers lo .. hi
    full = counts > 0
    return np.sqrt(lo * hi)[full], (counts / (hi - lo + 1) / len(sizes))[full]


# ---------------------------------------------------------------------- figures

AVALANCHE_CMAP = LinearSegmentedColormap.from_list('avalanche', ['#bfe8d6', AQUA, '#0b5a41'])
AVALANCHE_DARK = AVALANCHE_CMAP(0.85)   # lines and marks
TOP_BIN = 33                            # in the energy panel, avalanches of this size or more share one bar


def _stack(found, key):
    """One array of `key` over a list of avalanches.find outputs (at least one)."""
    return np.concatenate([np.asarray(one[key]) for one in found])


def _by_window(found):
    """The outputs of avalanches.find (one, or a list of them) grouped by their window: {w: [output, ...]}, sorted."""
    groups = {}
    for one in ([found] if isinstance(found, dict) else found):
        groups.setdefault(one['w'], []).append(one)
    return dict(sorted(groups.items()))


def _count_ticks(ax, axis, lo, hi):
    """Label a logarithmic axis ('x' or 'y') of whole numbers at 1, 2, 5, 10, 20, 50, ... between lo and hi, or at
    every whole number if the axis ends below 10."""
    steps = (1, 2, 5) if hi >= 10 else range(1, 10)
    ticks = [m * 10 ** k for k in range(10) for m in steps if lo <= m * 10 ** k <= hi]
    getattr(ax, f'set_{axis}ticks')(ticks, [f'{tick:,}' for tick in ticks])
    getattr(ax, f'{axis}axis').set_minor_locator(NullLocator())


def show_run(instance, result, flips, found, which=None, path=None):
    """One run's avalanches: (a) one avalanche on the lattice (default: the largest, and the first of those if several
    tie; `which` picks another by its index in `found`), and over simulation time (b) the energy and (c) the size n of
    every avalanche, drawn at the simulation time t_0 of its first sign change, with a dashed line at the avalanche of
    a.

    In a, the large dots are the avalanche's spins, darker the later they first change sign (the scale ends at its last
    sign change), with a dark ring on the first; an orange glow marks the bonds that are violated at the record before
    t_0. The lattice wraps around, so an avalanche can leave at one edge and come back in at the opposite one. The line
    above the lattice gives the window w, t_0, the size n, the reach r, and the energy change (left out for shuffled
    sign changes).

    flips, found: the outputs of avalanches.flips(instance, result) and avalanches.find(instance, flips)."""
    if not isinstance(found, dict):
        raise ValueError('found: give one output of avalanches.find, not a list of them')
    if not result['s'].shape[1] == found['L'] == instance.L:
        raise ValueError('instance, result, found: give a run of this instance and its avalanches (the lattices differ '
                         'in size)')
    if not len(found['size']):
        raise ValueError(f"found holds no avalanche: this run has no sign change after t = {flips['after_t']:,.10g}")
    if sum(len(members) for members in found['flips']) != len(flips['t']):
        raise ValueError('flips, found: give the sign changes of a run and the avalanches found from them')
    if which is None:
        which = int(np.argmax(found['size']))
    elif not (isinstance(which, Integral) and not isinstance(which, bool) and 0 <= which < len(found['size'])):
        raise ValueError(f"which: give an avalanche's index in found, 0 to {len(found['size']) - 1:,}")
    members = found['flips'][which]
    t_0, duration = found['t'][which], found['duration'][which]
    spin, first = np.unique(flips['spin'][members], return_index=True)     # each spin, at its first sign change
    delay = (flips['t'][members] - t_0)[first]
    before = max(int(np.searchsorted(result['t'], t_0 - 1e-9)) - 1, 0)      # the record before its first sign change
    head = [rf'$w = {_num(found["w"])}$', rf'$t_0 = {_num(t_0)}$', rf'$n = {_num(int(found["size"][which]))}$',
            rf'$r = {_num(int(found["reach"][which]))}$']
    if np.isfinite(found['dE'][which]):                                     # not for shuffled sign changes
        head.append(rf'$\Delta E = {_num(round(found["dE"][which]))}$')
    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(9.6, 4.6))
        ax_l = fig.add_axes([0.005, 0.1, 0.44, 0.78])
        view = Lattice(ax_l, instance, size=1.35).update(result['s'][before])
        inside, origin = np.zeros(instance.L ** 2, bool), np.zeros(instance.L ** 2, bool)
        inside[spin], origin[flips['spin'][members[0]]] = True, True
        inside, origin = inside[view.bonded], origin[view.bonded]
        shade = np.zeros(instance.L ** 2)
        shade[spin] = delay
        norm = Normalize(0, max(duration, 1e-9))
        view.nodes.set_array(None)                              # dots: colored by hand, not by the spin colormap
        view.nodes.set_facecolors(np.where(inside[:, None], AVALANCHE_CMAP(norm(shade[view.bonded])), to_rgba(AXIS)))
        # the avalanche's dots stay large on big lattices, where the lattice's own dots shrink
        view.nodes.set_sizes(np.where(inside, max(view.node, 30), 0.22 * view.node))
        view.nodes.set_edgecolors(np.where(origin[:, None], to_rgba(INK), to_rgba(SURFACE)))
        view.nodes.set_linewidths(np.where(origin, view.ring, np.where(inside, view.edge, 0)))
        fig.text(0.015, 0.93, r'$\mathbf{a}$   ' + '      '.join(head), fontsize=10.5, color=INK)
        if duration > 0:
            _colorbar(fig, ScalarMappable(norm, AVALANCHE_CMAP), [0.03, 0.055, 0.13, 0.014], r'$t - t_0$',
                      [0, duration], label_on_top=True, ticksize=8)
        ax_k = fig.add_axes([0.2, 0.03, 0.24, 0.07])            # the key to the lattice's two marks
        ax_k.axis('off')
        ring = Line2D([], [], ls='none', marker='o', ms=np.clip(view.node ** 0.5, 5, 8), mfc=AVALANCHE_CMAP(0.0),
                      mec=INK, mew=np.clip(view.ring, 0.9, 1.4))
        _legend(ax_k, [(ring, 'first sign flip'), (_glow_handle(view, AXIS), r'violated bond before $t_0$')],
                loc='center left', borderaxespad=0, fontsize=8)
        ax_E = fig.add_axes([0.55, 0.57, 0.43, 0.34])
        ax_n = fig.add_axes([0.55, 0.12, 0.43, 0.34], sharex=ax_E)
        _energy_axis(ax_E, result['t'], result['E'])
        plt.setp(ax_E.get_xticklabels(), visible=False)
        ax_E.set_ylabel(ENERGY_LABEL)
        ax_E.set_title(r'$\mathbf{b}$')
        ax_n.vlines(found['t'], 0, found['size'], color=AVALANCHE_DARK, lw=0.7)
        ax_n.plot(t_0, found['size'][which], 'o', ms=4.5, color=AVALANCHE_DARK, mec=INK, mew=0.9, zorder=5,
                  clip_on=False)
        ax_n.set(xlabel=r'$t$', ylabel=r'$n$', ylim=(0, 1.12 * found['size'].max()))
        ax_n.set_title(r'$\mathbf{c}$')
        ax_n.yaxis.set_major_locator(MaxNLocator(5, integer=True))
        ax_n.grid(axis='y', color=GRID, lw=0.6)
        ax_n.set_axisbelow(True)
        for ax in (ax_E, ax_n):
            ax.axvline(t_0, color=INK, lw=0.7, ls=(0, (3, 3)), alpha=0.55, zorder=4)
            ax.yaxis.set_label_coords(-0.1, 0.5)
        _save(fig, path)
        plt.show()


def _size_bins(top, widest=None):
    """Bins of avalanche sizes that double in width, up to `top`: (1, 1), (2, 2), (3, 4), (5, 8), ... With `widest`,
    the bin that starts there also takes every larger size."""
    bins, lo, hi = [(1, 1)], 2, 2
    while lo <= top:
        if widest is not None and lo >= widest:
            bins.append((lo, max(top, hi)))
            break
        bins.append((lo, hi))
        lo, hi = hi + 1, 2 * hi
    return bins


def _along(ax, x, y, k, text):
    """Write text just above the line through (x, y), centered on its point k and turned to follow it, unless that
    point is outside the axes. Call this once the axes have their scales and limits."""
    (x0, y0), here, (x1, y1) = ax.transData.transform([(x[k - 1], y[k - 1]), (x[k], y[k]), (x[k + 1], y[k + 1])])
    if ax.bbox.contains(*here):
        ax.text(x[k], y[k], text, rotation=np.degrees(np.arctan2(y1 - y0, x1 - x0)), rotation_mode='anchor',
                ha='center', va='bottom', fontsize=7.5, color=MUTED, clip_on=True)


def show_statistics(found, shuffled=(), w=5.0, path=None):
    """The avalanches of many runs together.

    found       a list of avalanches.find outputs: any number of runs, at one or more windows
    shuffled    the same for avalanches.shuffled sign changes, drawn dashed in a
    w           the window whose avalanches b and c show

    (a) P(n), the share of avalanches at each size n: one line per window, darker the longer the window, and dashed
    with open squares for the shuffled sign changes. (b) The reach r against the size n: a dot per pair (n, r), larger
    the more avalanches have it, and a line through the median r of each size bin (bins double in width: 2, 3-4, 5-8,
    ...) that holds at least three avalanches, if two or more bins do. The gray lines are the two extremes, a chain of
    spins (r = n - 1) and a filled diamond (n = 2r^2 + 2r + 1), and r = L, which no reach on the lattice exceeds.
    (c) The energy change that all avalanches of each size bin make together, per run; avalanches of 33 or more spins
    share the last bar."""
    groups, null = _by_window(found), _by_window(shuffled)
    if w not in groups:
        raise ValueError(f'w: found holds no avalanches at window {w:,.10g}; its windows are ' +
                         (', '.join(f'{k:,.10g}' for k in groups) or 'none'))
    main = groups[w]
    size, reach, dE = _stack(main, 'size'), _stack(main, 'reach'), _stack(main, 'dE')
    if not len(size):
        raise ValueError(f'found holds no avalanche at window {w:,.10g}: its runs have no sign change to link')
    if np.isnan(dE).any():
        raise ValueError('found: give the avalanches of runs (pass those of shuffled sign changes as `shuffled`)')
    if len({one['L'] for one in main}) > 1:
        raise ValueError('found: give runs on lattices of one size L')
    L, top = main[0]['L'], max(size.max(), 3)               # top: where b's size axis ends (3 at least, for the guides)
    with plt.rc_context(STYLE):
        fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(WIDTH, 3.3))
        fig.subplots_adjust(left=0.07, right=0.985, top=0.9, bottom=0.16, wspace=0.34)
        # a: one shade per window, shared by a window's line and its shuffled line
        windows = sorted(set(groups) | set(null))
        # from 0.25: the palest shades are too faint for a line
        shades = AVALANCHE_CMAP(np.linspace(0.25, 1, len(windows))) if len(windows) > 1 else [AVALANCHE_DARK]
        shade, largest = dict(zip(windows, shades)), 1.0
        one_key = set(null) == set(groups)                  # then a single key entry stands for every shuffled line
        dashed = dict(marker='s', ms=3, mfc=SURFACE, lw=1.1, ls=(0, (4, 2.5)))
        for k, runs in groups.items():
            n, P = size_distribution(_stack(runs, 'size'))
            ax_a.plot(n, P, marker='o', ms=3.5, lw=1.3, color=shade[k], label=rf'$w = {_num(k)}$')
            largest = max(largest, n.max(initial=1.0))
        for k, runs in null.items():
            n, P = size_distribution(_stack(runs, 'size'))
            ax_a.plot(n, P, color=shade[k], label=None if one_key else rf'$w = {_num(k)}$, shuffled', **dashed)
            largest = max(largest, n.max(initial=1.0))
        if null and one_key:
            ax_a.plot([], [], color=MUTED, label='shuffled', **dashed)
        ax_a.set(xscale='log', yscale='log', xlabel=r'$n$', ylabel=r'$P(n)$', xlim=(0.85, 1.3 * max(largest, 3)))
        _count_ticks(ax_a, 'x', 1, 1.3 * max(largest, 3))
        ax_a.yaxis.set_minor_formatter(NullFormatter())
        entries = len(ax_a.get_legend_handles_labels()[0])
        ax_a.legend(loc='upper right', labelcolor=INK2, handlelength=1.8, ncol=1 if entries <= 6 else 2,
                    columnspacing=1.2)
        # b: the extremes first, then the avalanches of two or more spins
        guide = np.geomspace(2, top, 100)
        diamond = (np.sqrt(2 * guide - 1) - 1) / 2
        for line in (guide - 1, diamond, np.full(len(guide), L)):
            ax_b.plot(guide, line, color=AXIS, lw=1.0, zorder=1)
        many, key = size >= 2, []
        if many.any():
            pairs, counts = np.unique(np.stack([size[many], reach[many]]), axis=1, return_counts=True)
            dots = dict(color=AVALANCHE_CMAP(0.45), alpha=0.55)
            ax_b.scatter(pairs[0], pairs[1], s=4 + 70 * np.sqrt(counts / counts.max()), linewidths=0, zorder=2, **dots)
            key.append((Line2D([], [], ls='none', marker='o', ms=4.5, mew=0, **dots), r'$(n, r)$'))
        bins = [(lo, min(hi, size.max())) for lo, hi in _size_bins(size.max())[1:]
                if ((size >= lo) & (size <= hi)).sum() >= 3]
        if len(bins) > 1:                                   # one median alone would read as one more dot
            line = dict(marker='o', ms=4, lw=1.3, color=AVALANCHE_DARK, mec=SURFACE, mew=0.6)
            ax_b.plot([np.sqrt(lo * hi) for lo, hi in bins],
                      [np.median(reach[(size >= lo) & (size <= hi)]) for lo, hi in bins], zorder=3, **line)
            key.append((Line2D([], [], **line), 'median'))
        ax_b.set(xscale='log', yscale='log', xlabel=r'$n$', ylabel=r'$r$', xlim=(1.75, 1.15 * top),
                 ylim=(0.8, 1.9 * L))
        _count_ticks(ax_b, 'x', 2, 1.15 * top)
        _count_ticks(ax_b, 'y', 1, 1.9 * L)
        if top >= 8:                                        # room for the labels of the two extremes
            # the chain's label where the chain is about 60% of the way up to r = L (or to its end, if that is lower);
            # the diamond's at 78 of the guide's 100 points, to the right of most dots
            _along(ax_b, guide, guide - 1, int(np.searchsorted(guide, min(1 + L ** 0.62, top ** 0.8))), r'$r = n - 1$')
            _along(ax_b, guide, diamond, 78, r'$n = 2r^2 + 2r + 1$')
        ax_b.annotate(r'$r = L$', (2, L), (0, -3), textcoords='offset points', ha='left', va='top', fontsize=7.5,
                      color=MUTED)
        if key:                                             # above r = L, where no dot and no label can be
            _legend(ax_b, key, loc='upper left', ncol=2, columnspacing=1.2, borderaxespad=0.2, fontsize=8)
        # c: every size bin up to the largest avalanche, empty ones included
        bins = _size_bins(size.max(), widest=TOP_BIN)
        total = [dE[(size >= lo) & (size <= hi)].sum() / len(main) for lo, hi in bins]
        ax_c.bar(range(len(bins)), total, width=0.72, color=AVALANCHE_CMAP(0.6))
        ax_c.axhline(0, color=AXIS, lw=0.8)
        ax_c.set_xticks(range(len(bins)), [str(lo) if lo == hi else f'{lo}+' if lo >= TOP_BIN else f'{lo}–{hi}'
                                           for lo, hi in bins])
        ax_c.set(xlabel=r'$n$', ylabel=r'$\sum \Delta E$ per run')
        ax_c.grid(axis='y', color=GRID, lw=0.6)
        ax_c.set_axisbelow(True)
        ax_a.set_title(r'$\mathbf{a}$')
        for ax, letter in ((ax_b, 'b'), (ax_c, 'c')):
            ax.set_title(rf'$\mathbf{{{letter}}}$   $w = {_num(w)}$')
        _save(fig, path)
        plt.show()
