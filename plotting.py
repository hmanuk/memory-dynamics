"""Visuals of Ising spin glass instances and of memory dynamics.

Contents
  show_instance     Figure: the bonds, and the planted ground state with the bonds it violates
  show_evolution    Figure: four static snapshots of the lattice, with energy, spins, and memories over the run
  show_frozen       Figure: trace of energies comparing dynamics with the memory on and with the memory frozen
  movie, show_gif   a GIF of a run, and a way to show it in a notebook
  Lattice           the lattice picture itself
"""
from io import BytesIO
from numbers import Integral, Real
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize, to_rgba
from matplotlib.gridspec import GridSpec
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
from PIL import Image

from dynamics import signs
from instances import has_bond

# ---------------------------------------------------------------------- style

SURFACE, INK, INK2, MUTED, GRID, AXIS = '#fcfcfb', '#0b0b0b', '#52514e', '#898781', '#e1e0d9', '#c3c2b7'
BLUE, ORANGE, RED, AQUA = '#2a78d6', '#eb6834', '#e34948', '#1baf7a'
SPIN_CMAP = LinearSegmentedColormap.from_list('spin', [BLUE, '#f0efec', RED])
MEMORY_CMAP = LinearSegmentedColormap.from_list('memory', ['#e7e4f7', '#a79ce9', '#6250d6', '#2c2172'])
FLOOR = 1e-4                    # memories below this are drawn as this
STYLE = {
    'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE, 'savefig.facecolor': SURFACE,
    'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': 9, 'axes.titlesize': 9.5, 'axes.labelsize': 9, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
    'legend.fontsize': 8, 'text.color': INK, 'axes.edgecolor': AXIS, 'axes.labelcolor': INK2,
    'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.titlecolor': INK, 'axes.titlelocation': 'left',
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.7, 'legend.frameon': False,
    'lines.linewidth': 1.4, 'figure.dpi': 110, 'savefig.dpi': 200,
}
WIDTH = 10.4                    # inches
# axis and colorbar labels shared by the figures of a run and the animation
ENERGY_LABEL = r'$E(t) - E_{\mathrm{gs}}$'
MEMORY_LABEL = r'$x_{ij}(t)$'


def _num(value, digits=10):
    """A number inside $...$: 19942 -> 19{,}942 (braces: no space after the comma), 1.5e-05 -> 1.5 \\times 10^{-5}."""
    text = f'{value:,.{digits}g}'
    if 'e' in text:
        mantissa, exponent = text.split('e')
        text = ('' if mantissa == '1' else mantissa + r' \times ') + f'10^{{{int(exponent)}}}'
    return text.replace(',', '{,}')


def _spin_label(relative, t_ref=None):
    """Label of the spin colorbar and traces: s_i(t), times sigma_i(t_end) when relative (t_ref: a number for t_end)."""
    if not relative:
        return r'$s_i(t)$'
    end = r't_{\mathrm{end}}' if t_ref is None else _num(t_ref)
    return rf'$s_i(t)\,\sigma_i({end})$'


def _moment(t, E):
    """t and E - E_gs at one moment of a run, as two mathtext strings."""
    return rf'$t = {_num(t)}$', rf'$E - E_{{\mathrm{{gs}}}} = {_num(round(E))}$'


def _beta_label(beta):
    """beta as a legend entry: 1/518 when 1/beta is a whole number of at least 2, else the number itself."""
    if beta != 0:
        inverse = 1 / abs(beta)
        n = round(inverse)
        if n >= 2 and abs(inverse - n) <= 1e-6 * n:
            return rf'$\beta = {"-" if beta < 0 else ""}1/{_num(n)}$'
    return rf'$\beta = {_num(float(beta), 3)}$'


def _memory_ticks():
    """Ticks and tick labels of the memory colorbar: FLOOR (labeled <=), a middle decade, and 1."""
    k = int(round(np.log10(FLOOR)))
    return [FLOOR, 10.0 ** (k // 2), 1], [rf'$\leq 10^{{{k}}}$', rf'$10^{{{k // 2}}}$', r'$1$']


def _save(fig, path):
    """Save the figure to `path`, if one is given, making its folder first."""
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, bbox_inches='tight', pad_inches=0.05)


def _flipped(s, lo, hi):
    """Whether each spin's sign changed between any two consecutive records lo to hi of s, even if it changed back."""
    sigma = signs(s[lo:hi + 1].reshape(hi + 1 - lo, -1))
    return (sigma[1:] != sigma[:-1]).any(axis=0)


def _recent(result, frame, recent):
    """The spins whose sign changed from the record _lookback picks to record `frame` (None if recent = 0)."""
    _check_recent(recent)
    if recent == 0:
        return None
    return _flipped(result['s'], _lookback(result['t'], frame, recent), frame)


def _lookback(t, frame, recent):
    """The record that the `recent` window of record `frame` reaches back to: the last one at or before t - recent."""
    return max(int(np.searchsorted(t, t[frame] - recent + 1e-9, side='right')) - 1, 0)


def _reach(t, frames, recent):
    """The longest span of simulation time that the rings of these records look back over (see _lookback)."""
    return max(t[frame] - t[_lookback(t, frame, recent)] for frame in frames)


def _check_recent(recent, none_ok=False):
    """Raise ValueError, before any figure is made, unless recent is a number >= 0 (or None, if none_ok)."""
    if not ((recent is None and none_ok) or (isinstance(recent, Real) and recent >= 0)):
        raise ValueError('recent: give a span of simulation time, 0 or more (0: no rings)' +
                         ('; None rings the spins that changed sign since the previous frame' if none_ok else ''))


# ---------------------------------------------------------------------- the lattice picture


class Lattice:
    """A picture of the lattice: dots are spins, lines are bonds.

    Small gray dots are spins with no bond. A bond that leaves at one edge comes back in at the opposite edge.

    Args:
        ax (matplotlib.axes.Axes): the axes to draw on.
        instance (Instance): the Ising instance.
        reference (array, shape (L, L), or None): the +-1 signs that the spins are measured against (default: all +1).
        size (float): scales the dots and lines, which also shrink on larger lattices.
    """

    def __init__(self, ax, instance, reference=None, size=1.0):
        """Draw the bonds and the dots."""
        L = instance.L
        self.instance, self.reference = instance, np.ones((L, L)) if reference is None else reference
        segments, self.index = _segments(instance)
        size = size * 16 / L
        self.glow = LineCollection(segments, colors=ORANGE, linewidths=0, capstyle='round', zorder=1)
        self.links = LineCollection(segments, cmap=MEMORY_CMAP, norm=LogNorm(FLOOR, 1), capstyle='round', zorder=2,
                                    linewidths=1.7 * size ** 0.75)
        self.links.set_array(np.ones(len(segments)))
        ax.add_collection(self.glow)
        ax.add_collection(self.links)
        self.halo = 4.6 * size ** 0.75
        rows, cols = np.indices((L, L))
        self.bonded = has_bond(instance)
        self.node = 30 * size ** 2                                      # area of a dot, in points squared
        self.edge, self.ring = 0.5 * size ** 0.5, 1.1 * size ** 0.5     # widths of a dot's edge and of its dark ring
        ax.scatter(cols.ravel()[~self.bonded], rows.ravel()[~self.bonded], s=self.node * 0.12, c=AXIS, linewidths=0,
                   zorder=3)
        self.nodes = ax.scatter(cols.ravel()[self.bonded], rows.ravel()[self.bonded], s=self.node,
                                c=np.ones(self.bonded.sum()), cmap=SPIN_CMAP, vmin=-1, vmax=1, edgecolors=SURFACE,
                                linewidths=self.edge, zorder=3)
        ax.set(xlim=(-0.8, L - 0.2), ylim=(L - 0.2, -0.8), xticks=[], yticks=[], aspect='equal')
        ax.spines[:].set_visible(False)

    def update(self, s, x=None, flipped=None):
        """Show one state of the lattice.

        Args:
            s (float array, shape (L, L)): continuous spins.
            x (float array, shape (2, L, L), or None): memories, laid out as J (None: the bonds are gray).
            flipped (bool array, shape (L, L) or (L * L,), or None): True for each spin to ring (None: no rings).

        Returns:
            Lattice: itself, so that calls can be chained.
        """
        J, sigma = self.instance.J, signs(s)
        violated = np.concatenate([(J[d] * sigma * np.roll(sigma, -1, d) < 0).ravel() for d in range(2)])
        self.glow.set_linewidths(self.halo * violated[self.index])
        if x is None:
            self.links.set_array(None)
            self.links.set_color(AXIS)
        else:
            self.links.set_color(None)                      # hand the color back to the memory colormap
            self.links.set_array(np.clip(x.ravel()[self.index], FLOOR, 1))
        self.nodes.set_array((s * self.reference).ravel()[self.bonded])
        ring = np.zeros(self.bonded.sum(), bool) if flipped is None else np.ravel(flipped)[self.bonded]
        self.nodes.set_edgecolors(np.where(ring[:, None], to_rgba(INK), to_rgba(SURFACE)))
        self.nodes.set_linewidths(np.where(ring, self.ring, self.edge))
        return self


def _segments(instance):
    """Line segments of all bonds, and the index of each into x.ravel(). A wrap-around bond becomes two stubs."""
    L, segments, index = instance.L, [], []
    for r in range(L):
        for c in range(L):
            if instance.J[1][r, c]:                                       # to the right
                k = L * L + r * L + c
                if c == L - 1:
                    segments += [[(c, r), (c + 0.5, r)], [(-0.5, r), (0, r)]]
                    index += [k, k]
                else:
                    segments.append([(c, r), (c + 1, r)])
                    index.append(k)
            if instance.J[0][r, c]:                                       # downward
                k = r * L + c
                if r == L - 1:
                    segments += [[(c, r), (c, r + 0.5)], [(c, -0.5), (c, 0)]]
                    index += [k, k]
                else:
                    segments.append([(c, r), (c, r + 1)])
                    index.append(k)
    return np.array(segments, float).reshape(-1, 2, 2), np.array(index, int)


def _colorbar(fig, mappable, rect, label, ticks, ticklabels=None, label_on_top=False, ticksize=7.5):
    """A horizontal colorbar in the rectangle rect of the figure, with a label and ticks."""
    cax = fig.add_axes(rect)
    bar = fig.colorbar(mappable, cax=cax, orientation='horizontal', ticks=ticks)
    if ticklabels:
        bar.set_ticklabels(ticklabels)
    bar.ax.minorticks_off()
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelsize=ticksize, length=2)
    bar.set_label(label, fontsize=8, color=INK2, labelpad=2)
    if label_on_top:
        bar.ax.xaxis.set_label_position('top')


def _flip_label(reach):
    """The key's entry for the dark ring: a sign change since the previous frame (reach None), or in (t - reach, t]."""
    return 'sign flip' if reach is None else rf'sign flip in $(t - {_num(reach)},\, t]$'


def _glow_handle(view, core):
    """A legend handle for a violated bond: the orange glow under a line of color `core`."""
    widths = view.links.get_linewidth()                             # empty for an instance with no bonds
    return (Line2D([], [], color=ORANGE, lw=np.clip(view.halo, 3, 5), solid_capstyle='round'),
            Line2D([], [], color=core, lw=np.clip(widths[0] if len(widths) else 1.5, 1, 2)))


def _legend(ax, entries, **kwargs):
    """A legend of (handle, label) pairs; a tuple handle draws its lines on top of each other."""
    handles, labels = zip(*entries)
    ax.legend(handles, labels, handler_map={tuple: HandlerTuple(ndivide=1, pad=0)}, frameon=False, handlelength=1.4,
              labelcolor=INK2, **kwargs)


def _key(fig, rect, view, ring, loc='center left', ncol=1):
    """A key to the lattice picture's marks: the dark ring (labeled `ring`; None: no rings) and the orange glow."""
    ax = fig.add_axes(rect)
    ax.axis('off')
    entries = [] if ring is None else [(Line2D([], [], ls='none', marker='o', ms=np.clip(view.node ** 0.5, 5, 8),
                                               mfc=RED, mec=INK, mew=np.clip(view.ring, 0.9, 1.4)), ring)]
    entries.append((_glow_handle(view, MEMORY_CMAP(0.8)), 'violated bond'))
    _legend(ax, entries, loc=loc, ncol=ncol, borderaxespad=0, fontsize=8)


def _reference(result, relative=True):
    """The signs the spins are measured against: those of the run's last record (relative), or all +1."""
    return signs(result['s'][-1]) if relative else np.ones(result['s'].shape[1:])


# ---------------------------------------------------------------------- figures


def show_instance(instance, path=None):
    """Figure: the instance's bonds and its planted ground state.

    Bonds are gray for J > 0 and green for J < 0, and as wide as |J|. The dots show the planted ground state (red +1,
    blue -1), and an orange glow marks the bonds that even the ground state violates.

    Args:
        instance (Instance): the Ising instance.
        path (str or None): where to save the figure (None: do not save it).

    Returns:
        None: the figure is shown.
    """
    if instance.solution is None:
        raise ValueError('show_instance needs a solution, and this instance has none')
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(4.8, 5.1))
        fig.subplots_adjust(left=0.01, right=0.99, top=0.93, bottom=0.1)
        sol = instance.solution
        view = Lattice(ax, instance).update(sol.astype(float))     # dots: the ground state; glow: the bonds it violates
        J = instance.J.ravel()[view.index]
        width = 0.9 * np.abs(J) * (16 / instance.L) ** 0.75        # thinner on bigger lattices, as Lattice's lines are
        view.links.set_array(None)                                 # bonds: colored by the sign of J
        view.links.set_color([INK2 if j > 0 else AQUA for j in J])
        view.links.set_linewidth(width)
        violated = np.asarray(view.glow.get_linewidths()) > 0
        view.glow.set_linewidths(violated * (view.halo + width))   # so the glow shows around the widest bonds too
        n_violated = int(sum((instance.J[d] * sol * np.roll(sol, -1, d) < 0).sum() for d in range(2)))
        ax.set_title(r'$J_{ij}$ and $\sigma_i^{\mathrm{gs}}$, the planted ground state')
        dot = dict(ls='none', marker='o', ms=np.clip(view.node ** 0.5, 5, 8), mec=SURFACE, mew=view.edge)
        # three columns, filled column by column: J > 0, J < 0, and the glow in row 1; +1 and -1 in row 2
        _legend(ax, [(Line2D([], [], color=INK2, lw=1.8), r'$J_{ij} > 0$'), (Line2D([], [], mfc=RED, **dot), r'$+1$'),
                     (Line2D([], [], color=AQUA, lw=1.8), r'$J_{ij} < 0$'), (Line2D([], [], mfc=BLUE, **dot), r'$-1$'),
                     (_glow_handle(view, INK2), f'violated bond ({n_violated:,} of {int((instance.J != 0).sum()):,})')],
                loc='upper center', bbox_to_anchor=(0.5, 0.0), ncol=3, columnspacing=1.4)
        _save(fig, path)
        plt.show()


def _window(result, window):
    """The records of a run inside window = (start, end), or all of them."""
    t_all = result['t']
    lo, hi = window if window is not None else (t_all[0], t_all[-1])
    keep = (t_all >= lo) & (t_all <= hi)
    if keep.sum() < 2:
        where = 'this run' if window is None else f'the window {window}'
        raise ValueError(f'{where} holds fewer than two records; this run covers t = {t_all[0]:,.10g} to '
                         f'{t_all[-1]:,.10g}')
    return keep


def _thin(n, most=2000):
    """At most `most` of n record indices, evenly spread and always including the first and the last."""
    return np.unique(np.linspace(0, n - 1, min(n, most)).round().astype(int))


def _raster(ax, rows, t, **kwargs):
    """Draw a (record, item) matrix as an image: one row per item, t to the right, at most 2,000 columns."""
    pick = _thin(len(t))
    half = (t[-1] - t[0]) / max(len(pick) - 1, 1) / 2
    ax.imshow(rows[pick].T, aspect='auto', interpolation='nearest', origin='upper',
              extent=(t[0] - half, t[-1] + half, rows.shape[1], 0), **kwargs)


def _traces(ax, t, values, color, alpha):
    """Draw every column of a (record, item) matrix as a thin line against simulation time, on at most 2,000 records."""
    pick = _thin(len(t))
    # shape (record, item, 2)
    lines = np.stack([np.broadcast_to(t[pick][:, None], values[pick].shape), values[pick]], axis=-1)
    ax.add_collection(LineCollection(np.moveaxis(lines, 1, 0), colors=color, alpha=alpha, linewidths=0.5))


def _spin_order(s):
    """Rows of the spin picture (s: (record, spin)): spins in the order in which they last changed sign."""
    sigma = signs(s)
    flips = np.vstack([np.zeros((1, sigma.shape[1]), bool), sigma[1:] != sigma[:-1]])
    last = np.where(flips.any(0), len(flips) - 1 - np.argmax(flips[::-1], axis=0), 0)  # record of each last change
    return np.argsort(last, kind='stable')


def _split_at_zero(t, y):
    """A line through (t, y) with a point added at y = 0 wherever it crosses zero between two samples."""
    i = np.flatnonzero(y[:-1] * y[1:] < 0)
    crossing = t[i] + (t[i + 1] - t[i]) * y[i] / (y[i] - y[i + 1])
    return np.insert(t, i + 1, crossing), np.insert(y, i + 1, 0.0)


def _spin_traces(ax, t, s):
    """As _traces, for spins s (record, spin): red above 0 and blue below, on a -1 to +1 axis."""
    pick = _thin(len(t))
    above, below = [], []
    for y in s[pick].T:
        tt, yy = _split_at_zero(t[pick], y)
        above.append(np.column_stack([tt, np.where(yy >= 0, yy, np.nan)]))      # NaN breaks the line
        below.append(np.column_stack([tt, np.where(yy <= 0, yy, np.nan)]))
    for lines, color in ((above, RED), (below, BLUE)):
        ax.add_collection(LineCollection(lines, colors=color, alpha=0.2, linewidths=0.5), autolim=False)
    ax.set_ylim(-1.05, 1.05)
    ax.set_yticks([-1, 0, 1], ['−1', '0', '+1'])
    ax.grid(axis='y', color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def _energy_axis(ax, t, E, label=None):
    """The energy as a step line. Its top leaves out the first fall, which is labeled instead."""
    ax.step(t, E, where='post', color=BLUE, lw=1.0, label=label)
    if E[-1] <= 1e-9:                                       # a dot where the run reaches a ground state
        ax.plot(t[-1], 0, 'o', ms=5, color=BLUE, mec=SURFACE, mew=0.8, clip_on=False, zorder=5)
    settled = E[np.searchsorted(t, t[0] + 0.01 * (t[-1] - t[0])):]
    top = max(20.0, 1.25 * float(np.max(settled)))
    ax.set(ylim=(0, top), xlim=(t[0], t[-1]))
    if E[0] > top:
        # at 0.82 * top: after the first 1% of the simulation time shown, the curve stays below 0.8 * top
        ax.annotate(rf'$E({_num(t[0])}) - E_{{\mathrm{{gs}}}} = {_num(round(E[0]))}$', xy=(t[0], top),
                    xytext=(t[0] + 0.05 * (t[-1] - t[0]), 0.82 * top), va='bottom', fontsize=7.5, color=INK2,
                    zorder=5, bbox=dict(boxstyle='square,pad=0.1', fc=SURFACE, ec='none'),
                    arrowprops=dict(arrowstyle='->', color=INK2, lw=0.7))
    ax.grid(axis='y', color=GRID, lw=0.6)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value:,.10g}'))   # 2,500; 100.5 in short windows
    return top


def _check_spins(spins):
    """Raise ValueError unless `spins` is 'rows' or 'traces'."""
    if spins not in ('rows', 'traces'):
        raise ValueError("spins: give 'rows' (one row per spin, colored by its value) or 'traces' (one line per spin)")


def _over_time(ax_E, ax_s, ax_x, instance, t, E, s, x, reference, spins):
    """Panels b-d of show_evolution and the right of the animation; returns the top of the energy axis."""
    bonded, on = has_bond(instance), (instance.J != 0).ravel()
    ss, xs = s.reshape(len(t), -1)[:, bonded], x.reshape(len(t), -1)[:, on]
    top = _energy_axis(ax_E, t, E)
    signed = ss * reference.ravel()[bonded]
    if spins == 'rows':
        _raster(ax_s, signed[:, _spin_order(ss)], t, cmap=SPIN_CMAP, vmin=-1, vmax=1)
        ax_s.set_yticks([])
        ax_s.spines['left'].set_visible(False)
    else:
        _spin_traces(ax_s, t, signed)
    _traces(ax_x, t, xs, MEMORY_CMAP(0.75), alpha=0.18)
    ax_x.set_ylim(-0.02, 1.02)
    ax_x.set_yticks([0, 0.5, 1], ['0', '0.5', '1'])
    ax_x.grid(axis='y', color=GRID, lw=0.6)
    ax_x.set_axisbelow(True)
    for ax in (ax_E, ax_s):
        plt.setp(ax.get_xticklabels(), visible=False)
    return top


def show_evolution(instance, result, times=None, window=None, relative=True, recent=100, spins='rows', path=None):
    """Figure: one run in four views.

    (a) The lattice at up to four moments, and over simulation time (b) the energy, (c) every spin that has a bond, and
    (d) every bond's memory. Dashed lines in b-d mark the moments of a.

    Args:
        instance (Instance): the Ising instance.
        result (dict): the output of dynamics.run on that instance.
        times (float, list or array of float, or None): one to four moments, in simulation time, each shown at the
            nearest record (default: four, spread over the window).
        window (pair of float, or None): (start, end), in simulation time, to show only that stretch of the run.
        relative (bool): measure the spins against the signs of the run's last record (default), or show them as
            they are.
        recent (float): in a, a dark ring marks a spin that changed sign at least once in the simulation time
            (t - recent, t], t being that moment (0: no rings).
        spins (str): 'rows' (default) draws c as one colored row per spin, in the order the spins last changed sign
            (first to settle at the top); 'traces' draws one line per spin.
        path (str or None): where to save the figure (None: do not save it).

    Returns:
        None: the figure is shown.
    """
    _check_spins(spins)
    _check_recent(recent)
    keep = _window(result, window)
    t, E, s, x = result['t'][keep], result['E'][keep], result['s'][keep], result['x'][keep]
    if times is None:
        times = t[0] + np.array([0.03, 0.35, 0.7, 1.0]) * (t[-1] - t[0])
    else:
        times = np.atleast_1d(times)
        if not 1 <= len(times) <= 4 or min(times) < t[0] or max(times) > t[-1] or not np.isfinite(times).all():
            raise ValueError(f'times: give one to four moments, in simulation time, between {t[0]:,.10g} and '
                             f'{t[-1]:,.10g}')
    frames = [int(np.argmin(np.abs(t - when))) for when in times]
    records = np.flatnonzero(keep)                          # the records of the window, as indices into the whole run
    reference = _reference(result, relative)
    spin_label = _spin_label(relative, result['t'][-1] if t[-1] < result['t'][-1] else None)
    ring = None if recent == 0 else _flip_label(_reach(result['t'], records[frames], recent))
    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(WIDTH, 9.8))
        grid = GridSpec(5, 4, figure=fig, height_ratios=[1.9, 0.22, 1.0, 1.6, 1.3], hspace=0.42, wspace=0.06,
                        left=0.075, right=0.985, top=0.95, bottom=0.055)
        for k, frame in enumerate(frames):
            ax = fig.add_subplot(grid[0, k + (4 - len(frames)) // 2])    # shift one or two moments toward the middle
            view = Lattice(ax, instance, reference).update(s[frame], x[frame], _recent(result, records[frame], recent))
            when, energy = _moment(t[frame], E[frame])
            ax.set_title((r'$\mathbf{a}$  ' if k == 0 else '') + f'{k + 1}.  {when}\n{energy}', fontsize=8.5)
        box = grid[1, :].get_position(fig)
        y = box.y0 + 1.25 * box.height
        ax_s = fig.add_subplot(grid[3, :])
        _colorbar(fig, ScalarMappable(Normalize(-1, 1), SPIN_CMAP),
                  [box.x0 + 0.02 * box.width, y, 0.26 * box.width, 0.011], spin_label, [-1, 0, 1], ['−1', '0', '+1'])
        _key(fig, [box.x0 + 0.37 * box.width, y - 0.008, 0.28 * box.width, 0.025], view, ring, loc='center', ncol=2)
        _colorbar(fig, view.links, [box.x0 + 0.72 * box.width, y, 0.26 * box.width, 0.011], MEMORY_LABEL,
                  *_memory_ticks())
        ax_E = fig.add_subplot(grid[2, :], sharex=ax_s)
        ax_x = fig.add_subplot(grid[4, :], sharex=ax_s)
        top = _over_time(ax_E, ax_s, ax_x, instance, t, E, s, x, reference, spins)
        ax_E.set_ylabel(ENERGY_LABEL)
        ax_E.set_title(r'$\mathbf{b}$', pad=13)
        ax_s.set_ylabel(spin_label if spins == 'traces' else r'$i$')      # rows: one row per spin
        ax_s.set_title(r'$\mathbf{c}$')
        ax_x.set(xlabel=r'$t$', ylabel=MEMORY_LABEL)
        ax_x.set_title(r'$\mathbf{d}$')
        fig.align_ylabels([ax_E, ax_s, ax_x])
        for k, frame in enumerate(frames):
            for ax in (ax_E, ax_s, ax_x):
                ax.axvline(t[frame], color=INK, lw=0.7, ls=(0, (3, 3)), alpha=0.55, zorder=4)
            ax_E.text(t[frame], top * 1.03, str(k + 1), ha='center', va='bottom', fontsize=7.5, color=INK2)
        _save(fig, path)
        plt.show()


def show_frozen(result, frozen, path=None):
    """Figure: the energy of two runs from the same start, one with the memory on and one with it frozen.

    Args:
        result (dict): the run with the memory on, the output of dynamics.run; the axis limits come from it.
        frozen (dict): the run with the memory frozen: dynamics.run(instance, beta=0, max_t=result['t_end'],
            memory_init=result['memory_init'], seed=result['seed'], dt=result['dt']).
        path (str or None): where to save the figure (None: do not save it).

    Returns:
        None: the figure is shown.
    """
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(6.4, 3.2))
        _energy_axis(ax, result['t'], result['E'], label=_beta_label(result['beta']))
        ax.step(frozen['t'], frozen['E'], where='post', color=INK2, lw=1.5, ls=(0, (4, 2.5)),
                label=_beta_label(frozen['beta']), zorder=3)
        ax.set(xlabel=r'$t$', ylabel=ENERGY_LABEL)
        ax.legend(loc='upper right', labelcolor=INK2)
        _save(fig, path)
        plt.show()


# ---------------------------------------------------------------------- the animation


def _pick_frames(t, s, n):
    """Up to n record indices, evenly spaced on a clock that is half simulation time and half spin flips."""
    sigma = signs(s.reshape(len(t), -1))
    activity = np.concatenate([[0], np.cumsum((sigma[1:] != sigma[:-1]).sum(1))]).astype(float)
    clock = (t - t[0]) / max(t[-1] - t[0], 1e-9) + activity / max(activity[-1], 1)
    return np.unique(np.searchsorted(clock, np.linspace(0, clock[-1], n)).clip(0, len(t) - 1))


def movie(instance, result, path=None, relative=True, recent=None, spins='traces', frames=80, fps=8, dpi=100,
          colors=128):
    """A GIF of a run in the four views of show_evolution, with a cursor moving along the right-hand panels.

    Args:
        instance (Instance): the Ising instance.
        result (dict): the output of dynamics.run on that instance.
        path (str or None): where to write the GIF (None: do not write it).
        relative (bool): as in show_evolution.
        recent (float or None): as in show_evolution; None (default) rings the spins that changed sign at least once
            since the previous frame.
        spins (str): as in show_evolution, but the default is 'traces'.
        frames (int): at most this many (2 or more), at most one per record, and fewer where many spins flip between
            two records.
        fps (float): frames per second, at most 50; a GIF stores whole hundredths of a second, so 8 gives 120 ms frames.
        dpi (float): dots per inch; 100 gives frames 960 pixels wide.
        colors (int): the number of colors per frame, 1 to 256.

    Returns:
        bytes: the GIF, for show_gif (the last frame rests for 2.5 s).
    """
    _check_spins(spins)
    _check_recent(recent, none_ok=True)
    if not (isinstance(frames, Integral) and frames >= 2):
        raise ValueError('frames: give a whole number, 2 or more (the first frame and the last)')
    if not (isinstance(fps, Real) and 0 < fps <= 50):
        raise ValueError('fps: give a rate above 0 and at most 50 (browsers slow GIF frames shorter than 20 ms down)')
    if not (isinstance(colors, Integral) and 1 <= colors <= 256):
        raise ValueError('colors: give a whole number from 1 to 256')
    t, E = result['t'], result['E']
    picked = _pick_frames(t, result['s'], frames)
    reference = _reference(result, relative)
    images = []
    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(9.6, 4.6))
        ax_l = fig.add_axes([0.005, 0.1, 0.44, 0.78])
        view = Lattice(ax_l, instance, reference, size=1.35)
        head = fig.text(0.015, 0.93, '', fontsize=10.5, color=INK)
        _colorbar(fig, ScalarMappable(Normalize(-1, 1), SPIN_CMAP), [0.03, 0.055, 0.11, 0.014], _spin_label(relative),
                  [-1, 0, 1], ['−1', '0', '+1'], label_on_top=True, ticksize=8)
        _colorbar(fig, view.links, [0.17, 0.055, 0.11, 0.014], MEMORY_LABEL, *_memory_ticks(), label_on_top=True,
                  ticksize=8)
        ring = None if recent == 0 else _flip_label(None if recent is None else _reach(t, picked, recent))
        _key(fig, [0.31, 0.03, 0.13, 0.07], view, ring)
        ax_E = fig.add_axes([0.55, 0.69, 0.43, 0.22])
        ax_s = fig.add_axes([0.55, 0.405, 0.43, 0.24], sharex=ax_E)
        ax_x = fig.add_axes([0.55, 0.12, 0.43, 0.24], sharex=ax_E)
        top = _over_time(ax_E, ax_s, ax_x, instance, t, E, result['s'], result['x'], reference, spins)
        ax_E.set_ylabel(ENERGY_LABEL)
        ax_s.set_ylabel(_spin_label(relative) if spins == 'traces' else r'$i$')    # rows: one row per spin
        ax_x.set(xlabel=r'$t$', ylabel=MEMORY_LABEL)
        for ax in (ax_E, ax_s, ax_x):                       # the three y labels in one column
            ax.yaxis.set_label_coords(-0.1, 0.5)
        cursors = [ax.axvline(t[0], color=INK, lw=1.0, zorder=6, clip_on=False) for ax in (ax_E, ax_s, ax_x)]
        marker, = ax_E.plot([], [], 'o', ms=5.5, color=BLUE, mec=INK, mew=0.9, zorder=7, clip_on=False)
        for before, frame in zip(np.r_[picked[0], picked[:-1]], picked):
            flipped = _flipped(result['s'], before, frame) if recent is None else _recent(result, frame, recent)
            view.update(result['s'][frame], result['x'][frame], flipped)
            for cursor in cursors:
                cursor.set_xdata([t[frame], t[frame]])
            marker.set_data([t[frame]], [min(E[frame], top)])
            head.set_text('      '.join(_moment(t[frame], E[frame])))
            buffer = BytesIO()
            fig.savefig(buffer, format='png', dpi=dpi)
            images.append(Image.open(buffer).convert('RGB').quantize(colors, method=Image.Quantize.FASTOCTREE))
        plt.close(fig)
    durations = [int(1000 / fps)] * len(images)
    durations[-1] = 2500                                    # rest on the final frame
    out = BytesIO()
    images[0].save(out, format='GIF', save_all=True, append_images=images[1:], duration=durations, loop=0)
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_bytes(out.getvalue())
    return out.getvalue()


def show_gif(data, width=None):
    """Show a GIF in a notebook as an HTML image (viewers built on nbconvert drop GIF outputs but keep HTML).

    Args:
        data (bytes): the GIF, as `movie` returns it.
        width (int or None): the width of the image in pixels (None: the GIF's own).

    Returns:
        IPython.display.HTML: the image, which a notebook displays when it ends a cell.
    """
    from base64 import b64encode
    from IPython.display import HTML
    size = f' width="{width}"' if width else ''
    return HTML(f'<img src="data:image/gif;base64,{b64encode(data).decode()}"{size} alt="memory dynamics, one run">')
