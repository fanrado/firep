"""Shared helpers for the Garfield / MCMC-tune study (garfield/ note).

Tables are ``garfield_run.py`` npz files: ``current`` [3 (u, v, w), 21 wires,
nimp, nt] in electrons/us (Garfield's own scale, about 2.02 per electron; see
NORM), ``impact`` [mm] from 0 to p/2, ``time`` [us].
"""
import json

import numpy as np

PITCH = 4.71
PLANES = "uvw"
NORM = 0.49549801            # X. Ning's convert-garfield -n
TUNE_BEST = (-0.04, 2.10, 1.00, 2.50, 650)
TUNE_PATHS = (1.884, 2.355)  # W paths the tune changes [mm]
DELAY = 37                   # convert-garfield -d: samples prepended before the tune


def load(path):
    d = np.load(path, allow_pickle=False)
    out = {k: d[k] for k in d.files}
    out["params"] = json.loads(str(out["params"]))
    nw = out["current"].shape[1]
    out["offsets"] = np.arange(nw) - nw // 2
    return out


def scaled_current(times, current, amp, stretch, start):
    """X. Ning's tune of one path (wire-cell-python-weight.patch), any leading axes."""
    start = int(start)
    t2 = times[start:] * stretch
    t2 = t2 - (t2[0] - times[start])
    times2 = np.concatenate((times[:start], t2))
    cur = np.asarray(current) * amp
    flat = cur.reshape(-1, cur.shape[-1])
    return np.array([np.interp(times, times2, c) for c in flat]).reshape(cur.shape)


def tune(table, params=TUNE_BEST, delay=DELAY):
    """The table with the W paths at TUNE_PATHS tuned, as convert-garfield -w does.

    convert-garfield delays every path by ``delay`` samples *before* the tune,
    so ``st`` counts samples of the delayed waveform: the stretch starts at
    (st - delay) samples after launch.  The table stays undelayed here."""
    w1, w2, w3, w4, st = params
    cur = table["current"].copy()
    t = table["time"]
    for x, amp, s in zip(TUNE_PATHS, (w1, w2), (w3, w4)):
        k = int(np.argmin(np.abs(table["impact"] - x)))
        assert abs(table["impact"][k] - x) < 1e-6
        cur[2, :, k] = scaled_current(t, cur[2, :, k], amp, s, st - delay)
    return dict(table, current=cur)


def at(table, r):
    """Current [3, nw, nt] on wires ``offsets`` from an electron at r [mm] relative
    to wire 0, by translation and mirror symmetry from the 0..p/2 table, with
    linear interpolation in impact.  Wires falling off the table are zero."""
    p = PITCH
    imp, cur, off = table["impact"], table["current"], table["offsets"]
    n = int(np.floor(r / p + 0.5))           # nearest wire
    x = r - n * p                            # in [-p/2, p/2)
    sign = 1 if x >= 0 else -1
    xa = abs(x)
    j = np.searchsorted(imp, xa)
    j = min(max(j, 1), len(imp) - 1)
    f = (xa - imp[j - 1]) / (imp[j] - imp[j - 1])
    base = (1 - f) * cur[:, :, j - 1] + f * cur[:, :, j]   # wire offsets relative to wire n
    out = np.zeros_like(base)
    # wire o (relative to 0) is o - n relative to the nearest wire; mirror if x < 0
    for io, o in enumerate(off):
        rel = (o - n) * sign
        k = np.flatnonzero(off == rel)
        if len(k):
            out[:, io] = base[:, k[0]]
    return out


def window_average(table, x0, kind="box", width=0.1 * PITCH, n=41):
    """Average of the current over impacts around x0 [mm]: a box of full
    ``width`` or a hat of half-width ``width`` (the weight WCT's linear
    interpolation gives a tabulated path)."""
    if kind == "box":
        xs = x0 + (np.arange(n) + 0.5) / n * width - width / 2
        w = np.ones(n)
    elif kind == "hat":
        xs = x0 + np.linspace(-width, width, 2 * n + 1)
        w = 1 - np.abs(xs - x0) / width
    elif kind == "point":
        return at(table, x0)
    else:
        raise ValueError(kind)
    w = w / w.sum()
    return sum(wi * at(table, x) for wi, x in zip(w, xs))


def region_average(cur_paths, impacts):
    """WCT wire_region_average for paths at ``impacts`` (0..p/2): Voronoi weights."""
    edges = np.concatenate(([0.0], 0.5 * (impacts[1:] + impacts[:-1]), [PITCH / 2]))
    w = np.diff(edges) / (PITCH / 2)
    return np.tensordot(cur_paths, w, axes=([-2], [0]))


def continuous_average(table):
    """Exact average over a uniform impact distribution (trapezoid on the dense table)."""
    imp = table["impact"]
    w = np.zeros(len(imp))
    d = np.diff(imp)
    w[:-1] += d / 2
    w[1:] += d / 2
    w /= w.sum()
    return np.tensordot(table["current"], w, axes=([2], [0]))


def shaper(dt, tp=2.0):
    """Unit-area 2 us cold-electronics shaping kernel on step dt [us]."""
    from firep.electronics import shaping_kernel
    return shaping_kernel("uboone", tp, dt, normalise="area")


def shaped(x, dt, tp=2.0):
    k = shaper(dt, tp)
    x = np.asarray(x)
    flat = x.reshape(-1, x.shape[-1])
    return np.array([np.convolve(r, k)[: len(r)] * dt for r in flat]).reshape(x.shape)
