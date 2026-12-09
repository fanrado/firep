"""Depos through a sampled field response and the electronics.

Positions are in one plane's frame: ``X`` across the electrodes (mm, electrode
``w`` at ``w * pitch``), ``Z`` along them (mm), ``T`` the time the charge
reaches the response plane (us).  ``sx``, ``st`` are Gaussian widths (mm, us);
zero is a point.

Two time schemes:

``fine``
    charge binned at the response table's tick (0.1 us), convolved with the
    response and the electronics there, and the ADC samples the result at
    its own tick.  The physical model.
``wct``
    what Wire-Cell's DepoTransform does: the charge is integrated over each
    ADC tick (``GausDesc::binint``), the response is Fourier-resampled to
    the ADC tick (``PlaneImpactResponse``) and convolved with the
    electronics sampled there.

Transverse: point charge goes onto the paths by the scheme's ``apply`` rule;
a Gaussian is first integrated over sub-bins of the path spacing (``nsub``
per spacing) and each sub-bin then shared the same way.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .elec import Electronics
from .tables import SampledResponse


@dataclass
class Depos:
    X: np.ndarray
    Z: np.ndarray
    T: np.ndarray
    Q: np.ndarray
    sx: np.ndarray
    st: np.ndarray

    @classmethod
    def make(cls, X, Z=0.0, T=0.0, Q=1.0, sx=0.0, st=0.0) -> "Depos":
        arrs = np.broadcast_arrays(*(np.atleast_1d(np.asarray(v, float)) for v in (X, Z, T, Q, sx, st)))
        return cls(*(a.copy() for a in arrs))

    def __len__(self):
        return len(self.X)

    @property
    def total(self) -> float:
        return float(self.Q.sum())


def morse_line(pitch: float, impact: float, length: float = 1.0, npts: int = 50,
               z0: float = 0.0, t0: float = 20.0, charge: float = 2.5e5) -> Depos:
    """One Morse track: ``npts`` point depos evenly along the electrode over
    ``length`` mm centred on ``z0``, at ``impact`` pitch fractions from
    electrode 0, total ``charge`` electrons.  Defaults are ``depo-morse``'s
    (1 mm, numpy.linspace's 50 points, 500 e/mm per 0.1 mm step)."""
    Z = np.linspace(z0 - 0.5 * length, z0 + 0.5 * length, npts) if npts > 1 else np.array([z0])
    return Depos.make(X=impact * pitch, Z=Z, T=t0, Q=charge / len(Z))


MORSE_IMPACTS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)


@dataclass
class Frame:
    wires: np.ndarray  # (nw,)
    t: np.ndarray  # (nt,) ADC sample times, us
    adc: np.ndarray  # (nw, nt) ADC counts (float unless quantized)
    tc: np.ndarray  # (ntc,) times of the current grid
    current: np.ndarray  # (nw, ntc) e/us induced current
    meta: dict = field(default_factory=dict)

    @property
    def tick(self) -> float:
        return float(self.t[1] - self.t[0])


def _binint(T, st, step, n):
    """Charge fractions of Gaussians (T, st) in bins [k step, (k+1) step)."""
    from math import erf
    out = []
    for t, s in zip(T, st):
        if s <= 0:
            k = int(math.floor(t / step + 1e-9))
            out.append((k, np.array([1.0])))
            continue
        lo = int(math.floor((t - 5 * s) / step))
        hi = int(math.ceil((t + 5 * s) / step))
        e = np.arange(lo, hi + 1) * step
        c = np.array([0.5 * (1 + erf((x - t) / (math.sqrt(2) * s))) for x in e])
        f = np.diff(c)
        out.append((lo, f / f.sum()))
    return out


def _transverse(X, sx, h, nsub):
    """(positions, fractions) per depo."""
    from math import erf
    out = []
    for x, s in zip(X, sx):
        if s <= 0:
            out.append((np.array([x]), np.array([1.0])))
            continue
        d = h / nsub
        lo = int(math.floor((x - 5 * s) / d))
        hi = int(math.ceil((x + 5 * s) / d))
        e = np.arange(lo, hi + 1) * d
        c = np.array([0.5 * (1 + erf((v - x) / (math.sqrt(2) * s))) for v in e])
        f = np.diff(c)
        out.append((0.5 * (e[1:] + e[:-1]), f / f.sum()))
    return out


def resample(R: np.ndarray, dt: float, T: float) -> np.ndarray:
    """Fourier (band-limited) resampling of the last axis from ``dt`` to ``T``."""
    r = int(round(T / dt))
    if r == 1:
        return R
    n = R.shape[-1]
    n = int(math.ceil(n / r)) * r
    no = n // r
    X = np.fft.rfft(R, n, axis=-1)[..., : no // 2 + 1]
    return np.fft.irfft(X, no, axis=-1) * (no / n)


def _fftconv(a, b, n):
    return np.fft.irfft(np.fft.rfft(a, n) * np.fft.rfft(b, n), n)


def simulate(depos: Depos, sr: SampledResponse, elec: Electronics, time_mode: str = "fine",
             wires: tuple[int, int] | None = None, tmax: float | None = None,
             nsub: int = 8) -> Frame:
    """Fold ``depos`` through the sampled response ``sr`` and ``elec``."""
    tab = sr.table
    T = elec.tick
    if time_mode == "fine":
        step = tab.tick
        R_all = sr.R
    elif time_mode == "wct":
        step = T
        R_all = resample(sr.R, tab.tick, T)
    else:
        raise ValueError(f"time_mode {time_mode!r}")
    ratio = int(round(T / step))
    if abs(ratio * step - T) > 1e-9:
        raise ValueError("the ADC tick must be a multiple of the response tick")
    nR = R_all.shape[-1]
    if tmax is None:
        tmax = float(depos.T.max() + 5 * depos.st.max()) + nR * step + 12.0
    nq = int(math.ceil(tmax / step))
    ek = elec.kernel(step)
    resolved = sr.scheme.along == "resolved"
    nz = tab.nz
    L = tab.along_length or 1.0

    # ---- charge on (cell, path, along bin) x time
    acc: dict[tuple[int, int, int | None], np.ndarray] = {}
    tbins = _binint(depos.T, depos.st, step, nq)
    tpos = _transverse(depos.X, depos.sx, sr.h, nsub)
    for i in range(len(depos)):
        k0, ft = tbins[i]
        xs, fx = tpos[i]
        cells, ks, w = sr.weights(xs)
        l = int(math.floor((depos.Z[i] % L) / L * nz)) % nz if resolved else None
        lo, hi = max(k0, 0), min(k0 + len(ft), nq)
        if hi <= lo:
            continue
        for a in range(len(xs)):
            for b in range(2):
                wt = w[a, b] * fx[a] * depos.Q[i]
                if wt == 0:
                    continue
                key = (int(cells[a, b]), int(ks[a, b]), l)
                q = acc.get(key)
                if q is None:
                    q = acc[key] = np.zeros(nq)
                q[lo:hi] += wt * ft[lo - k0:hi - k0]

    # ---- electrodes
    cells = [key[0] for key in acc] or [0]
    if wires is None:
        wires = (min(cells) + int(sr.offsets[0]), max(cells) + int(sr.offsets[-1]))
    wlist = np.arange(wires[0], wires[1] + 1)
    cur = np.zeros((len(wlist), nq))
    nf = 1 << int(math.ceil(math.log2(nq + nR)))
    Rh_cache: dict = {}
    for (c, k, l), q in acc.items():
        if (k, l) not in Rh_cache:
            R = R_all[:, k]
            if R.ndim == 3:
                R = R[:, l] if l is not None else R.mean(axis=1)
            Rh_cache[(k, l)] = np.fft.rfft(R, nf, axis=-1)
        I = np.fft.irfft(np.fft.rfft(q, nf)[None, :] * Rh_cache[(k, l)], nf, axis=-1)[:, :nq]
        for io, o in enumerate(sr.offsets):
            w = c + int(o)
            if wires[0] <= w <= wires[1]:
                cur[w - wires[0]] += I[io]
    # electronics on the current grid, then sample at the ADC tick
    nf2 = 1 << int(math.ceil(math.log2(nq + len(ek))))
    V = np.fft.irfft(np.fft.rfft(cur * step, nf2, axis=-1) * np.fft.rfft(ek, nf2)[None, :],
                     nf2, axis=-1)[:, :nq]
    adc = V[:, ::ratio]
    if elec.quantize:
        adc = np.rint(adc)
    tc = np.arange(nq) * step
    return Frame(wires=wlist, t=tc[::ratio].copy(), adc=adc, tc=tc, current=cur,
                 meta=dict(time_mode=time_mode, scheme=sr.scheme.name, charge=depos.total,
                           table=tab.label, plane=tab.plane))
