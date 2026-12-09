"""Peak measures: ``wirecell.gen.morse`` reimplemented, and alternatives.

:func:`wave_peak` is ``wave_peaks`` for one peak: find peaks above 10% of the
maximum, take the FWHM of the chosen one, zero everything outside
``[left - FWHM, right + FWHM]`` and least-squares fit a normalised Gaussian
against the sample *index*.  Wire-Cell picks the total peak by position (the
plane'th in time); here the highest peak is taken, which is the same for a
frame holding one plane's tracks.  The one deviation: a mask that would start
before index 0 is clamped (Python's negative slice would wrap).

:func:`morse_summary` is ``frame_peaks`` + ``morse-splat`` over per-track
frames: ``smear_long`` is the fitted sigma of the channel-summed sum of all
tracks (ticks); ``smear_tran`` is the mean over tracks of the sigma fitted to
each track's channel profile at the total's peak tick (wires).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict, field

import numpy as np

SQRT2PI = math.sqrt(2 * math.pi)


def gauss(x, A, mu, sigma):
    return A * np.exp(-0.5 * ((x - mu) / sigma) ** 2) / (sigma * SQRT2PI)


@dataclass
class WavePeak:
    peak: int
    fwhm: float
    hh: float
    left: float
    right: float
    tot: float
    mask: tuple[int, int]
    A: float | None
    mu: float | None
    sigma: float | None
    rms: float | None = None
    sigma_binned: float | None = None  # erf-binned Gaussian fit (copes with sigma < 1 bin)

    def to_dict(self):
        return asdict(self)

    def model(self, x):
        if self.sigma is None:
            return np.zeros_like(np.asarray(x, float))
        return gauss(np.asarray(x, float), self.A, self.mu, self.sigma)


def wave_peak(wave: np.ndarray, threshold: float = 0.1, which: str | int = "highest",
              at: int | None = None) -> WavePeak:
    """``at``: fit the peak at this sample instead of choosing one."""
    from scipy.optimize import curve_fit
    from scipy.signal import find_peaks, peak_widths

    wave = np.asarray(wave, dtype=float)
    peaks = find_peaks(wave, height=threshold * np.max(wave))[0]
    if len(peaks) == 0:
        peaks = np.array([int(np.argmax(wave))])
    if at is not None:
        pk = int(at)
    elif which == "highest":
        pk = int(peaks[np.argmax(wave[peaks])])
    else:
        pk = int(peaks[int(which)])
    fwhm, hh, left, right = (float(w[0]) for w in peak_widths(wave, [pk], rel_height=0.5))
    lo = max(int(round(left - fwhm)), 0)
    hi = int(round(right + fwhm))
    tofit = np.zeros_like(wave)
    tofit[lo:hi] = wave[lo:hi]
    iota = np.arange(wave.size, dtype=int)
    A = float(np.sum(tofit))
    try:
        p, _ = curve_fit(gauss, iota, tofit, p0=(A, pk, 0.5 * fwhm if fwhm > 0 else 0.5))  # default maxfev, as Wire-Cell
        A_, mu, sg = float(p[0]), float(p[1]), abs(float(p[2]))
    except RuntimeError:
        A_ = mu = sg = None
    seg = wave[lo:hi]
    x = np.arange(lo, lo + len(seg))
    tot = seg.sum()
    rms = None
    if tot > 0:
        m = (x * seg).sum() / tot
        rms = math.sqrt(max(((x - m) ** 2 * seg).sum() / tot, 0.0))
    return WavePeak(peak=pk, fwhm=fwhm, hh=hh, left=left, right=right, tot=A,
                    mask=(lo, hi), A=A_, mu=mu, sigma=sg, rms=rms,
                    sigma_binned=binned_sigma(wave, lo, hi, pk))


def binned(x, A, mu, sigma):
    """A Gaussian of total A integrated over unit bins centred on x."""
    from scipy.special import erf
    s = abs(sigma) * math.sqrt(2) + 1e-12
    return 0.5 * A * (erf((x + 0.5 - mu) / s) - erf((x - 0.5 - mu) / s))


def binned_sigma(wave, lo, hi, pk):
    """Sigma [bins] of a bin-integrated Gaussian fitted over the mask."""
    from scipy.optimize import curve_fit
    lo, hi = max(min(lo, pk - 3), 0), min(max(hi, pk + 4), len(wave))
    x = np.arange(lo, hi, dtype=float)
    y = np.asarray(wave, float)[lo:lo + len(x)]
    if len(x) < 3:
        return None
    try:
        p, _ = curve_fit(binned, x, y, p0=(y.sum(), float(pk), 0.7), maxfev=20000,
                         bounds=([-np.inf, x[0] - 1, 1e-3], [np.inf, x[-1] + 1, len(x)]))
        return abs(float(p[2]))
    except (RuntimeError, ValueError):
        return None


@dataclass
class MorseSummary:
    smear_long: float  # ticks
    smear_tran: float  # wires (pitches)
    total: WavePeak
    tick: list[WavePeak]  # per track, longitudinal
    chan: list[WavePeak]  # per track, transverse
    weights: list[float]
    extra: dict = field(default_factory=dict)

    def to_dict(self):
        return dict(smear_long=self.smear_long, smear_tran=self.smear_tran,
                    total=self.total.to_dict(), tick=[w.to_dict() for w in self.tick],
                    chan=[w.to_dict() for w in self.chan], weights=self.weights, extra=self.extra)


def morse_summary(signals: list[np.ndarray], weights=None) -> MorseSummary:
    """``signals``: per track, deconvolved charge (nw, nt) on a common grid."""
    w = np.ones(len(signals)) if weights is None else np.asarray(weights, float)
    total = sum(wi * s.sum(axis=0) for wi, s in zip(w, signals))
    tp = wave_peak(total)
    ticks = [wave_peak(s.sum(axis=0)) for s in signals]
    chans = transverse_peaks([_masked(s, tp)[:, tp.peak] for s in signals])
    good = [c.sigma for c in chans if c.sigma]
    st = float(np.mean(good)) if good else float("nan")
    # weighted mean of transverse sigmas (Morse is unweighted), and RMS widths
    extra = dict(
        smear_tran_weighted=float(np.average([c.sigma or np.nan for c in chans], weights=w)),
        rms_long_total=tp.rms,
        rms_tran=[c.rms for c in chans],
        binned_long_total=tp.sigma_binned,
        binned_tran=[c.sigma_binned for c in chans],
        binned_tran_mean=_mean([c.sigma_binned for c in chans]),
        binned_long_tracks=[t.sigma_binned for t in ticks],
        fit_long_tracks=[t.sigma for t in ticks],
        failed_tran=sum(1 for c in chans if not c.sigma),
    )
    return MorseSummary(smear_long=float(tp.sigma) if tp.sigma else float("nan"), smear_tran=st,
                        total=tp, tick=ticks, chan=chans, weights=w.tolist(), extra=extra)


def _mean(v):
    v = [x for x in v if x is not None and np.isfinite(x)]
    return float(np.mean(v)) if v else float("nan")


def _masked(s, tp):
    patch = np.zeros_like(s)
    lo, hi = tp.mask
    patch[:, lo:hi] = s[:, lo:hi]
    return patch


def transverse_peaks(profiles: list[np.ndarray], gap: int = 12, threshold: float = 0.1) -> list[WavePeak]:
    """Wire-Cell fits every track's channel peak on one channel wave holding
    all the tracks (``frame_peaks``), and SciPy's FWHM is measured from each
    peak's prominence, which the neighbours' undershoots change.  Build that
    composite (tracks ``gap`` zero channels apart, as ``depo-morse``'s 25
    pitch jumps leave them), find its peaks above ``threshold`` of the
    maximum, and fit each track's highest one.  A track without a peak above
    threshold gets no fit, as in Wire-Cell.  Results are in each track's own
    channel numbering."""
    from scipy.signal import find_peaks

    parts, starts, pos = [np.zeros(gap)], [], gap
    for p in profiles:
        starts.append(pos)
        parts += [p, np.zeros(gap)]
        pos += len(p) + gap
    comp = np.concatenate(parts)
    found = find_peaks(comp, height=threshold * np.max(comp))[0]
    out = []
    for st, p in zip(starts, profiles):
        mine = [int(k) for k in found if st <= k < st + len(p)]
        if not mine:
            out.append(WavePeak(peak=int(np.argmax(p)), fwhm=float("nan"), hh=float("nan"),
                                left=float("nan"), right=float("nan"), tot=float(p.sum()), mask=(0, 0),
                                A=None, mu=None, sigma=None, rms=None,
                                sigma_binned=binned_sigma(p, 0, len(p), int(np.argmax(p)))))
            continue
        pk = max(mine, key=lambda k: comp[k])
        w = wave_peak(comp, threshold, at=pk)
        w.peak -= st
        w.left -= st
        w.right -= st
        w.mask = (w.mask[0] - st, w.mask[1] - st)
        if w.mu is not None:
            w.mu -= st
        w.sigma_binned = binned_sigma(p, max(w.mask[0], 0), w.mask[1], w.peak)
        out.append(w)
    return out
