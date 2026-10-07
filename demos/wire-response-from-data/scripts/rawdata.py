"""Real PDHD frames on the simulation's 500 ns grid.

The PDHD ADCs sample every 512 ns; WCT simulates (and production processing
works) at 500 ns.  As in production, the very first step on raw data is
Fourier resampling from 512 ns to 500 ns by the LMN method (wire-cell-toolkit
util/LMN.h; wire-cell-python wirecell/util/lmn.py, whose 1-D functions this
module follows for 2-D frames):

- the frame is padded, per channel, to a *rational* size: a multiple of the
  smallest number of samples whose duration is a whole number of both
  periods (125 x 512 ns = 128 x 500 ns = 64 us); the padding is a linear
  ramp from the last sample back to the first, as lmn.rational's default,
  so the periodic extension has no step;
- the spectrum is zero-padded (upsampling; the Nyquist bin of an even input
  is dropped, as lmn.resample does) and transformed back with interpolation
  normalisation, so sample values keep their amplitude;
- the padding is cut off again: sample j of the result is at time
  t0 + j * 500 ns, t0 the time of the first raw sample.
"""
import glob
from math import gcd

import numpy as np

RAW_TICK = 0.512    # us
SIM_TICK = 0.5      # us
ADC_PER_UNIT = 2 ** 14 / 1.4e-6         # simulated volts to ADC
PLANES = {"U": (0, 800), "V": (800, 1600), "W": (1600, 2560)}   # rows of an anode frame


def fshift(x, s):
    """Delay rows of x by s ticks (fractional, circular Fourier shift)."""
    n = x.shape[-1]
    k = np.fft.rfftfreq(n)
    return np.fft.irfft(np.fft.rfft(x, axis=-1) * np.exp(-2j * np.pi * k * s), n, axis=-1)


def rational_size(Ts=RAW_TICK, Tr=SIM_TICK):
    """Smallest Ns with Ns * Ts a whole multiple of Tr (periods in us, ns-exact)."""
    a, b = round(Ts * 1000), round(Tr * 1000)
    return b // gcd(a, b)


def lmn_resample(x, Ts=RAW_TICK, Tr=SIM_TICK):
    """Resample rows of x (period Ts) to period Tr; returns (rows, ceil(N Ts/Tr)).

    Works both ways: 512 -> 500 ns (data to the simulation's grid) and
    500 -> 512 ns (simulation to raw format; the spectrum is truncated)."""
    x = np.asarray(x, dtype=float)
    n = x.shape[-1]
    nrat = rational_size(Ts, Tr)
    ns = -(-n // nrat) * nrat
    if ns > n:
        ramp = np.linspace(0.0, 1.0, ns - n + 2)[1:-1]
        pad = x[..., -1:] + (x[..., :1] - x[..., -1:]) * ramp
        x = np.concatenate([x, pad], axis=-1)
    nr = round(ns * Ts / Tr)
    S = np.fft.rfft(x, axis=-1)
    if ns % 2 == 0:
        S[..., -1] = 0.0
    R = np.zeros(x.shape[:-1] + (nr // 2 + 1,), dtype=complex)
    k = min(S.shape[-1], R.shape[-1] - (1 if nr % 2 == 0 else 0))   # downsampling truncates
    R[..., :k] = S[..., :k]
    y = np.fft.irfft(R, nr, axis=-1) * (nr / ns)
    keep = int(np.ceil(n * Ts / Tr))
    return y[..., :keep]


def coherent_groups(anode, shift=3):
    """PDHD coherent-noise groups (rows of an anode frame), as in the WCT noise
    filter (dunereco DUNEWireCell/pdhd/chndb-base.jsonnet): 20 groups of 40
    channels on U and on V, boundaries shifted cyclically by +shift on anodes
    0 and 2 and -shift on 1 and 3; 20 groups of 48 on W."""
    sh = shift if anode in (0, 2) else -shift
    U = [[(40 * g + sh + j) % 800 for j in range(40)] for g in range(20)]
    V = [[800 + (40 * g + sh + j) % 800 for j in range(40)] for g in range(20)]
    W = [list(range(1600 + 48 * g, 1600 + 48 * (g + 1))) for g in range(20)]
    return U + V + W


def coherent_subtract(x, anode, nsig=5.0, dilate=10):
    """Subtract each group's per-tick median (the coherent noise), in place.

    Samples beyond nsig robust sigmas of their channel, dilated by +-dilate
    ticks, are protected: left out of the median (a laser track crosses only a
    few channels of a group at a time).  Returns the subtracted coherent part.
    """
    sig = np.maximum(1.4826 * np.median(np.abs(x), axis=1), 0.5)
    hot = np.abs(x) > nsig * sig[:, None]
    if dilate:
        k = np.ones(2 * dilate + 1)
        hot = np.apply_along_axis(lambda r: np.convolve(r, k, "same") > 0, 1, hot)
    coh = np.zeros_like(x)
    for g in coherent_groups(anode):
        xs = np.where(hot[g], np.nan, x[g])
        ok = np.isfinite(xs).sum(0) >= max(3, len(g) // 4)
        med = np.zeros(x.shape[1])
        if ok.any():
            med[ok] = np.nanmedian(xs[:, ok], axis=0)
        coh[g] = med
    x -= coh
    return coh


def real_index(rundir):
    idx = {}
    for p in sorted(glob.glob(f"{rundir}/np04hd_raw_*.npz")):
        for t in np.load(p)["triggers"]:
            idx[int(t)] = p
    return idx


class RealFrames:
    """Baseline-subtracted real frames at 500 ns, with robust noise sigmas.

    With nf (default), coherent noise is subtracted after the resampling, as
    the production noise filter does (coherent_subtract).

    frame(trig, anode) -> (d, sig, t0): d[channel, j] at time t0 + j * 0.5 us,
    t0 = first raw tick * 0.512 us.  With raw=True the frame stays at 512 ns
    (j * 0.512 us) for inspection.
    """

    def __init__(self, rundir, raw=False, nf=True):
        self.idx = real_index(rundir)
        self.raw, self.nf = raw, nf
        self._p, self._f = None, None

    def __contains__(self, trig):
        return trig in self.idx

    def frame(self, trig, anode):
        p = self.idx[trig]
        if p != self._p:
            self._p, self._f = p, np.load(p)
        f = self._f
        x = f[f"frame_a{anode}_{trig}"].astype(float)
        x -= np.median(x, axis=1, keepdims=True)
        if not self.raw:
            x = lmn_resample(x)
        if self.nf:
            coherent_subtract(x, anode)
        sig = np.maximum(1.4826 * np.median(np.abs(x), axis=1), 0.5)
        return x, sig, int(f["ticks"][0]) * RAW_TICK


def sim_frame(sf, anode, event, adc_per_unit=ADC_PER_UNIT):
    """A WCT analog frame (channels in anode order, ADC units) and its first time (us)."""
    ch = sf[f"channels_orig{anode}_{event}"]
    x = sf[f"frame_orig{anode}_{event}"][np.argsort(ch)].astype(float) * adc_per_unit
    ti = sf[f"tickinfo_orig{anode}_{event}"]               # time (ns), period (ns), tbin
    return x, (float(ti[0]) + float(ti[2]) * float(ti[1])) * 1e-3


def on_grid(sim, n, o, pad=64):
    """m[:, j] = sim(j + o), j < n: rows of sim (at 500 ns) read from fractional
    index o on (zero outside sim); the fraction by a Fourier shift."""
    io = int(np.floor(o))
    fr = o - io
    lo, hi = io - pad, io + n + pad
    blk = np.zeros((sim.shape[0], hi - lo))
    a, b = max(lo, 0), min(hi, sim.shape[1])
    if b > a:
        blk[:, a - lo:b - lo] = sim[:, a:b]
    if fr:
        L = blk.shape[1]
        f = np.fft.rfftfreq(L)
        blk = np.fft.irfft(np.fft.rfft(blk, axis=-1) * np.exp(2j * np.pi * f * fr), L, axis=-1)
    return blk[:, pad:pad + n]


def best_lag(d, m, lag, up=10):
    """Shift s (ticks) maximising sum_t d(t) m(t - s), |s| <= lag."""
    n = d.shape[1]
    L = 1 << int(np.ceil(np.log2(2 * n)))
    c = np.fft.irfft(np.conj(np.fft.rfft(m, L, axis=1)) * np.fft.rfft(d, L, axis=1),
                     L * up, axis=1).sum(0) * up
    lags = np.arange(-int(lag * up), int(lag * up) + 1)
    vals = c[lags % (L * up)]
    j = int(np.argmax(vals))
    return lags[j] / up, vals[j]


class Aligner:
    """Put a simulated shot on a real frame's 500 ns grid.

    The simulation's sample i is taken at time i * 0.5 us on the data's clock
    (data sample j at t0 + j * 0.5 us), delayed by D ticks.  D is found once,
    on the first shot, by signed correlation over +-WIDE ticks; each shot then
    gets its own shift within +-LOCAL ticks (the laser's arrival jitter, up to
    ~70 ticks in run 32933).
    align() returns the simulation on the data grid and the total delay.
    """

    def __init__(self, wide=800, local=80):
        self.wide, self.local, self.D = wide, local, None

    def align(self, x, d, t0, local=None):
        n = d.shape[1]
        base = t0 / SIM_TICK
        if self.D is None:
            self.D, _ = best_lag(d, on_grid(x, n, base), self.wide, up=1)
        o = base - self.D
        s, _ = best_lag(d, on_grid(x, n, o), self.local if local is None else local, up=1)
        return on_grid(x, n, o - s), self.D + s


def masked_rows(mk, trig, anode):
    """Rows of the anode frame masked by track_mask.py for this shot (empty without a mask)."""
    if mk is None:
        return np.zeros(0, int)
    out = [mk[f"row_{trig}_{anode}_{P}"][mk[f"mask_{trig}_{anode}_{P}"]]
           for P in PLANES if f"mask_{trig}_{anode}_{P}" in mk]
    return np.concatenate(out) if out else np.zeros(0, int)
