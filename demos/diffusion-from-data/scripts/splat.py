#!/usr/bin/env python3
"""DepoFluxSplat against sim + SP for horizontal muons.

    splat.py OUT.json --truth NAME=SPEC ... [--sp NAME=SPEC ...] [--dl 4.0]

For each truth response (what the simulation uses) and SP response (what
the deconvolution assumes):

1. The Morse procedure (wire-cell-python ``wirecell-gen depo-morse`` /
   ``morse-summary`` / ``morse-splat``): lines of point charges along the
   wires at the six FR impact positions 0, 0.1, ..., 0.5 pitch, no
   diffusion, through sim + SP.  The plane's channels are summed and the
   six tracks' waveforms added; a Gaussian fitted to that total in tick
   units (wirecell.gen.morse.wave_peaks: mask = [left - FWHM, right + FWHM]
   about the peak) is ``smear_long``.
2. Splat (Wire-Cell DepoFluxSplat): the post-drift depo Gaussian with
   sigma^2 = sigma_d^2 + (smear_long * tick)^2, integrated over each tick
   (GausDesc::binint).  An isochronous track is uniform across the wires,
   so the transverse smearing does not change the time profile.
3. Widths of splat and of sim + SP line-source signals against drift
   distance; linear fits as in scan.py.

Everything is noise-free and averaged over 8 sampling phases.  The Morse
lines are taken height-averaged in the crossed models.
"""
import argparse
import bz2
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit
from scipy.signal import find_peaks, peak_widths
from scipy.special import erf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import forward as F  # noqa: E402
import sbnd  # noqa: E402

T = sbnd.TICK
LGRID = np.arange(200.0, 2001.0, 150.0)
PHASES = np.linspace(0.0, T, 8, endpoint=False)
IMPACTS = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])      # pitch fractions (Morse default)


# ---------------------------------------------------------------------------
# per-impact (Morse-line) responses
# ---------------------------------------------------------------------------

def impact_current_firep(fr, u):
    """Plane-summed current from an electron at impact u (pitch fraction),
    averaged over height along the wire."""
    iu = int(np.argmin(np.abs(np.abs(fr.u) - u))) if u >= 0.5 - 1e-9 else int(np.argmin(np.abs(fr.u - u)))
    return fr.cur[iu].sum(axis=1).mean(axis=0)


class GarfieldPaths:
    """Per-path collection currents of a Wire-Cell response file (e/us,
    collected electron = +1), with mirror symmetry r(p) = r(-p)."""

    def __init__(self, path=F.GARFIELD, plane=2):
        d = json.load(bz2.open(path))["FieldResponse"]
        pl = d["planes"][plane]["PlaneResponse"]
        self.pitch = float(pl["pitch"])
        self.tick = float(d["period"]) * 1e-3
        self.paths = {round(p["PathResponse"]["pitchpos"], 2):
                      -np.array(p["PathResponse"]["current"]["array"]["elements"]) * 1e3
                      for p in pl["paths"]}

    def lookup(self, p):
        for q in (round(p, 2), round(-p, 2)):
            if q in self.paths:
                return self.paths[q]
        return None

    def impact_current(self, u):
        x = u * self.pitch
        tot = 0.0
        for k in range(-10, 11):
            r = self.lookup(x - k * self.pitch)
            if r is not None:
                tot = tot + r
        return tot


def adc_from_current(cur, dt, sig_t=0.0, phase=0.0, pad=40.0):
    """ADC samples (noise-free, analog) for a current (e/us per electron)."""
    g = F.gaussian_kernel(sig_t, dt)
    ek = sbnd.elec_kernel(dt)
    npad = int(pad / dt)
    x = np.concatenate([np.zeros(npad), cur, np.zeros(npad + len(ek))]) * dt
    y = np.convolve(np.convolve(x, g, mode="same"), ek)[: len(x)]
    t = (np.arange(len(x)) - npad) * dt
    ta = np.arange(math.ceil((t[0] - phase) / T), math.floor((t[-1] - phase) / T)) * T + phase
    return ta, np.interp(ta, t, y)


# ---------------------------------------------------------------------------
# wirecell.gen.morse.wave_peaks, for one peak, in tick (index) units
# ---------------------------------------------------------------------------

def _gauss(x, A, mu, sigma):
    return A * np.exp(-0.5 * ((x - mu) / sigma) ** 2) / (sigma * math.sqrt(2 * math.pi))


def morse_fit(wave):
    """Gaussian sigma [ticks] of the largest peak, fitted as wave_peaks does."""
    wave = np.asarray(wave, dtype=float)
    peaks = find_peaks(wave, height=0.1 * np.max(wave))[0]
    pk = int(peaks[np.argmax(wave[peaks])])
    fwhm, hh, left, right = (w[0] for w in peak_widths(wave, [pk], rel_height=0.5))
    mask = slice(max(int(round(left - fwhm)), 0), int(round(right + fwhm)))
    tofit = np.zeros_like(wave)
    tofit[mask] = wave[mask]
    iota = np.arange(wave.size, dtype=float)
    p, _ = curve_fit(_gauss, iota, tofit, p0=(tofit.sum(), pk, 0.5 * fwhm), maxfev=10000)
    return abs(p[2])


def morse_smear(truth, sp, impact_currents, weights=None):
    """smear_long [ticks] per sampling phase (``weights``: per impact; the
    Morse procedure weights its six impacts equally)."""
    w = np.ones(len(impact_currents)) if weights is None else np.asarray(weights, float)
    out = []
    for ph in PHASES:
        tot = None
        for cur, wi in zip(impact_currents, w):
            ta, a = adc_from_current(cur, truth_tick(truth), 0.0, ph)
            q = wi * F.deconvolve(a, sp)
            tot = q if tot is None else tot + q
        out.append(morse_fit(tot))
    return np.array(out)


def truth_tick(fr):
    return fr.tick


# ---------------------------------------------------------------------------
# splat
# ---------------------------------------------------------------------------

def splat_wave(sig_t, phase, half=40.0):
    """Charge per tick of a unit Gaussian of width sig_t [us] centred at
    t = 0, integrated over ticks whose edges are at phase + k T."""
    edges = np.arange(math.floor((-half - phase) / T), math.ceil((half - phase) / T) + 1) * T + phase
    s = max(sig_t, 1e-9)
    c = 0.5 * erf(edges / (math.sqrt(2) * s))
    return 0.5 * (edges[1:] + edges[:-1]), np.diff(c)


SIG_GRID = np.linspace(0.0, 1.6, 33)     # us, diffusion widths for method 3


def splat_table(s_ticks):
    """Phase-averaged splat width^2 against diffusion width (method 3)."""
    tab = {k: [] for k in ("morse", "rms", "fwhm")}
    for sd in SIG_GRID:
        acc = {k: [] for k in tab}
        for ph in PHASES:
            ta, q = splat_wave(math.sqrt(sd ** 2 + (s_ticks * T) ** 2), ph)
            for k, w in widths(ta, q).items():
                acc[k].append(w)
        for k in tab:
            tab[k].append(float(np.mean(acc[k])))
    return {k: np.array(v) for k, v in tab.items()}


def method3(table, w2, td, v):
    """Invert widths with a forward table; fit sigma_d^2 vs t_d (free, origin)."""
    sd2 = np.interp(w2, table, SIG_GRID ** 2, left=np.nan, right=np.nan)
    ok = np.isfinite(sd2)
    c0, sl, _ = linfit(td[ok], sd2[ok])
    sl0 = float((td[ok] @ sd2[ok]) / (td[ok] @ td[ok]))
    k = v ** 2 / 2 / sbnd.CM2S
    return dict(dl=sl * k, offset=c0, dl_origin=sl0 * k, sd2=sd2.tolist())


def widths(ta, q):
    return dict(morse=(morse_fit(q) * T) ** 2, rms=F.width_rms(ta, q) ** 2,
                fwhm=F.width_fwhm(ta, q) ** 2)


def linfit(x, y):
    A = np.column_stack((np.ones_like(x), x))
    c, *_ = np.linalg.lstsq(A, y, rcond=None)
    return float(c[0]), float(c[1]), float(np.sqrt(np.mean((y - A @ c) ** 2)))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out")
    ap.add_argument("--truth", nargs="+", required=True)
    ap.add_argument("--sp", nargs="+", default=["garfield=garfield"])
    ap.add_argument("--dl", type=float, default=4.0)
    ap.add_argument("--temperature", type=float, default=88.4)
    a = ap.parse_args()
    truths = dict(s.split("=", 1) for s in a.truth)
    sps = dict(s.split("=", 1) for s in a.sp)
    R = {k: F.load_response(v) for k, v in {**truths, **sps}.items()}
    gp = GarfieldPaths()
    tr = F.Transport(d_long=a.dl)
    res = dict(dl_true=a.dl, tick=T, L=LGRID.tolist(), impacts=IMPACTS.tolist(), rows=[])
    for tname in truths:
        fr = R[tname]
        v = F.bulk_speed(fr, tr, a.temperature)
        td = (LGRID - sbnd.RESPONSE_PLANE) / v
        sig_d = np.sqrt(2 * a.dl * sbnd.CM2S * td) / v
        if tname == "garfield":
            imp = [gp.impact_current(u) for u in IMPACTS]
        else:
            imp = [impact_current_firep(fr, u) for u in IMPACTS]
        for sname in [s for s in sps] + ([tname] if tname not in sps else []):
            sp = R[sname] if sname in R else fr
            smear = morse_smear(fr, sp, imp)
            s_mean = float(smear.mean())
            # diagnostics: trapezoid weights, and all start positions uniformly
            s_trap = float(morse_smear(fr, sp, imp, [0.5, 1, 1, 1, 1, 0.5]).mean())
            if tname == "garfield":
                s_unif = s_trap
            else:
                s_unif = float(morse_smear(fr, sp, [fr.cur[i].sum(axis=1).mean(axis=0)
                                                    for i in range(fr.nu)]).mean())
            table = splat_table(s_mean)
            # splat and sim+SP widths against drift distance
            ws = {k: [] for k in ("morse", "rms", "fwhm")}
            wp = {k: [] for k in ("morse", "rms", "fwhm")}
            for L, sd in zip(LGRID, sig_d):
                acc_s = {k: [] for k in ws}
                acc_p = {k: [] for k in ws}
                for ph in PHASES:
                    ta, q = splat_wave(math.sqrt(sd ** 2 + (s_mean * T) ** 2), ph)
                    for k, w in widths(ta, q).items():
                        acc_s[k].append(w)
                    _, _, ta2, adc = F.waveform_ens(fr, L, tr, a.temperature, phase=ph)
                    q2 = F.deconvolve(adc, sp)
                    for k, w in widths(ta2, q2).items():
                        acc_p[k].append(w)
                for k in ws:
                    ws[k].append(float(np.mean(acc_s[k])))
                    wp[k].append(float(np.mean(acc_p[k])))
            row = dict(truth=tname, sp=sname, v=v, smear_ticks=s_mean,
                       smear_ticks_phase=smear.tolist(), smear_sq=(s_mean * T) ** 2,
                       smear_trap_ticks=s_trap, smear_unif_ticks=s_unif)
            for k in ws:
                s0, sl, rr = linfit(td, np.array(ws[k]))
                row[f"splat_{k}"] = dict(s2=ws[k], sigma0_sq=s0, dl=sl * v ** 2 / 2 / sbnd.CM2S, resid=rr)
                s0, sl, rr = linfit(td, np.array(wp[k]))
                row[f"simsp_{k}"] = dict(s2=wp[k], sigma0_sq=s0, dl=sl * v ** 2 / 2 / sbnd.CM2S, resid=rr)
                # method 3 on sim+SP widths: splat as the forward function, and
                # the naive one, W^2 = (smear_long * tick)^2 + sigma_d^2
                row[f"m3splat_{k}"] = method3(table[k], np.array(wp[k]), td, v)
                naive = SIG_GRID ** 2 + (s_mean * T) ** 2
                row[f"m3naive_{k}"] = method3(naive, np.array(wp[k]), td, v)
            res["rows"].append(row)
            print(f"truth {tname:8s} sp {sname:8s} smear_long {s_mean:.4f} ticks "
                  f"(phase {smear.min():.4f}..{smear.max():.4f}) -> (sT)^2 {(s_mean * T) ** 2:.4f} us^2", flush=True)
            print(f"   Morse smear: equal {s_mean:.4f}, trapezoid {s_trap:.4f}, uniform {s_unif:.4f} ticks")
            for k in ("morse", "rms", "fwhm"):
                sp_, si = row[f"splat_{k}"], row[f"simsp_{k}"]
                m3, m3n = row[f"m3splat_{k}"], row[f"m3naive_{k}"]
                print(f"   {k:5s}  splat: sigma0^2 {sp_['sigma0_sq']:.4f} D_L {sp_['dl']:.3f}   "
                      f"sim+SP: sigma0^2 {si['sigma0_sq']:.4f} D_L {si['dl']:.3f}   "
                      f"m3(splat) free {m3['dl']:.3f} origin {m3['dl_origin']:.3f}  "
                      f"m3(naive) origin {m3n['dl_origin']:.3f}", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
