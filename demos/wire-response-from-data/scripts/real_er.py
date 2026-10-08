#!/usr/bin/env python3
"""Separate the electronics response from the field response: the shaping time per plane.

    real_er.py RUNDIR TRIGGERS.txt OUTDIR --tag TAG --anode A --mask MASK.npz
               NAME=SIM.npz [...] [--shaping 1.8,2.6,0.1] [--step 2] [--nominal 2.2]

The simulation convolves the field response with one electronics response,
the cold-electronics shaper at its nominal 2.2 us (and 14 mV/fC).  If the
real shaping differs, part of every data-model difference attributed to the
field response is the electronics'.  The two are separable because the
electronics is common to every plane, while the field response is not.  A
collection plane's field response is a short unipolar spike, so its pulse
shape is mostly the electronics; the induction planes see the same shaper
with their own bipolar field responses.

For each shaping time tau on a grid the simulated shots are re-shaped, with
no new simulation, by the ratio of the two electronics spectra:

    m_tau = IFFT[ FFT(m) * E_tau(f) E_2.2(f)* / (|E_2.2(f)|^2 + eps) ]

(E the cold-electronics impulse response at equal peak gain; eps
regularises where E_2.2 vanishes, above the band the data carry).  Each
re-shaped shot is scored as in real_shape.py: the real frame (LMN 500 ns,
coherent noise subtracted) and the simulation aligned (rawdata.Aligner);
per strong channel a lag within +-3 ticks and a free amplitude; the
residual fraction within +-40 ticks of the simulated hit; the track-mask
channels left out.  Every STEP-th shot is used.

Per plane and candidate: the residual against tau, its minimum and the best
tau (parabola through the lowest three points).  If the electronics is
right and common, every plane's best tau is near the nominal; a shift
common to all planes is the electronics; a plane-specific preference is
field response (or the model's diffusion).

Writes OUTDIR/er-TAG.csv, er-TAG.pdf and er-TAG.tex.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))
from rawdata import PLANES, RealFrames, Aligner, sim_frame, fshift, masked_rows, SIM_TICK  # noqa: E402

KEYS = {"G-nom": "Gnom", "G-bad": "Gbad", "G-bad-T": "GbadT", "P0": "Pzero", "Pfloat": "Pfloat",
        "Pbfloat": "Pbfloat", "L2": "Ltwo", "L2T": "Ltwot", "P-nom": "Pnom", "L2-nom": "Ltwonom",
        "L2T-nom": "Ltwotnom"}


def coldelec(t_us, shaping_us):
    """WCT/wire-cell-python cold-electronics impulse response (arbitrary gain), t in us."""
    t = np.asarray(t_us, float) / shaping_us
    e = (4.31054 * np.exp(-2.94809 * t)
         - 2.6202 * np.exp(-2.82833 * t) * np.cos(1.19361 * t)
         - 2.6202 * np.exp(-2.82833 * t) * np.cos(1.19361 * t) * np.cos(2.38722 * t)
         + 0.464924 * np.exp(-2.40318 * t) * np.cos(2.5928 * t)
         + 0.464924 * np.exp(-2.40318 * t) * np.cos(2.5928 * t) * np.cos(5.18561 * t)
         + 0.762456 * np.exp(-2.82833 * t) * np.sin(1.19361 * t)
         - 0.762456 * np.exp(-2.82833 * t) * np.cos(2.38722 * t) * np.sin(1.19361 * t)
         + 0.762456 * np.exp(-2.82833 * t) * np.cos(1.19361 * t) * np.sin(2.38722 * t)
         - 2.6202 * np.exp(-2.82833 * t) * np.sin(1.19361 * t) * np.sin(2.38722 * t)
         - 0.327684 * np.exp(-2.40318 * t) * np.sin(2.5928 * t)
         + 0.327684 * np.exp(-2.40318 * t) * np.cos(5.18561 * t) * np.sin(2.5928 * t)
         - 0.327684 * np.exp(-2.40318 * t) * np.cos(2.5928 * t) * np.sin(5.18561 * t)
         + 0.464924 * np.exp(-2.40318 * t) * np.sin(2.5928 * t) * np.sin(5.18561 * t))
    # WCT cuts the response at 10 us for the nominal 2.2 us; the cut scales with the shaping
    e[(np.asarray(t_us) <= 0) | (np.asarray(t_us) >= 10.0 * shaping_us / 2.2)] = 0.0
    return e


def reshape_filter(n, tau, nominal, eps=1e-3):
    """Frequency-domain factor turning shaping NOMINAL into TAU (equal peak gain), length n."""
    t = np.arange(n) * SIM_TICK
    e0 = coldelec(t, nominal)
    e1 = coldelec(t, tau)
    e0 /= e0.max()
    e1 /= e1.max()
    E0, E1 = np.fft.rfft(e0), np.fft.rfft(e1)
    return E1 * np.conj(E0) / (np.abs(E0) ** 2 + eps * np.abs(E0).max() ** 2)


def lag_scan(d, m, lag, up=10):
    n = d.shape[1]
    L = 1 << int(np.ceil(np.log2(2 * n)))
    c = np.fft.irfft(np.conj(np.fft.rfft(m, L, axis=1)) * np.fft.rfft(d, L, axis=1),
                     L * up, axis=1) * up
    lags = np.arange(-int(lag * up), int(lag * up) + 1)
    return lags[np.argmax(c[:, lags % (L * up)], axis=1)] / up


def score(d, m, masked, win=40, frac=0.2, jitter=3.0):
    """Per plane: (residual energy, data energy) with per-channel lag and amplitude."""
    out = {}
    for P, (lo, hi) in PLANES.items():
        mm, dd = m[lo:hi], d[lo:hi]
        pk = np.abs(mm).max(1)
        on = np.flatnonzero((pk > frac * max(pk.max(), 1e-30)) & ~masked[lo:hi])
        if len(on) < 5:
            continue
        cl = lag_scan(dd[on], mm[on], jitter)
        r = e = 0.0
        n = dd.shape[1]
        for j, c in enumerate(on):
            mc = fshift(mm[c][None], cl[j])[0]
            t = int(np.argmax(np.abs(mc)))
            a, b = max(0, t - win), min(n, t + win + 1)
            x, y = mc[a:b], dd[c, a:b]
            amp = (x @ y) / max(x @ x, 1e-30)
            r += np.sum((y - amp * x) ** 2)
            e += y @ y
        out[P] = (r, e)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("rundir")
    ap.add_argument("triggers")
    ap.add_argument("outdir")
    ap.add_argument("sims", nargs="+")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--anode", type=int, default=0)
    ap.add_argument("--mask", required=True)
    ap.add_argument("--shaping", default="1.8,2.6,0.1")
    ap.add_argument("--nominal", type=float, default=2.2)
    ap.add_argument("--step", type=int, default=2)
    a = ap.parse_args()
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    trigs = [int(x) for x in open(a.triggers).read().split()]
    frames = RealFrames(a.rundir)
    mk = np.load(a.mask)
    lo, hi, st = (float(x) for x in a.shaping.split(","))
    taus = np.round(np.arange(lo, hi + 1e-9, st), 3)
    rows = []
    for spec in a.sims:
        name, path = spec.split("=", 1)
        if "@" in path:
            path = path.rsplit("@", 1)[0]
        sf = np.load(path)
        al = Aligner(wide=800, local=80)
        acc = {(P, tau): [0.0, 0.0] for P in PLANES for tau in taus}
        filt = None
        for i in range(0, len(trigs), a.step):
            trig = trigs[i]
            d, sig, t0 = frames.frame(trig, a.anode)
            m, _ = al.align(sim_frame(sf, a.anode, 100 + i)[0], d, t0)
            if (d * m).sum() / max((m * m).sum(), 1e-30) < 0.2:
                continue                      # misaligned or no beam
            masked = np.zeros(d.shape[0], bool)
            masked[masked_rows(mk, trig, a.anode)] = True
            n = d.shape[1]
            L = 1 << int(np.ceil(np.log2(n + 64)))
            if filt is None:
                filt = {tau: reshape_filter(L, tau, a.nominal) for tau in taus}
            M = np.fft.rfft(m, L, axis=1)
            for tau in taus:
                mt = np.fft.irfft(M * filt[tau], L, axis=1)[:, :n]
                for P, (r, e) in score(d, mt, masked).items():
                    acc[P, tau][0] += r
                    acc[P, tau][1] += e
        for P in PLANES:
            for tau in taus:
                r, e = acc[P, tau]
                if e > 0:
                    rows.append(dict(fr=name, plane=P, tau=float(tau), res=r / e))
        print(f"{name}: " + "  ".join(
            f"{P} " + " ".join(f"{acc[P, t][0] / acc[P, t][1]:.3f}" for t in taus if acc[P, t][1] > 0)
            for P in PLANES), flush=True)

    with open(out / f"er-{a.tag}.csv", "w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    names = list(dict.fromkeys(r["fr"] for r in rows))
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    lines = [f"% generated by {Path(__file__).name}; do not edit"]
    for j, P in enumerate(PLANES):
        for nm in names:
            v = [(r["tau"], r["res"]) for r in rows if r["fr"] == nm and r["plane"] == P]
            if not v:
                continue
            t_, y_ = np.array(v).T
            ax[j].plot(t_, 100 * y_, "o-", ms=3, label=nm)
            k = int(np.argmin(y_))
            k = min(max(k, 1), len(t_) - 2)
            c = np.polyfit(t_[k - 1:k + 2], y_[k - 1:k + 2], 2)
            best = -c[1] / (2 * c[0]) if c[0] > 0 else t_[int(np.argmin(y_))]
            ymin = float(np.min(y_))
            print(f"  {nm} {P}: best shaping {best:.2f} us (residual {100*ymin:.2f}% vs "
                  f"{100*y_[np.argmin(np.abs(t_ - a.nominal))]:.2f}% at {a.nominal} us)")
            key = KEYS.get(nm, "X")
            lines += [f"\\newcommand{{\\{a.tag}{key}{P}Best}}{{{best:.2f}}}",
                      f"\\newcommand{{\\{a.tag}{key}{P}Min}}{{{100*ymin:.1f}}}",
                      f"\\newcommand{{\\{a.tag}{key}{P}Nom}}{{{100*y_[np.argmin(np.abs(t_ - a.nominal))]:.1f}}}"]
        ax[j].axvline(a.nominal, color="k", ls=":", lw=0.8)
        ax[j].set(xlabel="shaping time (us)", ylabel="shape residual (%)", title=f"{P}, anode {a.anode}")
        ax[j].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(out / f"er-{a.tag}.pdf")
    (out / f"er-{a.tag}.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
