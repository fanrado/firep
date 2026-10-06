#!/usr/bin/env python3
"""Waveform-shape comparison of real laser shots with WCT simulations.

    real_shape.py RUNDIR TRIGGERS.txt OUTDIR --tag TAG NAME=SIM.npz[@ANODE] [...]
                  [--real-tick 0.512] [--lag 15] [--jitter 3] [--frac 0.2]

The per-shot comparison (real_pershot.py) fits one amplitude and one time
shift per shot and leaves most of the signal unexplained, for two reasons
that are not field-response physics:

- the laser's ionization varies along the track, so channels differ in
  amplitude by tens of percent;
- the planes are offset in time relative to the simulation by several
  ticks; the U offset also appears on the healthy control APA.

This script absorbs both as nuisances and scores what remains: the shape.
Per shot and candidate (SIM.npz simulated with that candidate on ANODE,
default 0; frame events 100, 101, ... in TRIGGERS order):

1. coarse alignment: the nominal offset is found once by signed
   channel-wise correlation (+-800 ticks), the shot's shift by correlation
   within +-LAG ticks;
2. per plane: a time lag within +-LAG ticks (correlation over the plane's
   strong channels: simulated peak above FRAC of the plane's largest);
3. per strong channel: a lag within +-JITTER ticks of the plane lag (the
   measured track is good to about 2 ticks) and a free amplitude;
4. residual fraction sum (d - a m)^2 / sum d^2 over +-WIN ticks around each
   channel's simulated peak, summed over the plane's strong channels, and
   the noise floor sum sigma^2 / sum d^2 a perfect shape would leave.

Also reported: the ionization profile along the track.  The track is not
isochronous, so a channel's peak tick tells where along the track it looks.
The collection plane's per-channel amplitudes (data / simulation) against
peak tick give the profile g(t), smoothed with a running median.  Each
other plane's channels are then predicted with amplitude g at their own
peak tick (no free amplitude), which tests the candidate's *relative*
plane amplitudes as well as its shapes.

Writes OUTDIR/shape-TAG.csv (per shot, candidate, plane), shape-TAG.pdf and
shape-TAG.tex (medians over shots as macros).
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
from real_pershot import ADC_PER_UNIT, PLANES, real_index, resample, fshift, best_lag  # noqa: E402

LETTERS = {"G-nom": "Gnom", "G-bad": "Gbad", "G-bad-T": "GbadT", "P0": "Pzero",
           "Pfloat": "Pfloat", "Pbfloat": "Pbfloat"}


def lag_scan(d, m, lag, up=10):
    """Per-row best shift within +-lag (ticks, 1/up resolution)."""
    n = d.shape[1]
    L = 1 << int(np.ceil(np.log2(2 * n)))
    c = np.fft.irfft(np.conj(np.fft.rfft(m, L, axis=1)) * np.fft.rfft(d, L, axis=1),
                     L * up, axis=1) * up
    lags = np.arange(-int(lag * up), int(lag * up) + 1)
    v = c[:, lags % (L * up)]
    return lags[np.argmax(v, axis=1)] / up


def running_median(x, y, half):
    o = np.argsort(x)
    xs, ys = x[o], y[o]
    return lambda t: np.array([np.median(ys[(xs >= u - half) & (xs <= u + half)])
                               if np.any((xs >= u - half) & (xs <= u + half)) else np.nan
                               for u in np.atleast_1d(t)])


def collection_plane(name, anode):
    """V collects on the bad APA (anode 0); W elsewhere."""
    return "V" if anode == 0 else "W"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("rundir")
    ap.add_argument("triggers")
    ap.add_argument("outdir")
    ap.add_argument("sims", nargs="+")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--real-tick", type=float, default=0.512)
    ap.add_argument("--wide", type=int, default=800)
    ap.add_argument("--lag", type=float, default=15.0)
    ap.add_argument("--jitter", type=float, default=3.0)
    ap.add_argument("--frac", type=float, default=0.2)
    ap.add_argument("--win", type=int, default=40)
    ap.add_argument("--gwin", type=float, default=15.0, help="ticks, profile smoothing half-width")
    a = ap.parse_args()
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    trigs = [int(x) for x in open(a.triggers).read().split()]
    ridx = real_index(a.rundir)
    cache = {}

    def real(trig, anode):
        p = ridx[trig]
        if p not in cache:
            cache.clear()
            cache[p] = np.load(p)
        f = cache[p]
        raw = f[f"frame_a{anode}_{trig}"].astype(float)
        d = raw - np.median(raw, axis=1, keepdims=True)
        sig = np.maximum(1.4826 * np.median(np.abs(d), axis=1), 0.5)
        return d, sig, int(f["ticks"][0])

    rows, example = [], {}
    for spec in a.sims:
        name, path = spec.split("=", 1)
        anode = 0
        if "@" in path:
            path, an = path.rsplit("@", 1)
            anode = int(an)
        label = name if anode == 0 else f"{name}@a{anode}"
        sf = dict(np.load(path))
        coll = collection_plane(name, anode)

        def sim(i):
            ch = sf[f"channels_orig{anode}_{100 + i}"]
            return sf[f"frame_orig{anode}_{100 + i}"][np.argsort(ch)].astype(float) * ADC_PER_UNIT

        d0, _, k0 = real(trigs[0], anode)
        s0, _ = best_lag(d0, resample(sim(0), d0.shape[1], a.real_tick, k0, 0.0), a.wide, up=1)
        Tnom = -s0 * a.real_tick
        for i, trig in enumerate(trigs):
            d, sig, k0 = real(trig, anode)
            m = resample(sim(i), d.shape[1], a.real_tick, k0, Tnom)
            s, _ = best_lag(d, m, int(a.lag), up=1)
            m = fshift(m, s)
            fits = {}
            for P, (lo, hi) in PLANES.items():
                mm, dd, sg = m[lo:hi], d[lo:hi], sig[lo:hi]
                pk = np.abs(mm).max(1)
                on = np.flatnonzero(pk > a.frac * max(pk.max(), 1e-30))
                if len(on) < 5:
                    continue
                plag, _ = best_lag(dd[on], mm[on], int(a.lag))
                mp = fshift(mm[on], plag)
                cl = lag_scan(dd[on], mp, a.jitter)
                mc = np.array([fshift(mp[j][None], cl[j])[0] for j in range(len(on))])
                tpk = np.argmax(np.abs(mc), axis=1)
                n = dd.shape[1]
                win = np.zeros_like(mc, bool)
                for j, t in enumerate(tpk):
                    win[j, max(0, t - a.win):min(n, t + a.win + 1)] = True
                dw = dd[on] * win
                mw = mc * win
                amp = (dw * mw).sum(1) / np.maximum((mw * mw).sum(1), 1e-30)
                fits[P] = dict(on=on, mc=mc, win=win, amp=amp, tpk=tpk, plag=plag + s,
                               lag_spread=float(1.4826 * np.median(np.abs(cl - np.median(cl)))),
                               dd=dd[on], sg=sg[on])
            if coll not in fits:
                continue
            fc = fits[coll]
            g = running_median(fc["tpk"].astype(float), fc["amp"], a.gwin)
            for P, f in fits.items():
                den = ((f["dd"] * f["win"]) ** 2).sum()
                res_free = ((f["win"] * (f["dd"] - f["amp"][:, None] * f["mc"])) ** 2).sum() / den
                floor = (f["win"].sum(1) * f["sg"] ** 2).sum() / den
                gp = g(f["tpk"].astype(float))
                ok = np.isfinite(gp)
                if ok.sum() >= 5:
                    r = f["win"][ok] * (f["dd"][ok] - gp[ok, None] * f["mc"][ok])
                    res_prof = (r ** 2).sum() / ((f["dd"][ok] * f["win"][ok]) ** 2).sum()
                    ampr = float(np.median(f["amp"][ok] / gp[ok]))
                else:
                    res_prof, ampr = np.nan, np.nan
                rows.append(dict(fr=label, trigger=trig, plane=P, nch=len(f["on"]),
                                 lag=f["plag"], lag_spread=f["lag_spread"],
                                 res_free=res_free, res_prof=res_prof, floor=floor, ampr=ampr,
                                 amp_spread=float(np.std(f["amp"]) / max(abs(np.mean(f["amp"])), 1e-30))))
            if i == 0:
                example[label] = fits

    with open(out / f"shape-{a.tag}.csv", "w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    labels = list(dict.fromkeys(r["fr"] for r in rows))
    med = {}
    print(f"{'candidate':14s} plane  lag(ticks)  lag-V   ch-lag-spread  free-amp res  floor   profile res  amp/profile")
    for L in labels:
        lagV = np.median([r["lag"] for r in rows if r["fr"] == L and r["plane"] == "V"])
        for P in PLANES:
            sel = [r for r in rows if r["fr"] == L and r["plane"] == P]
            if not sel:
                continue
            q = {k: float(np.nanmedian([r[k] for r in sel])) for k in
                 ("lag", "lag_spread", "res_free", "floor", "res_prof", "ampr")}
            q["lagV"] = q["lag"] - lagV
            med[(L, P)] = q
            print(f"{L:14s} {P:5s} {q['lag']:+9.2f} {q['lagV']:+7.2f} {q['lag_spread']:10.2f}"
                  f" {100*q['res_free']:12.1f}% {100*q['floor']:6.1f}% {100*q['res_prof']:11.1f}%"
                  f" {q['ampr']:10.2f}")

    fig, ax = plt.subplots(2, 3, figsize=(16, 9))
    for j, P in enumerate(PLANES):
        for L in labels:
            v = [100 * r["res_free"] for r in rows if r["fr"] == L and r["plane"] == P]
            if v:
                ax[0, j].hist(np.clip(v, 0, 200), bins=np.linspace(0, 200, 41), histtype="step", label=L)
        fl = [100 * r["floor"] for r in rows if r["plane"] == P]
        if fl:
            ax[0, j].axvline(np.median(fl), color="k", ls=":", lw=1, label="noise floor")
        ax[0, j].set(title=f"{P}: shape residual (free amplitude per channel)", xlabel="residual %",
                     ylabel="shots")
    ax[0, 0].legend(fontsize=7, frameon=False)
    # example waveforms: one W channel per candidate, first shot
    for j, L in enumerate(labels[:3]):
        f = example.get(L, {}).get("W")
        if not f:
            continue
        k = int(np.argmax(np.abs(f["dd"]).max(1)))
        t = np.flatnonzero(f["win"][k])
        ax[1, j].plot(t, f["dd"][k, t], "k", lw=1, label="data")
        for L2 in labels:
            f2 = example.get(L2, {}).get("W")
            if f2 is None or ("@" in L2) != ("@" in L):    # same anode only
                continue
            ch = f["on"][k]
            jj = np.flatnonzero(f2["on"] == ch)
            if len(jj):
                ax[1, j].plot(t, f2["amp"][jj[0]] * f2["mc"][jj[0], t], lw=1, label=L2)
        ax[1, j].set(title=f"W channel, first shot (as selected by {L})", xlabel="tick")
        ax[1, j].legend(fontsize=6, frameon=False)
    fig.tight_layout()
    fig.savefig(out / f"shape-{a.tag}.pdf")

    lines = [f"% generated by {Path(__file__).name}; do not edit"]
    for (L, P), q in med.items():
        key = LETTERS.get(L.split("@")[0], "X") + ("Ctrl" if "@" in L else "")
        for k, nm in (("res_free", "Res"), ("floor", "Floor"), ("res_prof", "Prof"),
                      ("lagV", "LagV"), ("ampr", "Ampr")):
            v = q[k]
            txt = f"{100*v:.0f}" if k in ("res_free", "floor", "res_prof") else f"{v:+.1f}" if k == "lagV" else f"{v:.2f}"
            lines.append(f"\\newcommand{{\\{a.tag}{key}{P}{nm}}}{{{txt}}}")
    (out / f"shape-{a.tag}.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
