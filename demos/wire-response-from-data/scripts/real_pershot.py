#!/usr/bin/env python3
"""Shot-by-shot comparison of real laser data with WCT simulations.

    real_pershot.py RUNDIR TRIGGERS.txt OUTDIR --tag TAG NAME=SIM.npz [...]
                    [--anode 0] [--real-tick 0.512] [--nsig 8] [--lag 80]

RUNDIR holds ``daq_inspect.py extract`` files; TRIGGERS.txt lists the shots
(e.g. the good shots of the saturation veto).  Each SIM.npz is an analog WCT
simulation (sim-laser.jsonnet, digitize=false) of exactly those shots' beams,
in the same order (frame events 100, 101, ...), with one candidate FR.

Per shot and candidate:

- the real frame is baseline-subtracted (per-channel median) and each
  channel's noise sigma estimated robustly (1.4826 MAD over the window);
- the simulation is converted to ADC (2^14 / 1.4 V), resampled onto the real
  512 ns grid at a nominal time offset (found once, on the first shot, by
  signed channel-by-channel correlation over +-WIDE ticks, so cosmic rays
  elsewhere cannot capture it), then the shot's own time shift is
  found within +-LAG ticks at 0.1-tick resolution by FFT cross-correlation,
  with one amplitude common to the three planes profiled analytically (the
  shot's ionization and the electronics gain);
- the shot's time shift is the robust median, over the strong V (collection)
  channels of the simulated footprint, of (data peak tick - simulated peak
  tick), the data peak searched within +-LOCAL ticks of the simulation; the
  shot's *geometry agreement* is the fraction of those channels within +-TOL
  ticks of the median (a beam direction that differs from the laser CSV, or
  a cosmic ray in the corridor, lowers it); the shift is then refined within
  +-TOL ticks by cross-correlation;
- inside a *corridor* around the aligned simulated track (samples where the
  model exceeds 1% of the plane's peak, dilated by +-CT ticks and +-CC
  channels; cosmic rays elsewhere are ignored), per plane: residual fraction (sum (d - a m)^2 / sum d^2), the
  noise floor (the residual fraction a perfect model would leave,
  sum sigma^2 / sum d^2), and the plane's own best amplitude relative to
  the common one.

Writes OUTDIR/pershot-TAG.csv, pershot-TAG.pdf (distributions over shots per
candidate, and one shot's waveforms) and pershot-TAG.tex (medians as macros).
"""
import argparse
import csv
import glob
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ADC_PER_UNIT = 2 ** 14 / 1.4e-6
PLANES = {"U": (0, 800), "V": (800, 1600), "W": (1600, 2560)}
SIM_TICK = 0.5


def real_index(rundir):
    idx = {}
    for p in sorted(glob.glob(f"{rundir}/np04hd_raw_*.npz")):
        for t in np.load(p)["triggers"]:
            idx[int(t)] = p
    return idx


def resample(sim, n, real_tick, k0, T):
    """sim (ch x ticks at SIM_TICK) at times T + (k0 + j) real_tick, j < n."""
    pos = (T + (k0 + np.arange(n)) * real_tick) / SIM_TICK
    i0 = np.floor(pos).astype(int)
    w = pos - i0
    ok = (i0 >= 0) & (i0 + 1 < sim.shape[1])
    i0c = np.clip(i0, 0, sim.shape[1] - 2)
    out = sim[:, i0c] * (1 - w) + sim[:, i0c + 1] * w
    out[:, ~ok] = 0.0
    return out


def fshift(x, s):
    n = x.shape[-1]
    k = np.fft.rfftfreq(n)
    return np.fft.irfft(np.fft.rfft(x, axis=-1) * np.exp(-2j * np.pi * k * s), n, axis=-1)


def best_lag(d, m, lag, up=10):
    """Shift s (ticks) maximising sum_t d(t) m(t - s), |s| <= lag."""
    n = d.shape[1]
    L = 1 << int(np.ceil(np.log2(2 * n)))
    c = np.fft.irfft(np.conj(np.fft.rfft(m, L, axis=1)) * np.fft.rfft(d, L, axis=1),
                     L * up, axis=1).sum(0) * up
    lags = np.arange(-lag * up, lag * up + 1)
    vals = c[lags % (L * up)]
    j = int(np.argmax(vals))
    return lags[j] / up, vals[j]


def channel_lags(d, m, lag, up=10):
    """Per-channel shift (ticks) maximising sum_t d m(t - s), and the peak value."""
    n = d.shape[1]
    L = 1 << int(np.ceil(np.log2(2 * n)))
    c = np.fft.irfft(np.conj(np.fft.rfft(m, L, axis=1)) * np.fft.rfft(d, L, axis=1),
                     L * up, axis=1) * up
    lags = np.arange(-lag * up, lag * up + 1)
    v = c[:, lags % (L * up)]
    j = np.argmax(v, axis=1)
    return lags[j] / up, v[np.arange(len(j)), j]


def rowshift(x, s):
    """Move each row of x later by s[row] ticks (FFT, fractional)."""
    n = x.shape[-1]
    k = np.fft.rfftfreq(n)
    return np.fft.irfft(np.fft.rfft(x, axis=-1) * np.exp(-2j * np.pi * np.outer(s, k)), n, axis=-1)


def time_correction(d, ms, local):
    """Robust quadratic lag(t) from U and V channels; returns per-channel lags."""
    tpk = np.argmax(np.abs(ms), axis=1).astype(float)
    strong = np.abs(ms).max(1)
    use = np.zeros(ms.shape[0], bool)
    for lo, hi in (PLANES["U"], PLANES["V"]):
        sel = np.arange(lo, hi)
        use[sel] = strong[sel] > 0.05 * strong[sel].max()
    idx = np.flatnonzero(use)
    if len(idx) < 10:
        return np.zeros(ms.shape[0]), np.zeros(3)
    lag, val = channel_lags(d[idx], ms[idx], local)
    t, y, w = tpk[idx], lag, np.clip(val, 0, None)
    keep = w > 0
    coef = np.zeros(3)
    for _ in range(4):
        if keep.sum() < 10:
            break
        coef = np.polyfit(t[keep], y[keep], 2, w=np.sqrt(w[keep]))
        r = y - np.polyval(coef, t)
        mad = 1.4826 * np.median(np.abs(r[keep])) + 0.1
        keep = keep & (np.abs(r) < 3 * mad)
    lags = np.polyval(coef, tpk)
    lags[strong <= 0] = 0.0
    return np.clip(lags, -local, local), coef


def peak_shift(d, m, local, tol):
    """Robust shot shift and geometry agreement from U and V peak ticks."""
    deltas = []
    for P in ("V",):               # the collecting plane: unipolar, unambiguous peaks
        lo, hi = PLANES[P]
        mm = np.abs(m[lo:hi])
        if mm.max() <= 0:
            continue
        on = np.flatnonzero(mm.max(1) > 0.05 * mm.max())
        tm = np.argmax(mm[on], axis=1)
        for c, t in zip(on, tm):
            a, b = max(0, t - local), min(d.shape[1], t + local + 1)
            deltas.append(a + int(np.argmax(np.abs(d[lo + c, a:b]))) - t)
    if not deltas:
        return 0.0, 0.0
    deltas = np.array(deltas, float)
    med = float(np.median(deltas))
    return med, float(np.mean(np.abs(deltas - med) <= tol))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("rundir")
    ap.add_argument("triggers")
    ap.add_argument("outdir")
    ap.add_argument("sims", nargs="+")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--anode", type=int, default=0)
    ap.add_argument("--real-tick", type=float, default=0.512)
    ap.add_argument("--nsig", type=float, default=8.0)
    ap.add_argument("--lag", type=int, default=80)
    ap.add_argument("--wide", type=int, default=800, help="ticks, nominal-offset search")
    ap.add_argument("--ct", type=int, default=30, help="corridor half-width, ticks")
    ap.add_argument("--local", type=int, default=120, help="ticks, per-channel peak search")
    ap.add_argument("--tol", type=float, default=5.0, help="ticks, geometry agreement")
    ap.add_argument("--min-agree", type=float, default=0.8,
                    help="shots below this geometry agreement are left out of the summary")
    ap.add_argument("--cc", type=int, default=2, help="corridor half-width, channels")
    a = ap.parse_args()
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    trigs = [int(x) for x in open(a.triggers).read().split()]
    ridx = real_index(a.rundir)
    cache = {}

    def real(trig):
        p = ridx[trig]
        if p not in cache:
            cache.clear()
            cache[p] = np.load(p)
        f = cache[p]
        raw = f[f"frame_a{a.anode}_{trig}"].astype(float)
        d = raw - np.median(raw, axis=1, keepdims=True)
        sig = 1.4826 * np.median(np.abs(d), axis=1)
        return d, np.maximum(sig, 0.5), int(f["ticks"][0])

    rows, examples = [], {}
    for spec in a.sims:
        name, path = spec.split("=", 1)
        sf = np.load(path)

        def sim(i):
            key = f"frame_orig{a.anode}_{100 + i}"
            ch = sf[f"channels_orig{a.anode}_{100 + i}"]
            return sf[key][np.argsort(ch)].astype(float) * ADC_PER_UNIT

        # nominal offset from the first shot: signed channel-wise correlation
        d0, _, k0 = real(trigs[0])
        m0 = resample(sim(0), d0.shape[1], a.real_tick, k0, 0.0)
        s0, _ = best_lag(d0, m0, a.wide, up=1)
        Tnom = -s0 * a.real_tick

        for i, trig in enumerate(trigs):
            d, sig, k0 = real(trig)
            m = resample(sim(i), d.shape[1], a.real_tick, k0, Tnom)
            s0, agree = peak_shift(d, m, a.local, a.tol)
            ms = fshift(m, s0)
            ds, _ = best_lag(d, ms, int(np.ceil(a.tol)))
            s = s0 + ds
            ms = fshift(ms, ds)
            amp = (d * ms).sum() / max((ms * ms).sum(), 1e-30)
            row = dict(fr=name, trigger=trig, shift=s, amp=amp, agree=agree)
            for P, (lo, hi) in PLANES.items():
                dd, mm, sg = d[lo:hi], amp * ms[lo:hi], sig[lo:hi]
                core = np.abs(mm) > 0.01 * max(np.abs(mm).max(), 1e-30)
                w = core.copy()
                for k in range(1, a.ct + 1):
                    w[:, k:] |= core[:, :-k]
                    w[:, :-k] |= core[:, k:]
                c2 = w.copy()
                for k in range(1, a.cc + 1):
                    w[k:] |= c2[:-k]
                    w[:-k] |= c2[k:]
                sd = (w * dd * dd).sum()
                row[f"rel_{P}"] = (w * (dd - mm) ** 2).sum() / max(sd, 1e-30)
                row[f"floor_{P}"] = (w * sg[:, None] ** 2).sum() / max(sd, 1e-30)
                row[f"ampr_{P}"] = (w * dd * mm).sum() / max((w * mm * mm).sum(), 1e-30)
                row[f"nch_{P}"] = int(w.any(1).sum())
                if i == 0:
                    examples.setdefault(name, {})[P] = w
            rows.append(row)
            if i == 0:
                examples[name]["frame"] = (d, amp * ms, sig, k0)
        sel = [r for r in rows if r["fr"] == name and r["agree"] >= a.min_agree]
        print(f"{name}: nominal offset {Tnom:.1f} us; {len(sel)} of {len(trigs)} shots with geometry "
              f"agreement >= {a.min_agree}; their medians: " + "  ".join(
                  f"{P} rel {100*np.median([r[f'rel_{P}'] for r in sel]):.3g}% "
                  f"(floor {100*np.median([r[f'floor_{P}'] for r in sel]):.2g}%, "
                  f"own/common amp {np.median([r[f'ampr_{P}'] for r in sel]):.2f})"
                  for P in PLANES) if sel else f"{name}: no shot passes the geometry agreement")

    allrows = rows
    with open(out / f"pershot-{a.tag}.csv", "w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(allrows[0]))
        w.writeheader()
        w.writerows(allrows)
    agree = np.array([r["agree"] for r in allrows if r["fr"] == a.sims[0].split("=")[0]])
    print(f"geometry agreement over shots: median {np.median(agree):.2f}; "
          f">= 0.9: {(agree >= 0.9).sum()}, >= 0.8: {(agree >= 0.8).sum()}, "
          f">= 0.5: {(agree >= 0.5).sum()} of {len(agree)}")

    names = [s.split("=", 1)[0] for s in a.sims]
    rows = [r for r in rows if r["agree"] >= a.min_agree]
    fig, ax = plt.subplots(3, 3, figsize=(16, 12))
    for ip, P in enumerate(PLANES):
        data = [[100 * r[f"rel_{P}"] for r in rows if r["fr"] == nm] for nm in names]
        ax[0, ip].boxplot(data, showfliers=False)
        ax[0, ip].set_xticks(range(1, len(names) + 1), names, fontsize=8)
        fl = np.median([100 * r[f"floor_{P}"] for r in rows])
        ax[0, ip].axhline(fl, color="C3", ls=":", lw=1, label=f"noise floor ~{fl:.2g}%")
        ax[0, ip].set(yscale="log", ylabel="residual fraction [%]",
                      title=f"anode {a.anode} {P}: over {len(trigs)} shots")
        ax[0, ip].legend(fontsize=7, frameon=False)
        data = [[r[f"ampr_{P}"] for r in rows if r["fr"] == nm] for nm in names]
        ax[1, ip].boxplot(data, showfliers=False)
        ax[1, ip].axhline(1.0, color="0.5", lw=0.5)
        ax[1, ip].set_xticks(range(1, len(names) + 1), names, fontsize=8)
        ax[1, ip].set(ylabel="plane's own amplitude / common", title=f"{P}: amplitude consistency")
        # one shot, one active channel near the middle of the plane's footprint
        lo, hi = PLANES[P]
        d, mm, sg, k0 = examples[names[0]]["frame"]
        act = np.flatnonzero(examples[names[0]][P].any(1))
        if len(act):
            c = lo + act[len(act) // 2]
            pk = int(np.argmax(np.abs(mm[c])))
            sl = slice(max(0, pk - 40), min(d.shape[1], pk + 80))
            t = k0 + np.arange(d.shape[1])
            ax[2, ip].plot(t[sl], d[c, sl], "k-", lw=2, label=f"data, ch {c}")
            for nm in names:
                ax[2, ip].plot(t[sl], examples[nm]["frame"][1][c, sl], lw=1, label=nm)
            ax[2, ip].set(xlabel="tick (512 ns)", title=f"trigger {trigs[0]}, {P} channel {c}")
            ax[2, ip].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(out / f"pershot-{a.tag}.pdf")

    def pct(x):
        return f"{x:.0f}" if x >= 10 else f"{x:.2g}"
    lines = [f"% generated by {Path(__file__).name}; do not edit",
             f"\\newcommand{{\\{a.tag}Nshots}}{{{len(trigs)}}}"]
    for nm in names:
        tg = "".join(ch for ch in nm if ch.isalpha())
        sel = [r for r in rows if r["fr"] == nm]
        lines.append(f"\\newcommand{{\\{a.tag}{tg}ShiftRms}}{{{np.std([r['shift'] for r in sel]):.1f}}}")
        lines.append(f"\\newcommand{{\\{a.tag}{tg}Ngood}}{{{len(sel)}}}")
        for P in PLANES:
            lines += [f"\\newcommand{{\\{a.tag}{tg}Rel{P}}}{{{pct(100 * np.median([r[f'rel_{P}'] for r in sel]))}}}",
                      f"\\newcommand{{\\{a.tag}{tg}Floor{P}}}{{{pct(100 * np.median([r[f'floor_{P}'] for r in sel]))}}}",
                      f"\\newcommand{{\\{a.tag}{tg}Ampr{P}}}{{{np.median([r[f'ampr_{P}'] for r in sel]):.2f}}}"]
    (out / f"pershot-{a.tag}.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
