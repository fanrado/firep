#!/usr/bin/env python3
"""Compare averaged real laser waveforms with WCT simulations of candidate FRs.

    real_compare.py AVG.npz OUTDIR --tag TAG NAME=SIM.npz [NAME=SIM.npz ...]
                    [--anode 0] [--real-tick 0.512] [--thr 30] [--planes V,W]

AVG.npz is from real_shots.py (baseline-subtracted average over accepted
shots, channels x ticks at --real-tick us, with a saturation-recovery
fraction per sample).  Each SIM.npz is an analog (undigitized) WCT frame of
the same beam with one candidate FR for the anode (sim-laser.jsonnet,
digitize=false), converted to ADC by 2^14 / 1.4 V.

For each candidate: the simulation is interpolated onto the real time grid;
the time offset is found by cross-correlation on W and refined on a 0.05-tick
grid; amplitude scales are fitted by least squares, per plane and one common
to the planes in --planes.  A sample is used if at least --min-valid of the
shots were neither saturated nor recovering there (the average at that sample
is over those shots, intensity-normalised).  Channels used are those where the real average
or the simulation exceeds --thr ADC (after scaling).  Reported: per-plane
residual fraction (residual energy over signal energy, masked), the
per-plane amplitude scales (equal for the right FR, up to the unknown
ionization), the common scale, the offset, and channel occupancy overlap.

Writes OUTDIR/real-TAG.pdf and real-TAG.tex (macros \\TAG<Name><Quantity>,
names stripped of non-letters).
"""
import argparse
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ADC_PER_UNIT = 2 ** 14 / 1.4e-6
PLANES = {"U": (0, 800), "V": (800, 1600), "W": (1600, 2560)}
SIM_TICK = 0.5


def load_sim(path, anode):
    f = np.load(path)
    key = next(k for k in f.files if k.startswith(f"frame_orig{anode}_"))
    ev = key.rsplit("_", 1)[1]
    x = f[key].astype(float) * ADC_PER_UNIT
    ch = f[f"channels_orig{anode}_{ev}"]
    order = np.argsort(ch)
    return x[order]


def resample(sim, n_real, real_tick, t0):
    """sim (ch x ticks at SIM_TICK) at times t0 + j real_tick, j < n_real."""
    ts = np.arange(sim.shape[1]) * SIM_TICK
    tr = t0 + np.arange(n_real) * real_tick
    out = np.empty((sim.shape[0], n_real))
    for i in range(sim.shape[0]):
        out[i] = np.interp(tr, ts, sim[i], left=0.0, right=0.0)
    return out


def fit_scale(d, m, w):
    den = (w * m * m).sum()
    return (w * d * m).sum() / den if den > 0 else 0.0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("avg")
    ap.add_argument("outdir")
    ap.add_argument("sims", nargs="+", help="NAME=sim.npz")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--anode", type=int, default=0)
    ap.add_argument("--real-tick", type=float, default=0.512)
    ap.add_argument("--thr", type=float, default=30.0)
    ap.add_argument("--planes", default="V,W", help="planes sharing the common scale")
    ap.add_argument("--min-valid", type=float, default=0.2,
                    help="use a sample if at least this fraction of shots was unsaturated there")
    a = ap.parse_args()
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)

    f = np.load(a.avg)
    d_all = f[f"avg_a{a.anode}"].astype(float)
    sat = f[f"satfrac_a{a.anode}"]
    tick0 = int(f["ticks"][0])
    n = d_all.shape[1]
    valid = f[f"valid_a{a.anode}"] if f"valid_a{a.anode}" in f.files else 1 - sat
    w_all = (valid >= a.min_valid).astype(float)

    results = {}
    for spec in a.sims:
        name, path = spec.split("=", 1)
        sim = load_sim(path, a.anode)
        # coarse offset: correlate the W-plane summed |signal| profiles in time
        dW = np.abs(d_all[1600:2560]).sum(0)
        fine = np.arange(0, sim.shape[1] * SIM_TICK - n * a.real_tick, a.real_tick)
        best = None
        sW = np.abs(sim[1600:2560]).sum(0)
        ts = np.arange(sim.shape[1]) * SIM_TICK
        for t0 in fine:
            prof = np.interp(t0 + np.arange(n) * a.real_tick, ts, sW)
            c = (prof * dW).sum() / (np.linalg.norm(prof) * np.linalg.norm(dW) + 1e-30)
            if best is None or c > best[0]:
                best = (c, t0)
        t_coarse = best[1]
        # fine offset by masked least squares on all planes with per-plane scales
        def score(t0):
            m = resample(sim, n, a.real_tick, t0)
            tot = 0.0
            for P, (lo, hi) in PLANES.items():
                d, mm, w = d_all[lo:hi], m[lo:hi], w_all[lo:hi]
                s = fit_scale(d, mm, w)
                tot += (w * (d - s * mm) ** 2).sum() / max((w * d * d).sum(), 1e-30)
            return tot, m
        grid = t_coarse + np.arange(-2.0, 2.0001, 0.05) * a.real_tick
        scores = [score(t)[0] for t in grid]
        t0 = grid[int(np.argmin(scores))]
        m_all = score(t0)[1]

        res = dict(t0=t0, offset_ticks=t0 / a.real_tick)
        common = [P for P in a.planes.split(",")]
        num = sum((w_all[PLANES[P][0]:PLANES[P][1]] * d_all[PLANES[P][0]:PLANES[P][1]]
                   * m_all[PLANES[P][0]:PLANES[P][1]]).sum() for P in common)
        den = sum((w_all[PLANES[P][0]:PLANES[P][1]] * m_all[PLANES[P][0]:PLANES[P][1]] ** 2).sum()
                  for P in common)
        res["scale"] = num / den
        for P, (lo, hi) in PLANES.items():
            d, mm, w = d_all[lo:hi], m_all[lo:hi], w_all[lo:hi]
            act = (np.abs(d).max(1) > a.thr) | (np.abs(res["scale"] * mm).max(1) > a.thr)
            d, mm, w = d[act], mm[act], w[act]
            s = fit_scale(d, mm, w)
            res[f"scale_{P}"] = s
            sig = (w * d * d).sum()
            res[f"rel_{P}"] = (w * (d - s * mm) ** 2).sum() / max(sig, 1e-30)
            res[f"relc_{P}"] = (w * (d - res["scale"] * mm) ** 2).sum() / max(sig, 1e-30)
            res[f"masked_{P}"] = 1.0 - w.mean() if w.size else 0.0
            ra = np.abs(d_all[lo:hi]).max(1) > a.thr
            sa = np.abs(res["scale"] * m_all[lo:hi]).max(1) > a.thr
            res[f"overlap_{P}"] = (ra & sa).sum() / max((ra | sa).sum(), 1)
        res["m"] = m_all
        results[name] = res
        print(f"{name:8s} offset {res['offset_ticks']:8.2f} ticks  common scale {res['scale']:.3g}  "
              + "  ".join(f"{P}: rel {100*res[f'rel_{P}']:.2g}% (common {100*res[f'relc_{P}']:.2g}%) "
                          f"scale {res[f'scale_{P}']:.3g} masked {100*res[f'masked_{P}']:.0f}% "
                          f"overlap {res[f'overlap_{P}']:.2f}" for P in PLANES))

    # figure: per plane, mean over channels with real signal, masked samples dropped
    fig, ax = plt.subplots(2, 3, figsize=(15, 8))
    t = (tick0 + np.arange(n))
    for ip, (P, (lo, hi)) in enumerate(PLANES.items()):
        d, w = d_all[lo:hi], w_all[lo:hi]
        act = np.abs(d).max(1) > a.thr
        num = (w[act] * d[act]).sum(0)
        cnt = np.maximum(w[act].sum(0), 1)
        dm = num / cnt
        pk = int(np.argmax(np.abs(dm)))
        sl = slice(max(0, pk - 60), min(n, pk + 140))
        ax[0, ip].plot(t[sl], dm[sl], "k-", lw=2, label="data (avg)")
        for name, res in results.items():
            mm = res["m"][lo:hi][act] * res[f"scale_{P}"]
            ax[0, ip].plot(t[sl], ((w[act] * mm).sum(0) / cnt)[sl], lw=1,
                           label=f"{name} ({100 * res[f'rel_{P}']:.2g}%)")
        ax[0, ip].set_title(f"anode {a.anode} {P}: channel-averaged, own scale", fontsize=9)
        ax[0, ip].legend(fontsize=7, frameon=False)
        # one channel near the middle of the active ones
        idx = np.flatnonzero(act)
        if len(idx):
            c = idx[len(idx) // 2]
            ax[1, ip].plot(t[sl], np.where(w[c] > 0, d[c], np.nan)[sl], "k-", lw=2,
                           label=f"data ch {lo + c}")
            for name, res in results.items():
                ax[1, ip].plot(t[sl], (res["m"][lo + c] * res[f"scale_{P}"])[sl], lw=1, label=name)
            ax[1, ip].set_title(f"one channel ({lo + c}); masked samples omitted", fontsize=9)
            ax[1, ip].set_xlabel("real tick (512 ns)")
    fig.tight_layout()
    fig.savefig(out / f"real-{a.tag}.pdf")

    def pct(x):
        return f"{x:.0f}" if x >= 10 else f"{x:.2g}"
    lines = [f"% generated by {Path(__file__).name}; do not edit"]
    for name, res in results.items():
        nm = "".join(ch for ch in name if ch.isalpha())
        lines.append(f"\\newcommand{{\\{a.tag}{nm}Scale}}{{{res['scale']:.3g}}}")
        for P in PLANES:
            lines.append(f"\\newcommand{{\\{a.tag}{nm}Rel{P}}}{{{pct(100 * res[f'rel_{P}'])}}}")
            lines.append(f"\\newcommand{{\\{a.tag}{nm}Relc{P}}}{{{pct(100 * res[f'relc_{P}'])}}}")
            lines.append(f"\\newcommand{{\\{a.tag}{nm}Scale{P}}}{{{res[f'scale_{P}']:.3g}}}")
            lines.append(f"\\newcommand{{\\{a.tag}{nm}Masked{P}}}{{{100 * res[f'masked_{P}']:.0f}}}")
    (out / f"real-{a.tag}.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
