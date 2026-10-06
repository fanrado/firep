#!/usr/bin/env python3
"""Channel-vs-tick images of one real laser shot, with the simulated footprint.

    shot_view.py RUNDIR TRIGGER OUT.png [--sim SIM.npz] [--anodes 0,2]
                 [--ticks 1850,2250] [--clip 300]

RUNDIR holds ``daq_inspect.py extract`` files; the one containing TRIGGER is
used.  For each anode and plane: baseline-subtracted ADC (per-channel median)
on a full symmetric colour scale (top row) and clipped at +-CLIP ADC (bottom
row, to show small signals).  Samples at an ADC rail are drawn black.  With
--sim, the channels the simulated beam reaches (|signal| above 1% of its
peak) are marked by a bar along the top of each panel.
"""
import argparse
import glob
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

PLANES = [("U", 0, 800), ("V", 800, 1600), ("W", 1600, 2560)]
ADC_MAX = 16383


def find(rundir, trig):
    for p in sorted(glob.glob(f"{rundir}/np04hd_raw_*.npz")):
        f = np.load(p)
        if trig in f["triggers"]:
            return f
    raise SystemExit(f"trigger {trig} not found in {rundir}")


def footprint(sim, anode):
    s = np.load(sim)
    key = next(k for k in s.files if k.startswith(f"frame_orig{anode}_"))
    ch = s[f"channels_orig{anode}_{key.rsplit('_', 1)[1]}"]
    m = np.abs(s[key][np.argsort(ch)]).max(1)
    return m > 0.01 * m.max()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("rundir")
    ap.add_argument("trigger", type=int)
    ap.add_argument("output")
    ap.add_argument("--sim")
    ap.add_argument("--anodes", default="0,2")
    ap.add_argument("--ticks", default="1850,2250")
    ap.add_argument("--clip", type=float, default=300.0)
    a = ap.parse_args()
    f = find(a.rundir, a.trigger)
    t0 = int(f["ticks"][0])
    lo_t, hi_t = (int(x) for x in a.ticks.split(","))
    anodes = [int(x) for x in a.anodes.split(",")]
    cmap = plt.get_cmap("RdBu_r").copy()
    fig, ax = plt.subplots(2 * len(anodes), 3, figsize=(16, 5.2 * len(anodes)))
    for ia, an in enumerate(anodes):
        raw = f[f"frame_a{an}_{a.trigger}"]
        x = raw.astype(float) - np.median(raw, axis=1, keepdims=True)
        rail = (raw <= 0) | (raw >= ADC_MAX)
        sl = slice(lo_t - t0, hi_t - t0)
        fp = footprint(a.sim, an) if a.sim else None
        for ip, (P, lo, hi) in enumerate(PLANES):
            img = x[lo:hi, sl].T
            r = rail[lo:hi, sl].T
            vmax = max(np.percentile(np.abs(img), 99.9), 1.0)
            for row, v in ((0, vmax), (1, a.clip)):
                axx = ax[2 * ia + row, ip]
                axx.imshow(img, aspect="auto", origin="lower", cmap=cmap, vmin=-v, vmax=v,
                           extent=[lo, hi, lo_t, hi_t], interpolation="nearest")
                if r.any():
                    axx.imshow(np.ma.masked_where(~r, np.ones_like(img)), aspect="auto",
                               origin="lower", cmap=ListedColormap(["black"]),
                               extent=[lo, hi, lo_t, hi_t], interpolation="nearest")
                if fp is not None:
                    on = np.flatnonzero(fp[lo:hi]) + lo
                    axx.plot(on, np.full(len(on), hi_t - 4), "|", color="C2", ms=6)
                scale = "full" if row == 0 else f"clipped +-{a.clip:g}"
                axx.set_title(f"anode {an} {P}  ({scale}; range {img.min():.0f} to "
                              f"{img.max():.0f} ADC; {int(r.any(0).sum()) if False else int(r.any(axis=0).sum())} "
                              f"railed ch)", fontsize=8)
                if ip == 0:
                    axx.set_ylabel("tick (512 ns)")
                if 2 * ia + row == 2 * len(anodes) - 1:
                    axx.set_xlabel("channel")
    fig.suptitle(f"{Path(a.rundir).name} trigger {a.trigger}: baseline-subtracted ADC "
                 f"(black: at an ADC rail; green bar: simulated beam footprint)", fontsize=10)
    fig.tight_layout()
    fig.savefig(a.output, dpi=70)


if __name__ == "__main__":
    main()
