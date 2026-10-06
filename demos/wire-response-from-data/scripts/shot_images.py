#!/usr/bin/env python3
"""Full-resolution channel-vs-tick images of real laser shots beside their simulation.

    shot_images.py RUNDIR OUTDIR --anode 0 --sim NAME=SIM.npz:TRIGGERS.txt [...]
                   --shot TRIG[:LABEL] [...] [--margin 60] [--px 2] [--py 1]

For each shot: a column of U, V, W panels (ticks across, channels up) for
the real frame and for each simulation that contains the shot (SIM.npz frame
events 100, 101, ... are the shots of TRIGGERS.txt, in order).  The real
frame is baseline-subtracted and resampled from 512 ns to 500 ns (LMN, as
in production) so that both are on the same grid; the simulation is
converted to ADC, aligned to the shot (rawdata.Aligner) and scaled by one
amplitude fitted over the anode (the laser's intensity is unknown).

Each data pixel is drawn as exactly PX x PY screen pixels (no resampling of
the image, so no aliasing artefacts); the tick range is the simulated
signal's +-MARGIN ticks, all channels of each plane are shown.  Data and
simulation of a plane share a symmetric colour scale: the 99.9th percentile
of the data's |ADC| in the window.

Writes OUTDIR/shot-TRIG-aANODE.png.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))
from rawdata import PLANES, RealFrames, Aligner, sim_frame  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("rundir")
    ap.add_argument("outdir")
    ap.add_argument("--anode", type=int, default=0)
    ap.add_argument("--sim", action="append", required=True, help="NAME=SIM.npz:TRIGGERS.txt")
    ap.add_argument("--shot", action="append", required=True, help="TRIG[:LABEL]")
    ap.add_argument("--margin", type=int, default=60)
    ap.add_argument("--px", type=int, default=2)
    ap.add_argument("--py", type=int, default=1)
    ap.add_argument("--cmap", default="RdBu_r")
    a = ap.parse_args()
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    frames = RealFrames(a.rundir)
    sims = []
    for spec in a.sim:
        name, rest = spec.split("=", 1)
        path, trigf = rest.rsplit(":", 1)
        order = [int(x) for x in open(trigf).read().split()]
        sims.append((name, np.load(path), {t: i for i, t in enumerate(order)}))

    for shot in a.shot:
        trig, _, label = shot.partition(":")
        trig = int(trig)
        d, sig, t0 = frames.frame(trig, a.anode)
        cols = [("data", d)]
        for name, sf, pos in sims:
            if trig not in pos:
                continue
            x, _ = sim_frame(sf, a.anode, 100 + pos[trig])
            m, _ = Aligner(wide=800, local=30).align(x, d, t0)
            amp = (d * m).sum() / max((m * m).sum(), 1e-30)
            cols.append((f"{name} x {amp:.2g}", amp * m))
        ref = cols[1][1] if len(cols) > 1 else d
        on = np.flatnonzero(np.abs(ref).max(0) > 0.02 * np.abs(ref).max())
        if len(on) == 0:
            on = np.array([0, d.shape[1] - 1])
        t_lo = max(0, on[0] - a.margin)
        t_hi = min(d.shape[1], on[-1] + a.margin + 1)
        nt = t_hi - t_lo

        # exact pixel geometry (dpi 100): panel = nt*px wide, nch*py high
        L, R, T, B, GX, GY, CB = 80, 30, 50, 50, 90, 45, 70
        heights = [(hi - lo) * a.py for lo, hi in PLANES.values()]
        W = L + len(cols) * nt * a.px + (len(cols) - 1) * GX + CB + R
        H = T + sum(heights) + (len(heights) - 1) * GY + B
        fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
        y = H - T
        for (P, (lo, hi)), h in zip(PLANES.items(), heights):
            y -= h
            win = d[lo:hi, t_lo:t_hi]
            vmax = max(np.percentile(np.abs(win), 99.9), 1.0)
            for j, (title, img) in enumerate(cols):
                x0 = L + j * (nt * a.px + GX)
                ax = fig.add_axes([x0 / W, y / H, nt * a.px / W, h / H])
                im = ax.imshow(img[lo:hi, t_lo:t_hi], origin="lower", aspect="auto",
                               interpolation="none", cmap=a.cmap, vmin=-vmax, vmax=vmax,
                               extent=[t_lo - 0.5, t_hi - 0.5, lo - 0.5, hi - 0.5])
                ax.set_title(f"{P}: {title}", fontsize=9, loc="left")
                ax.tick_params(labelsize=8)
                if j == 0:
                    ax.set_ylabel("channel (anode order)", fontsize=8)
                if P == "W":
                    ax.set_xlabel("tick (500 ns, LMN-resampled data)", fontsize=8)
            cax = fig.add_axes([(W - R - CB + 15) / W, y / H, 15 / W, h / H])
            fig.colorbar(im, cax=cax).set_label("ADC", fontsize=8)
            y -= GY
        noise = {P: float(np.median(sig[lo:hi])) for P, (lo, hi) in PLANES.items()}
        fig.text(L / W, 1 - 18 / H,
                 f"trigger {trig}, anode {a.anode}{'  -  ' + label if label else ''};  noise (median robust "
                 "sigma, ADC): " + ", ".join(f"{P} {v:.1f}" for P, v in noise.items()), fontsize=10)
        p = out / f"shot-{trig}-a{a.anode}.png"
        fig.savefig(p, dpi=100)
        plt.close(fig)
        print(f"{p}: {W}x{H} px, ticks {t_lo}-{t_hi}, {len(cols) - 1} simulation(s)")


if __name__ == "__main__":
    main()
