#!/usr/bin/env python3
"""Full-resolution channel-vs-tick images of real laser shots beside their simulation.

    shot_images.py RUNDIR OUTDIR --anode 0 [--sim NAME=SIM.npz:TRIGGERS.txt ...]
                   --shot TRIG[:LABEL] [...] [--mask MASK.npz] [--margin 60] [--px 2] [--py 1]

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

With --mask (track_mask.py), the expected track is marked: green bars
outside the axes span its channels and ticks, dashed lines bound the
corridor searched around it, and on the data the masked stretches are
shaded by cause (grey: track end; magenta: overlap, e.g. a cosmic ray;
green: bend).  Below the images, the profiles along the beam - transverse
RMS, centroid offset and amplitude per channel against the distance s down
the beam - with flagged channels circled and masked intervals shaded.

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
from track_mask import WIN  # noqa: E402


CAUSE = [(1, "overlap", (0.85, 0.0, 0.85)), (2, "bend", (0.0, 0.65, 0.0)),
         (4, "end", (0.45, 0.45, 0.45))]          # display priority


def runs_of(rows):
    """Contiguous runs of sorted integers, as (first, last)."""
    rows = np.unique(rows)
    cut = np.flatnonzero(np.diff(rows) > 1)
    starts = np.r_[rows[0], rows[cut + 1]]
    ends = np.r_[rows[cut], rows[-1]]
    return list(zip(starts, ends))


def merge_spans(sp):
    out = []
    for a, b in sorted(sp):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def cause_bits(s, iv):
    bits = np.zeros(len(s), int)
    for s0, s1, c in iv:
        bits[(s >= s0) & (s <= s1)] |= int(c)
    return bits


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("rundir")
    ap.add_argument("outdir")
    ap.add_argument("--anode", type=int, default=0)
    ap.add_argument("--sim", action="append", default=[], help="NAME=SIM.npz:TRIGGERS.txt")
    ap.add_argument("--shot", action="append", required=True, help="TRIG[:LABEL]")
    ap.add_argument("--mask", help="track_mask.py output: mark the expected track and the masks")
    ap.add_argument("--margin", type=int, default=60)
    ap.add_argument("--px", type=int, default=2)
    ap.add_argument("--py", type=int, default=1)
    ap.add_argument("--cmap", default="RdBu_r")
    a = ap.parse_args()
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    frames = RealFrames(a.rundir)
    mk = np.load(a.mask) if a.mask else None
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
        # the expected track (from the beam fit, via track_mask.py), per plane
        exp = {}
        iv = []
        if mk is not None and f"intervals_{trig}_{a.anode}" in mk:
            iv = mk[f"causes_{trig}_{a.anode}"] if f"causes_{trig}_{a.anode}" in mk \
                else mk[f"intervals_{trig}_{a.anode}"]
            for P in PLANES:
                k = f"_{trig}_{a.anode}_{P}"
                if f"tick{k}" in mk:
                    exp[P] = {n: mk[n + k] for n in ("row", "tick", "s", "amp", "cen", "rms", "flag", "mask")}
        if exp:
            tt = np.concatenate([e["tick"] for e in exp.values()])
            on = np.array([tt.min() - WIN["W"], tt.max() + WIN["W"]]).astype(int)
        else:
            ref = cols[1][1] if len(cols) > 1 else d
            on = np.flatnonzero(np.abs(ref).max(0) > 0.02 * np.abs(ref).max())
            if len(on) == 0:
                on = np.array([0, d.shape[1] - 1])
        t_lo = int(max(0, on[0] - a.margin))
        t_hi = int(min(d.shape[1], on[-1] + a.margin + 1))
        nt = t_hi - t_lo

        # exact pixel geometry (dpi 100): panel = nt*px wide, nch*py high
        L, R, T, B, GX, GY, CB = 90, 30, 50, 60, 90, 50, 70
        PH, PG = 190, 45                      # profile panels: height, gap
        heights = [(hi - lo) * a.py for lo, hi in PLANES.values()]
        W = L + len(cols) * nt * a.px + (len(cols) - 1) * GX + CB + R
        nprof = 3 if exp else 0
        H = T + sum(heights) + (len(heights) - 1) * GY + B + nprof * (PH + PG)
        fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
        y = H - T
        for (P, (lo, hi)), h in zip(PLANES.items(), heights):
            y -= h
            win = d[lo:hi, t_lo:t_hi]
            vmax = max(np.percentile(np.abs(win), 99.9), 1.0)
            e = exp.get(P)
            for j, (title, img) in enumerate(cols):
                x0 = L + j * (nt * a.px + GX)
                ax = fig.add_axes([x0 / W, y / H, nt * a.px / W, h / H])
                im = ax.imshow(img[lo:hi, t_lo:t_hi], origin="lower", aspect="auto",
                               interpolation="none", cmap=a.cmap, vmin=-vmax, vmax=vmax,
                               extent=[t_lo - 0.5, t_hi - 0.5, lo - 0.5, hi - 0.5])
                if e is not None:
                    r = e["row"]
                    o = np.argsort(r)
                    w = WIN[P]
                    for r0, r1 in runs_of(r):     # the corridor searched around the expected track
                        q = o[(r[o] >= r0) & (r[o] <= r1)]
                        for sgn in (-1, 1):
                            ax.plot(e["tick"][q] + sgn * w, r[q], ls=(0, (2, 3)), lw=0.6,
                                    color="k", alpha=0.7)
                    # expected channel and tick ranges, marked outside the axes
                    for r0, r1 in runs_of(r):
                        ax.plot([-0.008, -0.008], [r0, r1], transform=ax.get_yaxis_transform(),
                                lw=6, color="limegreen", clip_on=False, solid_capstyle="butt")
                    ax.plot([e["tick"].min(), e["tick"].max()], [-0.012, -0.012],
                            transform=ax.get_xaxis_transform(), lw=6, color="limegreen",
                            clip_on=False, solid_capstyle="butt")
                    if j == 0:            # masked stretches, on the data
                        bits = cause_bits(e["s"], iv)
                        ov = np.zeros((hi - lo, nt, 4))
                        for rr, tc, b in zip(r, e["tick"], bits):
                            if not b:
                                continue
                            col = next(c for bit, _, c in CAUSE if b & bit)
                            a0 = int(max(0, round(tc) - w - t_lo))
                            a1 = int(min(nt, round(tc) + w + 1 - t_lo))
                            if a1 > a0 and 0 <= rr - lo < hi - lo:
                                ov[rr - lo, a0:a1] = (*col, 0.35)
                        ax.imshow(ov, origin="lower", aspect="auto", interpolation="none",
                                  extent=[t_lo - 0.5, t_hi - 0.5, lo - 0.5, hi - 0.5])
                ax.set_xlim(t_lo - 0.5, t_hi - 0.5)
                ax.set_ylim(lo - 0.5, hi - 0.5)
                ax.set_title(f"{P}: {title}", fontsize=9, loc="left")
                ax.tick_params(labelsize=8)
                if j == 0:
                    ax.set_ylabel("channel (anode order)", fontsize=8)
                if P == "W":
                    ax.set_xlabel("tick (500 ns, LMN-resampled data)", fontsize=8)
            cax = fig.add_axes([(W - R - CB + 15) / W, y / H, 15 / W, h / H])
            fig.colorbar(im, cax=cax).set_label("ADC", fontsize=8)
            y -= GY
        if exp:
            y -= 10
            for k, ylab in (("rms", "transverse RMS (ticks)"), ("cen", "centroid offset (ticks)"),
                            ("amp", "amplitude (sum ADC)")):
                y -= PH
                ax = fig.add_axes([L / W, y / H, (W - L - R - CB) / W, PH / H])
                # one colour per stretch, by priority (overlap, bend, end): no stacked shading
                if len(iv):
                    grid = np.arange(np.min(iv[:, 0]), np.max(iv[:, 1]) + 1.0, 1.0)
                    cat = np.full(len(grid), -1)
                    for k_, (bit, _, _) in reversed(list(enumerate(CAUSE))):
                        for s0, s1, c in iv:
                            if int(c) & bit:
                                cat[(grid >= s0) & (grid <= s1)] = k_
                    edges = np.flatnonzero(np.diff(cat)) + 1
                    for g0, g1 in zip(np.r_[0, edges], np.r_[edges, len(grid)]):
                        if cat[g0] >= 0:
                            ax.axvspan(grid[g0], grid[g1 - 1], color=CAUSE[cat[g0]][2], alpha=0.18, lw=0)
                for P, e in exp.items():
                    l, = ax.plot(e["s"], e[k], ".", ms=2.5, label=P)
                    f = e["flag"] > 0
                    ax.plot(e["s"][f], e[k][f], "o", ms=5, mfc="none", color=l.get_color(), lw=0.7)
                if k == "amp":
                    ax.set_yscale("log")
                if k == "cen":
                    ax.set_ylim(-25, 25)
                ax.set_ylabel(ylab, fontsize=8)
                ax.tick_params(labelsize=8)
                ax.set_xlim(min(e["s"].min() for e in exp.values()) - 20,
                            max(e["s"].max() for e in exp.values()) + 20)
                if k == "rms":
                    hs = [plt.Rectangle((0, 0), 1, 1, color=c, alpha=0.3) for _, _, c in CAUSE]
                    lg = ax.legend(fontsize=7, ncol=3, loc="upper right", frameon=False,
                                   title="plane (circled: flagged channel)", title_fontsize=7)
                    ax.add_artist(lg)
                    ax.legend(hs, [f"masked: {n}" for _, n, _ in CAUSE], fontsize=7, ncol=3,
                              loc="upper left", frameon=False)
                if k == "amp":
                    ax.set_xlabel("distance s down the beam (mm)", fontsize=8)
                y -= PG
        noise = {P: float(np.median(sig[lo:hi])) for P, (lo, hi) in PLANES.items()}
        fig.text(L / W, 1 - 18 / H,
                 f"trigger {trig}, anode {a.anode}{'  -  ' + label if label else ''};  noise (median robust "
                 "sigma, ADC): " + ", ".join(f"{P} {v:.1f}" for P, v in noise.items())
                 + ("   |  green bars: expected track's channels and ticks; dashed: corridor;"
                    " shading: masked (grey end, magenta overlap, green bend)" if exp else ""),
                 fontsize=10)
        p = out / f"shot-{trig}-a{a.anode}.png"
        fig.savefig(p, dpi=100)
        plt.close(fig)
        print(f"{p}: {W}x{H} px, ticks {t_lo}-{t_hi}, {len(cols) - 1} simulation(s)")


if __name__ == "__main__":
    main()
