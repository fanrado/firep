#!/usr/bin/env python3
"""Veto laser shots near ADC saturation; tally what survives.

    sat_veto.py OUTDIR --tag TAG --run NAME EXTRACTED.npz [...] [--target 0]
                [--control 2] [--cuts 0.3,0.5,0.7,0.9,1.0] [--stuck 200]

For every shot (``daq_inspect.py extract`` files), every anode and plane, and
every channel: the baseline is the median over the tick window; the
*headroom* is the room to the rail the signal moves toward (16383 - baseline
upward, baseline downward); the channel's score is its largest excursion over
its headroom, in either direction.  A plane's score is its worst channel, a
shot's score its worst plane of the target anode.  Score 1 means a sample
reached a rail; a shot passes cut f if its score is below f, i.e. no channel
of the target used more than a fraction f of its headroom.

A shot is *good* at cut f if it passes the cut, its worst channel peaks away
from the window edges, and it shows a track: at least --min-chan channels of the target's collection plane (--collection,
V for the bad APA) with a peak above --sig-thr ADC, so misfires and beams
missing the anode are not counted.

Channels whose baseline is within --stuck ADC of a rail (dead or stuck
channels) are excluded and listed.  The tick of each shot's largest target
excursion is reported, to check the track lies inside the window (a peak
within 20 ticks of an edge is flagged).

Writes OUTDIR/veto-TAG.csv (per shot), veto-TAG.pdf (score distributions and
score against time) and veto-TAG.tex (macros: shots, passing per cut).
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ADC_MAX = 16383
PLANES = [("U", 0, 800), ("V", 800, 1600), ("W", 1600, 2560)]
CLOCK = 62.5e6
WORDS = {"0.3": "Three", "0.5": "Five", "0.7": "Seven", "0.9": "Nine", "1.0": "Ten"}


def scores(raw, stuck):
    """Per-channel score, peak tick, and stuck mask for one anode frame."""
    base = np.median(raw, axis=1)
    x = raw.astype(float) - base[:, None]
    up = np.maximum(ADC_MAX - base, 1.0)
    dn = np.maximum(base, 1.0)
    s_up = x.max(1) / up
    s_dn = -x.min(1) / dn
    s = np.maximum(s_up, s_dn)
    st = (base < stuck) | (base > ADC_MAX - stuck)
    s[st] = 0.0
    peak = np.argmax(np.abs(x), axis=1)
    return s, peak, st


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("outdir")
    ap.add_argument("files", nargs="+")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--target", type=int, default=0)
    ap.add_argument("--control", type=int, default=2)
    ap.add_argument("--cuts", default="0.3,0.5,0.7,0.9,1.0")
    ap.add_argument("--stuck", type=float, default=200.0)
    ap.add_argument("--collection", default="V")
    ap.add_argument("--sig-thr", type=float, default=100.0)
    ap.add_argument("--min-chan", type=int, default=50)
    a = ap.parse_args()
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    cuts = [float(c) for c in a.cuts.split(",")]

    rows, stuck_t, stuck_c = [], set(), set()
    for path in a.files:
        f = np.load(path)
        lo_t, hi_t = f["ticks"]
        for trig, ts in zip(f["triggers"], f["timestamps"]):
            row = dict(trigger=int(trig), ts=int(ts))
            for an, key, st_set in ((a.target, "t", stuck_t), (a.control, "c", stuck_c)):
                raw = f[f"frame_a{an}_{trig}"]
                s, peak, st = scores(raw, a.stuck)
                st_set.update(np.flatnonzero(st).tolist())
                for P, lo, hi in PLANES:
                    row[f"{key}_{P}"] = float(s[lo:hi].max())
                    row[f"{key}_{P}_rail"] = int((s[lo:hi] >= 1.0).sum())
                row[f"{key}_score"] = max(row[f"{key}_{P}"] for P, _, _ in PLANES)
                if key == "t":
                    lo_c, hi_c = next((lo, hi) for P, lo, hi in PLANES if P == a.collection)
                    xc = raw[lo_c:hi_c].astype(float)
                    xc -= np.median(xc, axis=1, keepdims=True)
                    row["t_trackch"] = int((xc.max(1) > a.sig_thr).sum())
                    c = int(np.argmax(s))
                    row["t_peak_tick"] = int(peak[c]) + int(lo_t)
                    row["edge"] = int(peak[c] < 20 or peak[c] > (hi_t - lo_t) - 20)
            rows.append(row)
    rows.sort(key=lambda r: r["trigger"])
    t0 = rows[0]["ts"]
    for r in rows:
        r["t_s"] = (r["ts"] - t0) / CLOCK

    with open(out / f"veto-{a.tag}.csv", "w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    st_ = np.array([r["t_score"] for r in rows])
    sc_ = np.array([r["c_score"] for r in rows])
    n = len(rows)
    # good also requires the worst channel's peak away from the window edges
    # (otherwise part of the track, and any saturation there, may be outside)
    track = np.array([r["t_trackch"] >= a.min_chan and not r["edge"] for r in rows])
    passing = {c: int(((st_ < c) & track).sum()) for c in cuts}
    passing_both = {c: int(((st_ < c) & (sc_ < c) & track).sum()) for c in cuts}

    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    bins = np.linspace(0, 1.0001, 51)
    ax[0].hist(np.minimum(st_, 1.0), bins=bins, histtype="step", label=f"anode {a.target}", lw=1.5)
    ax[0].hist(np.minimum(sc_, 1.0), bins=bins, histtype="step", label=f"anode {a.control}", lw=1.5)
    for c in cuts:
        ax[0].axvline(c, color="0.6", lw=0.5, ls=":")
    ax[0].set(xlabel="shot score (worst channel's excursion / headroom; 1 = rail)",
              ylabel="shots", yscale="log", title=f"{a.run}: {n} shots")
    ax[0].legend(frameon=False, fontsize=8)
    t = np.array([r["t_s"] for r in rows])
    for P, _, _ in PLANES:
        ax[1].plot(t, [min(r[f"t_{P}"], 1.0) for r in rows], ".", ms=2, label=P)
    ax[1].set(xlabel="seconds since first shot", ylabel=f"anode {a.target} plane score",
              title="target, per plane")
    ax[1].legend(frameon=False, fontsize=8)
    ax[2].plot(cuts, [passing[c] for c in cuts], "o-", label=f"anode {a.target} below cut")
    ax[2].plot(cuts, [passing_both[c] for c in cuts], "s--", label="both anodes below cut")
    ax[2].set(xlabel="cut f", ylabel="shots passing", title="tally")
    ax[2].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / f"veto-{a.tag}.pdf")

    lines = [f"% generated by {Path(__file__).name}; do not edit",
             f"\\newcommand{{\\{a.tag}N}}{{{n}}}",
             f"\\newcommand{{\\{a.tag}MinScore}}{{{st_.min():.2f}}}",
             f"\\newcommand{{\\{a.tag}MedScore}}{{{np.median(np.minimum(st_, 1)):.2f}}}",
             f"\\newcommand{{\\{a.tag}Railed}}{{{int((st_ >= 1).sum())}}}",
             f"\\newcommand{{\\{a.tag}Stuck}}{{{len(stuck_t)}}}",
             f"\\newcommand{{\\{a.tag}NoTrack}}{{{int((~track).sum())}}}"]
    for c in cuts:
        wd = WORDS.get(f"{c:.1f}", "X")
        lines += [f"\\newcommand{{\\{a.tag}Pass{wd}}}{{{passing[c]}}}",
                  f"\\newcommand{{\\{a.tag}PassBoth{wd}}}{{{passing_both[c]}}}"]
    (out / f"veto-{a.tag}.tex").write_text("\n".join(lines) + "\n")

    print(f"{a.run}: {n} shots; target score min {st_.min():.3f}, median "
          f"{np.median(np.minimum(st_, 1)):.3f}; {int((st_ >= 1).sum())} reach a rail")
    print(f"  stuck/dead channels excluded: anode {a.target}: {sorted(stuck_t)[:20]}"
          f"{' ...' if len(stuck_t) > 20 else ''} ({len(stuck_t)}); anode {a.control}: {len(stuck_c)}")
    print(f"  peak within 20 ticks of the window edge: {sum(r['edge'] for r in rows)} shots")
    print(f"  shots without a track (< {a.min_chan} {a.collection} channels above {a.sig_thr:g} ADC)"
          f" or peaking at a window edge: {int((~track).sum())}")
    print("  good shots (below cut and with a track):")
    print("  cut f   anode-%d             both anodes" % a.target)
    for c in cuts:
        print(f"  {c:4.2f}   {passing[c]:6d}             {passing_both[c]:6d}")
    best = sorted(rows, key=lambda r: r["t_score"])[:5]
    print("  lowest-score shots: " + ", ".join(
        f"trigger {r['trigger']} ({r['t_score']:.3f}; U {r['t_U']:.2f} V {r['t_V']:.2f} W {r['t_W']:.2f})"
        for r in best))


if __name__ == "__main__":
    main()
