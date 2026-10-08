#!/usr/bin/env python3
"""Per-channel amplitudes from many laser shots: electronics gain vs field response.

    real_gain.py RUNDIR TRIGGERS.txt SIM.npz MASK.npz GROUPS.jsonnet OUTDIR --tag TAG
                 --anode 2 [--step 1]

Per shot (SIM.npz: the shots' fitted beams simulated with a reference FR;
frame events 100, 101, ... in TRIGGERS order), per unmasked strong channel:
the amplitude a_c of the simulated waveform that best fits the data (with a
lag within +-3 ticks), divided by the shot's ionization profile g(s) at the
channel's distance s down the beam.  g(s) is the collection plane's a_c,
running-median smoothed along s (+-15 channels), so on the collection plane
the ratio measures each channel against its neighbours, and on the
induction planes it measures the plane's amplitude relative to collection,
channel by channel.

Accumulated over shots, per channel: the median ratio r_c and its count.
Then:

- per plane, the median r (the plane's amplitude relative to collection,
  data over model) and the channel-to-channel spread;
- repeatability: the correlation of r_c between even and odd shots.  A
  pattern that repeats is a property of the channel (gain) or of its wire;
  noise does not repeat;
- electronics groups (GROUPS.jsonnet: the 64-channel front-end groups of
  the WCT PDHD noise filter, each 20 U, 20 V and 24 W channels on the same
  ASICs): per group and plane the mean deviation of r_c from the plane's
  median.  A gain that varies from ASIC to ASIC moves a group's U, V and W
  together (correlated across planes); a field-response difference is
  plane-wide and uniform over groups.

Writes OUTDIR/gain-TAG.csv (per channel), gain-TAG.pdf, gain-TAG.tex.
"""
import argparse
import csv
import re
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))
from rawdata import PLANES, RealFrames, Aligner, sim_frame, fshift, masked_rows  # noqa: E402
from real_er import lag_scan  # noqa: E402


def running_median(v, half):
    return np.array([np.median(v[max(0, i - half):i + half + 1]) for i in range(len(v))])


def load_groups(path, anode):
    txt = open(path).read()
    groups = [list(map(int, re.findall(r"\d+", g))) for g in re.findall(r"\[([\d,\s]+)\]", txt)]
    lo, hi = 2560 * anode, 2560 * (anode + 1)
    out = [[c - lo for c in g] for g in groups if lo <= min(g) and max(g) < hi]
    if not out:                      # offsets within an anode (no anode encoded)
        out = [g for g in groups if max(g) < 2560]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("rundir")
    ap.add_argument("triggers")
    ap.add_argument("sim")
    ap.add_argument("mask")
    ap.add_argument("groups")
    ap.add_argument("outdir")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--anode", type=int, default=2)
    ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--frac", type=float, default=0.2)
    a = ap.parse_args()
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    trigs = [int(x) for x in open(a.triggers).read().split()]
    frames = RealFrames(a.rundir)
    sf = np.load(a.sim)
    mk = np.load(a.mask)
    coll = "V" if a.anode == 0 else "W"
    al = Aligner(wide=800, local=80)
    ratios = {r: [[], []] for r in range(2560)}          # even, odd shots (as processed)
    nproc = 0
    for i in range(0, len(trigs), a.step):
        trig = trigs[i]
        d, sig, t0 = frames.frame(trig, a.anode)
        m, _ = al.align(sim_frame(sf, a.anode, 100 + i)[0], d, t0)
        if (d * m).sum() / max((m * m).sum(), 1e-30) < 0.2:
            continue
        masked = np.zeros(2560, bool)
        masked[masked_rows(mk, trig, a.anode)] = True
        amps, svals = {}, {}
        for P, (lo, hi) in PLANES.items():
            k = f"_{trig}_{a.anode}_{P}"
            if f"row{k}" not in mk:
                continue
            srow = dict(zip(mk[f"row{k}"], mk[f"s{k}"]))
            mm, dd = m[lo:hi], d[lo:hi]
            pk = np.abs(mm).max(1)
            on = np.array([c for c in np.flatnonzero(pk > a.frac * max(pk.max(), 1e-30))
                           if not masked[lo + c] and (lo + c) in srow])
            if len(on) < 5:
                continue
            cl = lag_scan(dd[on], mm[on], 3.0)
            for j, c in enumerate(on):
                mc = fshift(mm[c][None], cl[j])[0]
                t = int(np.argmax(np.abs(mc)))
                w0, w1 = max(0, t - 40), min(dd.shape[1], t + 41)
                x, y = mc[w0:w1], dd[c, w0:w1]
                amps[lo + c] = (x @ y) / max(x @ x, 1e-30)
                svals[lo + c] = srow[lo + c]
        lo, hi = PLANES[coll]
        cr = sorted((svals[r], amps[r]) for r in amps if lo <= r < hi)
        if len(cr) < 20:
            continue
        s_c, a_c = np.array(cr).T
        g = running_median(a_c, 15)
        for r, av in amps.items():
            gv = np.interp(svals[r], s_c, g)
            if gv > 0:
                ratios[r][nproc % 2].append(av / gv)
        nproc += 1

    rows = []
    for r in range(2560):
        e, o = ratios[r]
        allv = e + o
        if len(allv) < 5:
            continue
        P = "U" if r < 800 else "V" if r < 1600 else "W"
        rows.append(dict(row=r, plane=P, n=len(allv), r=float(np.median(allv)),
                         r_even=float(np.median(e)) if len(e) >= 3 else np.nan,
                         r_odd=float(np.median(o)) if len(o) >= 3 else np.nan))
    with open(out / f"gain-{a.tag}.csv", "w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    groups = load_groups(a.groups, a.anode)
    byrow = {x["row"]: x for x in rows}
    med = {P: np.median([x["r"] for x in rows if x["plane"] == P]) for P in PLANES}
    lines = [f"% generated by {Path(__file__).name}; do not edit"]
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    print(f"anode {a.anode}: {len(rows)} channels with >= 5 shots")
    for P in PLANES:
        sel = [x for x in rows if x["plane"] == P]
        rv = np.array([x["r"] for x in sel])
        ev = np.array([x["r_even"] for x in sel])
        od = np.array([x["r_odd"] for x in sel])
        ok = np.isfinite(ev) & np.isfinite(od)
        corr = float(np.corrcoef(ev[ok], od[ok])[0, 1]) if ok.sum() > 5 else float("nan")
        spread = float(1.4826 * np.median(np.abs(rv - np.median(rv))))
        print(f"  {P}: {len(sel)} channels; median ratio {np.median(rv):.3f}; channel spread {spread:.3f};"
              f" even/odd correlation {corr:+.2f}")
        lines += [f"\\newcommand{{\\{a.tag}{P}Ratio}}{{{np.median(rv):.3f}}}",
                  f"\\newcommand{{\\{a.tag}{P}Spread}}{{{spread:.3f}}}",
                  f"\\newcommand{{\\{a.tag}{P}Corr}}{{{corr:+.2f}}}",
                  f"\\newcommand{{\\{a.tag}{P}N}}{{{len(sel)}}}"]
        ax[0].plot([x["row"] for x in sel], rv, ".", ms=2, label=P)
        ax[1].plot(ev[ok], od[ok], ".", ms=2, label=f"{P} (r={corr:+.2f})")
    ax[0].set(xlabel="channel (anode order)", ylabel="amplitude / collection profile (data/model)",
              title=f"anode {a.anode}: per-channel ratio")
    ax[0].legend(fontsize=7)
    ax[1].set(xlabel="even shots", ylabel="odd shots", title="repeatability per channel")
    ax[1].legend(fontsize=7)

    # electronics groups: correlated deviations across planes?  Pairwise, over the
    # groups whose channels the beams cover on both planes of the pair
    gd = []
    for g in groups:
        dv = {}
        for P, (lo, hi) in PLANES.items():
            v = [byrow[c]["r"] / med[P] - 1 for c in g if lo <= c < hi and c in byrow]
            if len(v) >= 3:
                dv[P] = np.mean(v)
        gd.append(dv)
    for (p1, p2), mk_ in ((("U", "V"), "o"), (("U", "W"), "s"), (("V", "W"), "^")):
        pairs = np.array([(x[p1], x[p2]) for x in gd if p1 in x and p2 in x])
        if len(pairs) >= 5:
            c = float(np.corrcoef(pairs[:, 0], pairs[:, 1])[0, 1])
            print(f"  electronics groups covering {p1} and {p2}: {len(pairs)}; correlation of group-mean "
                  f"deviations {c:+.2f} (spreads {np.std(pairs[:, 0]):.3f}, {np.std(pairs[:, 1]):.3f})")
            lines += [f"\\newcommand{{\\{a.tag}Groups{p1}{p2}}}{{{len(pairs)}}}",
                      f"\\newcommand{{\\{a.tag}GroupCorr{p1}{p2}}}{{{c:+.2f}}}"]
            ax[2].plot(pairs[:, 1], pairs[:, 0], mk_, ms=4, label=f"{p1} vs {p2} ({len(pairs)}; r={c:+.2f})")
        else:
            print(f"  electronics groups covering {p1} and {p2}: {len(pairs)} (too few)")
    gs = {P: np.std([x[P] for x in gd if P in x]) for P in PLANES}
    for P, v in gs.items():
        lines.append(f"\\newcommand{{\\{a.tag}GroupSpread{P}}}{{{v:.3f}}}")
    ax[2].set(xlabel="group mean deviation (second plane)", ylabel="group mean deviation (first plane)",
              title="64-channel electronics groups")
    ax[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / f"gain-{a.tag}.pdf")
    (out / f"gain-{a.tag}.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
