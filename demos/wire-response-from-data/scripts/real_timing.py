#!/usr/bin/env python3
"""Per-plane hit timing of real laser shots against WCT simulations.

    real_timing.py RUNDIR TRIGGERS.txt OUTDIR --tag TAG NAME=SIM.npz[@ANODE] [...]
                   [--step 1]

Hit features, as an experimenter would read them: a unipolar (collection)
signal's peak tick, and a bipolar (induction) signal's zero crossing between
its positive lobe and the following negative one.  The collection plane is
V on the bad APA (anode 0) and W elsewhere.

Per shot (every --step-th of TRIGGERS.txt; SIM.npz frame events 100, 101,
... in TRIGGERS order, simulated with candidate NAME on ANODE, default 0):
the real frame is resampled from 512 ns to 500 ns (LMN, as in production);
the simulation is converted to ADC and placed on that grid at a nominal offset (found on the first shot, +-800 ticks) and one common
shift per shot (correlation over all planes, +-30 ticks); then per channel
whose simulated peak exceeds 20% of its plane's largest and whose data
exceed 8 sigma, the data feature is found within a window around the
simulated one and the difference (data - simulation, ticks) recorded.

With --mask (track_mask.py), the channels masked for a shot (track ends,
overlaps with other tracks, bends) are left out.

Per plane and candidate: the median difference over channels and shots, its
spread, and the per-shot median against the shot's track slope (simulated
feature tick per channel): a beam misplaced across a plane's wires shifts
that plane's hits in proportion to the slope, while a time offset does not.
The plane-to-plane differences of the medians are the timing information:
the common shift cancels, and the plane spacing and drift are already in
the simulation.

Writes OUTDIR/timing-TAG.csv (per shot, candidate and plane) and
timing-TAG.tex (macros).
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from rawdata import masked_rows, PLANES, RealFrames, Aligner, sim_frame  # noqa: E402

KEYS = {"G-nom": "Gnom", "G-bad": "Gbad", "G-bad-T": "GbadT", "P0": "Pzero",
        "Pfloat": "Pfloat", "Pbfloat": "Pbfloat", "L2": "Ltwo", "P-nom": "Pnom",
           "L2-nom": "Ltwonom", "L2T": "Ltwot", "L2T-nom": "Ltwotnom"}


def feature(w, kind, lo, hi):
    lo, hi = max(lo, 1), min(hi, len(w) - 2)
    if hi - lo < 5:
        return np.nan
    if kind == "peak":
        k = lo + int(np.argmax(w[lo:hi]))
        a, b, c = w[k - 1:k + 2]
        den = a - 2 * b + c
        return k + (0.5 * (a - c) / den if den != 0 else 0.0)
    kp = lo + int(np.argmax(w[lo:hi]))
    kn = kp + int(np.argmin(w[kp:min(hi + 20, len(w) - 1, kp + 40)]))
    if kn <= kp:
        return np.nan
    seg = w[kp:kn + 1]
    z = np.flatnonzero((seg[:-1] > 0) & (seg[1:] <= 0))
    if not len(z):
        return np.nan
    j = z[0]
    return kp + j + seg[j] / (seg[j] - seg[j + 1])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("rundir")
    ap.add_argument("triggers")
    ap.add_argument("outdir")
    ap.add_argument("sims", nargs="+")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--frac", type=float, default=0.2)
    ap.add_argument("--mask", help="track_mask.py output: leave the masked channels out")
    ap.add_argument("--nsig", type=float, default=8.0)
    a = ap.parse_args()
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    trigs = [int(x) for x in open(a.triggers).read().split()]
    frames = RealFrames(a.rundir)
    mk = np.load(a.mask) if a.mask else None

    rows, summary = [], []
    for spec in a.sims:
        name, path = spec.split("=", 1)
        anode = 0
        if "@" in path:
            path, an = path.rsplit("@", 1)
            anode = int(an)
        label = name if anode == 0 else f"{name}@a{anode}"
        kinds = {P: ("peak" if P == ("V" if anode == 0 else "W") else "zero") for P in PLANES}
        sf = dict(np.load(path))

        al = Aligner(wide=800, local=80)
        allres = {P: [] for P in PLANES}
        for i in range(0, len(trigs), a.step):
            d, sg, t0 = frames.frame(trigs[i], anode)
            masked = np.zeros(d.shape[0], bool)
            masked[masked_rows(mk, trigs[i], anode)] = True
            m, _ = al.align(sim_frame(sf, anode, 100 + i)[0], d, t0)
            for P, (lo, hi) in PLANES.items():
                mm, dd = m[lo:hi], d[lo:hi]
                pk = np.abs(mm).max(1)
                cs, ls, ts = [], [], []
                for c in np.flatnonzero((pk > a.frac * max(pk.max(), 1e-30)) & ~masked[lo:hi]):
                    if np.abs(dd[c]).max() < a.nsig * max(sg[lo + c], 0.5):
                        continue
                    tm = feature(mm[c], kinds[P], 0, mm.shape[1])
                    if not np.isfinite(tm):
                        continue
                    pre = 25 if kinds[P] == "zero" else 15
                    td = feature(dd[c], kinds[P], int(tm) - pre, int(tm) + 15)
                    if np.isfinite(td):
                        cs.append(c)
                        ls.append(td - tm)
                        ts.append(tm)
                allres[P] += ls
                if len(cs) > 20:
                    rows.append(dict(fr=label, trigger=trigs[i], plane=P, kind=kinds[P], n=len(cs),
                                     lag=float(np.median(ls)),
                                     spread=float(1.4826 * np.median(np.abs(np.array(ls) - np.median(ls)))),
                                     slope=float(np.polyfit(cs, ts, 1)[0])))
        print(f"{label} (anode {anode}): data minus simulation, ticks")
        med = {}
        for P in PLANES:
            x = np.array(allres[P])
            r = [q for q in rows if q["fr"] == label and q["plane"] == P]
            if len(x) == 0 or len(r) < 5:
                continue
            med[P] = float(np.median(x))
            sl = np.array([q["slope"] for q in r])
            lg = np.array([q["lag"] for q in r])
            corr = float(np.corrcoef(sl, lg)[0, 1]) if np.std(sl) > 0 else float("nan")
            sh = 1.4826 * np.median(np.abs(lg - np.median(lg)))
            print(f"  {P} {kinds[P]:4s}: median {med[P]:+6.2f} (per channel spread "
                  f"{1.4826 * np.median(np.abs(x - med[P])):.2f}; per-shot spread {sh:.2f}; "
                  f"corr with slope {corr:+.2f}; {len(r)} shots)")
            summary.append(dict(fr=label, plane=P, med=med[P], corr=corr, shot_spread=sh))
        if len(med) == 3:
            print("  " + "  ".join(f"{p}-{q} {med[p] - med[q]:+.2f}" for p, q in (("U", "V"), ("W", "V"), ("U", "W"))))
        for p, q in (("U", "V"), ("W", "V")):
            if p in med and q in med:
                summary.append(dict(fr=label, plane=f"{p}{q}", med=med[p] - med[q],
                                    corr=float("nan"), shot_spread=float("nan")))

    with open(out / f"timing-{a.tag}.csv", "w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    lines = [f"% generated by {Path(__file__).name}; do not edit"]
    for q in summary:
        key = KEYS.get(q["fr"].split("@")[0], "X") + ("Ctrl" if "@" in q["fr"] else "")
        lines.append(f"\\newcommand{{\\{a.tag}{key}{q['plane']}}}{{{q['med']:+.1f}}}")
        if np.isfinite(q["corr"]):
            lines.append(f"\\newcommand{{\\{a.tag}{key}{q['plane']}Corr}}{{{q['corr']:+.2f}}}")
    (out / f"timing-{a.tag}.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
