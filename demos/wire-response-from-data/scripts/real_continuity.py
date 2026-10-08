#!/usr/bin/env python3
"""Charge continuity across the APA boundary: the bad APA's collection fraction.

    real_continuity.py RUNDIR OUTDIR --tag TAG
        --a0 TRIG0.txt LINES0.csv MASK0.npz --model0 NAME SIM0.npz FR0 [--model0 ...] \\
        --a2 TRIG2.txt LINES2.csv MASK2.npz SIM2.npz FR2 \\
        [--zb 2312] [--near 150,600]

The laser beam passes from the healthy anode 2 into the bad APA (anode 0)
across the gap between them (z ~ 2305-2319 mm), so its ionization per mm is
continuous there.  The collected charge per mm on each side, extrapolated
to the boundary, compares:

- anode 2: W collects everything (sum rule; the nominal field);
- anode 0: V collects a fraction f_V of the drifting charge; with W floating,
  some may end on W.

Both collection planes are read out with collection settings (the bad
APA's baselines were swapped to match the roles), so their gains should
match, and the ratio measures f_V directly - a field-response quantity
that no electronics response mimics.

Per channel of each collection plane (unmasked; strong): the data's signed
integral over the whole pulse (30 ticks beyond where the simulated pulse
exceeds 0.5% of its peak) over the simulation's, g.  By the sum rule a
collection signal's integral is the net collected charge (times the
electronics' integral), whatever the field response's shape; the simulations use the same ionization (5000 e/mm),
so g is the ionization relative to the simulation, times (gain) times
(collected fraction relative to the model's).  The model's collected
fraction on that plane, f_model, comes from its FR file (each impact
position's net charge on the plane, summed over wire regions and averaged
over the bin-weighted impacts).  So per shot

    f_V(data) = [g_0(z_b) f_model,0] / [g_2(z_b) f_model,2]

with g extrapolated to the boundary z_b by a robust straight line in z over
NEAR (mm from the boundary, beyond the masked track ends).  Shots fitted on
both anodes are used.

Writes OUTDIR/continuity-TAG.csv, .pdf and .tex.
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
from rawdata import PLANES, RealFrames, Aligner, sim_frame, masked_rows  # noqa: E402


def fraction_from_wct(path, plane_id):
    import bz2
    import json
    with bz2.open(path, "rt") if str(path).endswith(".bz2") else open(path) as fp:
        j = json.load(fp)
    fr = j["FieldResponse"]
    period = fr["period"]
    pl = next(p["PlaneResponse"] for p in fr["planes"] if p["PlaneResponse"]["planeid"] == plane_id)
    pitch = pl["pitch"]
    q = {}
    for pr in pl["paths"]:
        pp = pr["PathResponse"]
        cur = np.array(pp["current"]["array"]["elements"], float)
        k = int(round(10 * ((pp["pitchpos"] / pitch) % 1.0))) % 10   # impact in 0.1 pitch
        k = min(k, 10 - k)                                             # 0..5 by symmetry
        q[k] = q.get(k, 0.0) + cur.sum() * period
    # sum(current) * period is the net charge in units of e (as fr_compare.py)
    # the paths sample one side of each wire (21 regions x 6 impacts), so each
    # impact's total over the regions is its charge on the whole plane; bins 0
    # and 0.5 pitch stand for half a bin each
    w = np.array([0.5, 1, 1, 1, 1, 0.5])
    vals = np.array([q.get(k, 0.0) for k in range(6)])
    return float(abs((w * vals).sum() / w.sum()))


def profile(frames, trig, an, sf, ev, mk, coll, al):
    """(z, g) per unmasked strong collection channel for one shot."""
    d, sig, t0 = frames.frame(trig, an)
    m, _ = al.align(sim_frame(sf, an, ev)[0], d, t0)
    if (d * m).sum() / max((m * m).sum(), 1e-30) < 0.2:
        return None
    masked = np.zeros(2560, bool)
    masked[masked_rows(mk, trig, an)] = True
    k = f"_{trig}_{an}_{coll}"
    rows, s = mk[f"row{k}"], mk[f"s{k}"]
    lo, hi = PLANES[coll]
    pk = np.abs(m[lo:hi]).max()
    out = []
    n = d.shape[1]
    for r, sv in zip(rows, s):
        if masked[r]:
            continue
        x = m[r]
        if np.abs(x).max() < 0.2 * pk:
            continue
        # the signed integral over the whole pulse (+-PAD ticks beyond where the
        # model exceeds 0.5% of its peak): proportional to the net collected
        # charge whatever the field response's shape (sum rule)
        on = np.flatnonzero(np.abs(x) > 0.005 * np.abs(x).max())
        w0, w1 = max(0, on[0] - 30), min(n, on[-1] + 31)
        den = x[w0:w1].sum()
        if den <= 0:
            continue
        out.append((sv, d[r, w0:w1].sum() / den))
    return np.array(out) if len(out) >= 10 else None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("rundir")
    ap.add_argument("outdir")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--a0", nargs=3, required=True, metavar=("TRIG", "LINES", "MASK"))
    ap.add_argument("--model0", nargs=3, action="append", required=True,
                    metavar=("NAME", "SIM", "FR"),
                    help="a model for the bad APA's normalisation (repeatable); the result "
                         "should not depend on it")
    ap.add_argument("--a2", nargs=5, required=True)
    ap.add_argument("--zb", type=float, default=2312.0)
    ap.add_argument("--near", default="150,600")
    a = ap.parse_args()
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    near = [float(x) for x in a.near.split(",")]
    frames = RealFrames(a.rundir)
    tf2, lf2, mf2, sf2, fr2 = a.a2
    t0f, l0f, m0f = a.a0
    a2 = dict(trigs=[int(x) for x in open(tf2).read().split()],
              lines={int(r["trigger"]): r for r in csv.DictReader(open(lf2))},
              mk=np.load(mf2), sf=np.load(sf2), coll="W", f=fraction_from_wct(fr2, 2),
              al=Aligner(wide=800, local=80))
    trigs0 = [int(x) for x in open(t0f).read().split()]
    lines0 = {int(r["trigger"]): r for r in csv.DictReader(open(l0f))}
    mk0 = np.load(m0f)
    print(f"anode 2: W collects {a2['f']:.3f} e per electron in {Path(fr2).name}")
    both = [t for t in trigs0 if t in a2["trigs"]]
    print(f"{len(both)} shots fitted on both anodes")

    def boundary(p, L):
        o = np.array([float(L[k]) for k in ("ox", "oy", "oz")])
        u = np.array([float(L[k]) for k in ("ux", "uy", "uz")])
        z = o[2] + p[:, 0] * u[2]
        dz = np.abs(z - a.zb)
        sel = (dz >= near[0]) & (dz <= near[1])
        if sel.sum() < 8:
            return None
        zz, gg = z[sel], p[sel, 1]
        keep = np.ones(len(zz), bool)
        for _ in range(4):                        # robust straight line in z
            c = np.polyfit(zz[keep], gg[keep], 1)
            res = gg - np.polyval(c, zz)
            sc = 1.4826 * np.median(np.abs(res[keep])) + 1e-6
            keep = np.abs(res) < 3 * sc
        return float(np.polyval(c, a.zb)), (z, p[:, 1], c)

    # anode 2 once
    g2, prof2 = {}, {}
    for t in both:
        p = profile(frames, t, 2, a2["sf"], 100 + a2["trigs"].index(t), a2["mk"], "W", a2["al"])
        if p is not None:
            b = boundary(p, a2["lines"][t])
            if b is not None and b[0] > 0:
                g2[t], prof2[t] = b
    results, rows = {}, []
    lines = [f"% generated by {Path(__file__).name}; do not edit",
             f"\\newcommand{{\\{a.tag}FmodelTwo}}{{{a2['f']:.3f}}}"]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    for name, sfp, frp in a.model0:
        f0 = fraction_from_wct(frp, 1)
        sf0 = np.load(sfp)
        al0 = Aligner(wide=800, local=80)
        fv = []
        ex = None
        for t in both:
            if t not in g2:
                continue
            p = profile(frames, t, 0, sf0, 100 + trigs0.index(t), mk0, "V", al0)
            if p is None:
                continue
            b = boundary(p, lines0[t])
            if b is None:
                continue
            v = b[0] * f0 / (g2[t] * a2["f"])
            fv.append(v)
            rows.append(dict(model=name, trigger=t, g0=b[0], g2=g2[t], fV=v))
            if ex is None:
                ex = (t, b[1])
        fv = np.array(fv)
        med = float(np.median(fv))
        spread = float(1.4826 * np.median(np.abs(fv - med)))
        err = spread / np.sqrt(len(fv))
        results[name] = (med, err, spread, len(fv), f0)
        print(f"{name}: model's own V fraction {f0:.3f}; data f_V = {med:.3f} +- {err:.3f} "
              f"(shot spread {spread:.3f}, {len(fv)} shots)")
        key = "".join(ch for ch in name if ch.isalpha())
        lines += [f"\\newcommand{{\\{a.tag}FV{key}}}{{{med:.3f}}}",
                  f"\\newcommand{{\\{a.tag}Fmodel{key}}}{{{f0:.3f}}}"]
        ax[1].hist(fv, bins=30, histtype="step", label=f"normalised to {name}: {med:.3f}")
        if name == a.model0[0][0] and ex is not None:
            t, (z, g, c) = ex
            ax[0].plot(z, g, ".", ms=3, color="C0", label=f"anode 0 (V), {name}")
            zz = np.linspace(min(z.min(), a.zb), max(z.max(), a.zb), 50)
            ax[0].plot(zz, np.polyval(c, zz), "-", color="C0", lw=0.8)
            z2, gg2, c2 = prof2[t]
            ax[0].plot(z2, gg2, ".", ms=3, color="C1", label="anode 2 (W), P-nom")
            zz = np.linspace(min(z2.min(), a.zb), max(z2.max(), a.zb), 50)
            ax[0].plot(zz, np.polyval(c2, zz), "-", color="C1", lw=0.8)
            ax[0].set_title(f"trigger {t}: collected charge toward the boundary")
    meds = np.array([v[0] for v in results.values()])
    allf = np.array([r["fV"] for r in rows])
    n0 = list(results.values())[0][3]
    stat = float(np.mean([v[1] for v in results.values()]))
    lines += [f"\\newcommand{{\\{a.tag}N}}{{{n0}}}",
              f"\\newcommand{{\\{a.tag}FV}}{{{np.median(meds):.3f}}}",
              f"\\newcommand{{\\{a.tag}FVerr}}{{{stat:.3f}}}",
              f"\\newcommand{{\\{a.tag}FVmodelspread}}{{{meds.max() - meds.min():.3f}}}",
              f"\\newcommand{{\\{a.tag}FVshotspread}}{{{np.mean([v[2] for v in results.values()]):.3f}}}"]
    print(f"f_V (data) = {np.median(meds):.3f}; statistical +- {stat:.3f}; range over normalising "
          f"models {meds.max() - meds.min():.3f}")
    ax[0].axvline(a.zb, color="k", ls=":", lw=0.8)
    ax[0].set(xlabel="z (mm)", ylabel="collected charge, data / simulation (signed integral)")
    ax[0].legend(fontsize=7)
    for name, v in results.items():
        ax[1].axvline(v[4], ls="--", lw=0.8, color="0.4")
    ax[1].set(xlabel=r"$f_V$: bad APA V collection fraction (dashed: the models' own)",
              ylabel="shots")
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / f"continuity-{a.tag}.pdf")
    with open(out / f"continuity-{a.tag}.csv", "w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out / f"continuity-{a.tag}.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
