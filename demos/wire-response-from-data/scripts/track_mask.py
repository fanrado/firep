#!/usr/bin/env python3
"""Profile each laser shot along its fitted beam and mask what the FR cannot explain.

    track_mask.py WIRES RUNDIR LINES.csv OUT.npz [--anodes 0,2] [--duv 2.1]
                  [--end-mm 150] [--rms-k 5] [--amp-hi 2.5] [--amp-lo 0.3]
                  [--bend-tol 4] [--margin-mm 25] [--summary OUT.csv]

For every shot of LINES.csv (track_fit.py output: port, direction, T0) and
every plane of each anode's cathode-facing face, the beam's crossing with
each channel's wire gives the channel's distance s (mm) down the track and
its expected hit tick, T0 + (x(s) - x_plane) / (v_drift * 0.5 us)  (+ the
U-V offset on U).  This expected position is independent of any field
response; only the beam fit is used.

Per channel, in a window of +-WIN ticks around the expected tick (U, V 25;
W 40), samples beyond 3 sigma of the channel's noise are weighted by their
size (collection: positive part; induction: |ADC|), giving:

- amp:  the summed weight (the charge seen near the track);
- cen:  the weighted mean tick minus the expected tick (the measured track's
        drift-time offset from the straight beam);
- rms:  the weighted RMS about that mean, the *transverse RMS*: a clean
        track crossing has a characteristic width; another track in the
        window (a cosmic ray crossing or running alongside) widens it.

Flags, on the profiles against s of the flagging planes (--flag-planes:
U and V on the bad APA, whose W is weak and is the plane under study; all
three elsewhere):

- overlap: rms above the track's robust median by RMS_K robust spreads, or
  amp above AMP_HI (below AMP_LO) times its running median over +-15
  channels (extra charge, or missing charge);
- bend:    on the collection plane, the centroid offset less a robust
  straight line in s (a residual misplacement of the beam, e.g. one
  extrapolated to another anode, is a line), smoothed by a running median
  over +-5 channels, beyond BEND_TOL ticks, or changing faster than
  SLOPE_TOL ticks per 100 mm (a fit over +-SLOPE_MM; the steep part of a
  bend passes through zero offset): the measured track leaves a straight
  line (the beam fit's residual is ~2 ticks); ``cen_`` is stored detrended
  on that plane;
- end:     within END_MM of either end of the track on the anode (the
  beam's entry at the APA edge, where the data show charge the simulation
  lacks, and its exit).

Every flag becomes an interval in s, widened by MARGIN_MM, and the union of
intervals over planes and causes masks, on every plane, the channels whose
s falls inside: a cosmic ray seen on V also masks the same stretch of track
on U and W.

Writes OUT.npz with, per shot t, anode a and plane P: ``ch_t_a_P`` (rows of
the anode frame), ``s_``, ``tick_``, ``amp_``, ``cen_``, ``rms_``,
``flag_`` (bit 1 overlap, 2 bend, 4 end) and ``mask_`` (bool); and
``intervals_t_a`` (n x 3: s0, s1, cause bits; merged) and ``causes_t_a``
(the same, unmerged).  With --summary, one CSV row
per shot and anode.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import wires as wmod  # noqa: E402
from rawdata import RealFrames, SIM_TICK  # noqa: E402
from track_fit import segments, crossings  # noqa: E402

PLANE_OF = {0: "U", 1: "V", 2: "W"}
WIN = {"U": 25, "V": 25, "W": 40}
OVERLAP, BEND, END = 1, 2, 4


def running(x, half, fn=np.median):
    out = np.empty_like(x)
    for i in range(len(x)):
        out[i] = fn(x[max(0, i - half):i + half + 1])
    return out


def merge(iv):
    """Union of (s0, s1, bits) intervals; bits ORed where they overlap."""
    iv = sorted(iv)
    out = []
    for a, b, c in iv:
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
            out[-1][2] |= c
        else:
            out.append([a, b, c])
    return out


def profile(d, sig, rows, ticks, kind, win):
    n = d.shape[1]
    amp = np.zeros(len(rows))
    cen = np.full(len(rows), np.nan)
    rms = np.full(len(rows), np.nan)
    for i, (r, tc) in enumerate(zip(rows, ticks)):
        a, b = int(round(tc)) - win, int(round(tc)) + win + 1
        if a < 0 or b > n:
            continue
        x = d[r, a:b]
        w = np.clip(x, 0, None) if kind == "collection" else np.abs(x)
        w = np.where(np.abs(x) > 3 * sig[r], w, 0.0)
        if w.sum() <= 0:
            continue
        t = np.arange(a, b, dtype=float)
        m = (w * t).sum() / w.sum()
        amp[i] = w.sum()
        cen[i] = m - tc
        rms[i] = np.sqrt((w * (t - m) ** 2).sum() / w.sum())
    return amp, cen, rms


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("wires")
    ap.add_argument("rundir")
    ap.add_argument("lines")
    ap.add_argument("output")
    ap.add_argument("--anodes", default="0,2")
    ap.add_argument("--duv", type=float, default=2.1, help="U offset on anode 0 (ticks)")
    ap.add_argument("--offsets", default="",
                    help="per-anode induction offsets relative to collection, e.g. "
                         "'2:U=3.7,2:V=2.4' (default: --duv on anode 0's U)")
    ap.add_argument("--drift-speed", type=float, default=1.576, help="mm/us")
    ap.add_argument("--end-mm", type=float, default=150.0)
    ap.add_argument("--rms-k", type=float, default=5.0)
    ap.add_argument("--amp-hi", type=float, default=2.5)
    ap.add_argument("--amp-lo", type=float, default=0.3)
    ap.add_argument("--bend-tol", type=float, default=4.0)
    ap.add_argument("--margin-mm", type=float, default=25.0)
    ap.add_argument("--slope-tol", type=float, default=2.0, help="ticks per 100 mm")
    ap.add_argument("--slope-mm", type=float, default=40.0, help="half-width of the slope fit")
    ap.add_argument("--flag-planes", default="0:UV,2:UVW",
                    help="planes whose profiles may flag, per anode (the bad APA's W is too "
                         "weak, and is the plane under study)")
    ap.add_argument("--summary")
    ap.add_argument("--tex", help="write LaTeX macros here (with --tag)")
    ap.add_argument("--tag", default="tm")
    ap.add_argument("--stats-triggers", help="summarise (macros, printout) only these shots, "
                    "e.g. those with a usable beam fit")
    a = ap.parse_args()
    anodes = [int(x) for x in a.anodes.split(",")]
    flag_planes = {int(k): v for k, v in (x.split(":") for x in a.flag_planes.split(","))}
    offs = {(0, "U"): a.duv}
    for kv in filter(None, a.offsets.split(",")):
        an_p, v = kv.split("=")
        an_, P_ = an_p.split(":")
        offs[int(an_), P_] = float(v)
    store = wmod.load(a.wires)
    geo = {an: segments(store, an) for an in anodes}
    frames = RealFrames(a.rundir)
    vdt = a.drift_speed * SIM_TICK
    out, summ = {}, []
    for r in csv.DictReader(open(a.lines)):
        trig = int(r["trigger"])
        o = np.array([float(r[k]) for k in ("ox", "oy", "oz")])
        u = np.array([float(r[k]) for k in ("ux", "uy", "uz")])
        T0 = float(r["T0"])
        for an in anodes:
            d, sig, _ = frames.frame(trig, an)
            coll = "V" if an == 0 else "W"
            prof, iv = {}, []
            for ident, (segs, xp) in geo[an].items():
                P = PLANE_OF[ident]
                cr = crossings(segs, o, u)
                if len(cr) < 10:
                    continue
                chans = np.array(sorted(cr))
                s = np.array([min(cr[c]) for c in chans])
                tick = T0 + (o[0] + s * u[0] - xp) / vdt + offs.get((an, P), 0.0)
                rows = chans - 2560 * an
                kind = "collection" if P == coll else "induction"
                amp, cen, rms = profile(d, sig, rows, tick, kind, WIN[P])
                o_ = np.argsort(s)
                chans, s, tick, rows, amp, cen, rms = (v[o_] for v in (chans, s, tick, rows, amp, cen, rms))
                flag = np.zeros(len(s), int)
                ok = np.isfinite(rms)
                if ok.sum() >= 10 and P in flag_planes.get(an, "UVW"):
                    base = np.median(rms[ok])
                    spread = 1.4826 * np.median(np.abs(rms[ok] - base)) + 0.25
                    flag[ok & (rms > base + a.rms_k * spread)] |= OVERLAP
                    ramp = running(amp, 15)
                    flag[(amp > a.amp_hi * ramp) | (ok & (amp < a.amp_lo * ramp))] |= OVERLAP
                    if kind == "collection":
                        # departures from a robust straight line in (s, offset): a
                        # residual misplacement of the beam (e.g. extrapolated to
                        # another anode) is a line, a bend is not
                        k = ok.copy()
                        for _ in range(5):
                            if k.sum() < 10:
                                break
                            lin = np.polyfit(s[k], cen[k], 1)
                            res = cen - np.polyval(lin, s)
                            sc = 1.4826 * np.median(np.abs(res[k])) + 0.5
                            k = ok & (np.abs(res) < 3 * sc)
                        cen = cen - np.polyval(lin, s)
                        c = np.where(ok, cen, np.nan)
                        cs = np.array([np.nanmedian(c[max(0, i - 5):i + 6])
                                       if np.isfinite(c[max(0, i - 5):i + 6]).any() else np.nan
                                       for i in range(len(c))])
                        flag[np.isfinite(cs) & (np.abs(cs) > a.bend_tol)] |= BEND
                        # the steep part of a bend, where the offset passes through zero
                        g = np.isfinite(cs)
                        if g.sum() >= 10:
                            slope = np.full(len(s), np.nan)
                            for i in np.flatnonzero(g):
                                n_ = g & (np.abs(s - s[i]) <= a.slope_mm)
                                if n_.sum() >= 5:
                                    slope[i] = np.polyfit(s[n_], cs[n_], 1)[0] * 100.0
                            flag[np.isfinite(slope) & (np.abs(slope) > a.slope_tol)] |= BEND
                for i in np.flatnonzero(flag):
                    iv.append((s[i] - a.margin_mm, s[i] + a.margin_mm, int(flag[i])))
                prof[P] = dict(ch=chans, row=rows, s=s, tick=tick, amp=amp, cen=cen, rms=rms, flag=flag)
            if not prof:
                continue
            smin = min(p["s"].min() for p in prof.values())
            smax = max(p["s"].max() for p in prof.values())
            iv += [(smin - 1.0, smin + a.end_mm, END), (smax - a.end_mm, smax + 1.0, END)]
            out[f"causes_{trig}_{an}"] = np.array(iv, float).reshape(-1, 3)   # unmerged, for display
            iv = merge(iv)
            ivs = np.array(iv, float).reshape(-1, 3)
            for P, p in prof.items():
                m = np.zeros(len(p["s"]), bool)
                for s0, s1, _ in iv:
                    m |= (p["s"] >= s0) & (p["s"] <= s1)
                p["mask"] = m
                for k, v in p.items():
                    out[f"{k}_{trig}_{an}_{P}"] = v
            out[f"intervals_{trig}_{an}"] = ivs
            L = smax - smin
            row = dict(trigger=trig, anode=an, length_mm=round(L, 1))
            for bit, nm in ((OVERLAP, "overlap"), (BEND, "bend"), (END, "end")):
                row[f"{nm}_mm"] = round(sum(min(s1, smax) - max(s0, smin) for s0, s1, c in iv
                                            if int(c) & bit and s1 > smin and s0 < smax), 1)
            row["masked_frac"] = round(sum(min(s1, smax) - max(s0, smin) for s0, s1, _ in iv
                                           if s1 > smin and s0 < smax) / max(L, 1e-9), 3)
            pc = prof.get(coll)
            row["max_bend_ticks"] = (round(float(np.nanmax(np.abs(pc["cen"]))), 1)
                                     if pc is not None and np.isfinite(pc["cen"]).any() else "")
            summ.append(row)
    np.savez_compressed(a.output, **out)
    if a.summary:
        with open(a.summary, "w", newline="") as fp:
            w = csv.DictWriter(fp, fieldnames=list(summ[0]))
            w.writeheader()
            w.writerows(summ)
    keep = (set(int(x) for x in open(a.stats_triggers).read().split())
            if a.stats_triggers else None)
    stats = [x for x in summ if keep is None or x["trigger"] in keep]
    lines = [f"% generated by {Path(__file__).name}; do not edit"]
    for an in anodes:
        rr = [x for x in stats if x["anode"] == an]
        if rr:
            f = lambda k: np.array([x[k] for x in rr], float)
            A = "ABCD"[an]
            for nm, v in (("N", len(rr)), ("Frac", f"{100 * np.median(f('masked_frac')):.0f}"),
                          ("FracNinety", f"{100 * np.percentile(f('masked_frac'), 90):.0f}"),
                          ("Bend", int((f("bend_mm") > 0).sum())),
                          ("Overlap", int((f("overlap_mm") > 0).sum())),
                          ("Length", f"{np.median(f('length_mm')):.0f}")):
                lines.append(f"\\newcommand{{\\{a.tag}{A}{nm}}}{{{v}}}")
    if a.tex:
        Path(a.tex).write_text("\n".join(lines) + "\n")
    for an in anodes:
        rr = [x for x in stats if x["anode"] == an]
        if not rr:
            continue
        f = lambda k: np.array([x[k] for x in rr], float)
        print(f"anode {an}: {len(rr)} shots; track {np.median(f('length_mm')):.0f} mm (median); "
              f"masked fraction median {np.median(f('masked_frac')):.2f} (90% {np.percentile(f('masked_frac'), 90):.2f}); "
              f"shots with overlap {int((f('overlap_mm') > 0).sum())}, with a bend {int((f('bend_mm') > 0).sum())}")


if __name__ == "__main__":
    main()
