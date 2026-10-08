#!/usr/bin/env python3
"""Fit each laser shot's beam to its measured hit times on the target anode.

    track_fit.py WIRES RUNDIR TRIGGERS.txt LASER.csv OUT.csv [--anode 0]
                 [--drift-speed 1.576] [--png OUT.png]

The laser CSV gives a port and a direction per shot, but the real beam's
direction differs slightly, and the drift time profile along the track
differs from the straight-line simulation.  So each shot's beam is fitted
(on frames resampled from 512 ns to 500 ns, so all ticks here are 500 ns):

- model: a straight line from the shot's port (fixed) with free direction
  (azimuth, dip), a time origin T0, and a U-minus-V time offset (diagnostic:
  inter-plane timing is field-response information, so it is fitted rather
  than assumed);
- prediction per channel of the anode's cathode-facing face: the point where
  the line, projected on the wire plane (y, z), crosses that channel's wire
  segment(s) (from the WCT wires file); its drift distance to the plane gives
  a tick T0 + (x - x_plane) / v / tick (+ the U offset for U);
- hits from the data: V (collection) - the tick of the peak; U (induction) -
  the zero crossing between its positive and negative lobes; within a
  corridor around the prediction (first the CSV beam, then the fitted one),
  above 8 sigma;
- robust least squares (soft L1) on V alone (direction and T0), twice: a
  wide corridor, then +-20 ticks; V's unipolar collection peaks are clean,
  while U's bipolar hits are easily captured by nearby cosmic rays;
- V alone fixes only the coordinate across V's wires, so U is added: U hits
  are searched within +-U_WINDOW ticks of the V-fitted beam, the U-minus-V
  offset starts at the *mode* of their residuals (the beam's hits pile up,
  cosmic rays scatter), U hits within 15 ticks of it are kept, and direction,
  T0 and the offset are fitted jointly on V and U; U hits are re-collected
  within +-20 ticks of the joint fit and the fit repeated.  The offset is a
  field-response observable (how each plane's response places its hit), to
  be compared with the same fit on simulation.  The free offset can trade
  against the beam's position along the V wires, so the offset is better
  fixed (--duv) to the value the same fit finds on simulation (its hits are
  placed by the field response, not by the electronics), letting U fix that
  coordinate.

Writes OUT.csv: trigger, fitted origin and direction (WCT mm, unit vector),
T0, U-V offset, number of U and V hits, robust residual rms (ticks), and the
CSV direction for comparison.  With --png, one example shot's hits and fit.
"""
import argparse
import csv
import glob
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

import laser
import wires as wmod
from rawdata import RealFrames, SIM_TICK


def segments(store, anode):
    """Per plane of the cathode-facing face: list of (channel, tail_yz, head_yz), x."""
    pts = np.array([[p["Point"][k] for k in "xyz"] for p in store["points"]])
    face = wmod.active_face(store, anode)
    an = next(x["Anode"] for x in store["anodes"] if x["Anode"]["ident"] == anode)
    out = {}
    for fi in an["faces"]:
        for pi in store["faces"][fi]["Face"]["planes"]:
            pl = store["planes"][pi]["Plane"]
            if pl["ident"] not in [p["ident"] for p in face]:
                continue
            xs = []
            segs = []
            for wi in pl["wires"]:
                w = store["wires"][wi]["Wire"]
                t, h = pts[w["tail"]], pts[w["head"]]
                xs.append(t[0])
                segs.append((w["channel"], t[1:], h[1:]))
            x = float(np.mean(xs))
            # keep only the face nearest the cathode (x = 0)
            if pl["ident"] not in out or abs(x) < abs(out[pl["ident"]][1]):
                out[pl["ident"]] = (segs, x)
    return out


def crossings(segs, o, u):
    """For each channel: s along the line where its projection crosses a segment."""
    res = {}
    for ch, t, h in segs:
        # o_yz + s u_yz = t + lam (h - t)
        A = np.array([[u[1], -(h[0] - t[0])], [u[2], -(h[1] - t[1])]])
        b = np.array([t[0] - o[1], t[1] - o[2]])
        det = np.linalg.det(A)
        if abs(det) < 1e-12:
            continue
        s, lam = np.linalg.solve(A, b)
        if 0.0 <= lam <= 1.0 and s > 0:
            res.setdefault(ch, []).append(s)
    return res


def direction(az, dip):
    """Unit vector from azimuth (from +z toward +x) and dip (below horizontal), radians."""
    return np.array([np.cos(dip) * np.sin(az), -np.sin(dip), np.cos(dip) * np.cos(az)])


def hits(d, sig, k0, chans, pred_tick, half, kind):
    """Measured hit ticks for channels (absolute ticks), or nan."""
    out = np.full(len(chans), np.nan)
    for i, (c, tp) in enumerate(zip(chans, pred_tick)):
        a = int(max(0, tp - k0 - half))
        b = int(min(d.shape[1], tp - k0 + half + 1))
        if b - a < 5:
            continue
        x = d[c, a:b]
        if kind == "peak":
            j = int(np.argmax(x))
            if x[j] > 8 * sig[c]:
                out[i] = k0 + a + j
        else:  # bipolar: zero crossing between the max and the following min
            jp = int(np.argmax(x))
            if x[jp] < 8 * sig[c]:
                continue
            rest = x[jp:]
            jm = jp + int(np.argmin(rest))
            if -x[jm] < 4 * sig[c]:
                continue
            seg = x[jp:jm + 1]
            z = np.flatnonzero((seg[:-1] > 0) & (seg[1:] <= 0))
            if len(z):
                k = z[0]
                frac = seg[k] / (seg[k] - seg[k + 1])
                out[i] = k0 + a + jp + k + frac
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("wires")
    ap.add_argument("rundir")
    ap.add_argument("triggers")
    ap.add_argument("laser")
    ap.add_argument("output")
    ap.add_argument("--anode", type=int, default=0)
    ap.add_argument("--drift-speed", type=float, default=1.576, help="mm/us")
    ap.add_argument("--png")
    ap.add_argument("--u-window", type=int, default=40, help="ticks")
    ap.add_argument("--duv", type=float, default=None,
                    help="fix the U-minus-V offset (ticks), e.g. as fitted on simulation, "
                         "instead of fitting it per shot")
    ap.add_argument("--lines", help="take each shot's port and starting direction from this "
                    "track_fit CSV instead of LASER.csv (e.g. the true beams of a simulation)")
    ap.add_argument("--collection", default="V", help="the collection plane (V on the bad APA, "
                    "W on a nominal one)")
    ap.add_argument("--induction", default="U", help="induction planes used, comma separated")
    ap.add_argument("--offsets", help="fixed hit offsets of the induction planes relative to the "
                    "collection plane, e.g. U=2.1 or U=1.0,V=3.0 (ticks)")
    ap.add_argument("--free-port", action="store_true",
                    help="fit the port's offset across the beam too (the CSV port may be off)")
    a = ap.parse_args()

    store = wmod.load(a.wires)
    segs = segments(store, a.anode)
    plane_of = {0: "U", 1: "V", 2: "W"}
    byname = {plane_of[k]: v for k, v in segs.items()}
    COL = byname[a.collection]
    IND = [(P, byname[P]) for P in a.induction.split(",")]
    OFFS = dict((kv.split("=")[0], float(kv.split("=")[1])) for kv in a.offsets.split(",")) \
        if a.offsets else {}
    if a.duv is not None:
        OFFS.setdefault(IND[0][0], a.duv)
    U, V = IND[0][1], COL                                   # for the example figure
    c = laser.read_csv(a.laser)
    lines = None
    if a.lines:
        lines = {int(r["trigger"]): (np.array([float(r[k]) for k in ("ox", "oy", "oz")]),
                                     np.array([float(r[k]) for k in ("ux", "uy", "uz")]))
                 for r in csv.DictReader(open(a.lines))}
    trigs = [int(x) for x in open(a.triggers).read().split()]
    frames = RealFrames(a.rundir)
    vdt = a.drift_speed * SIM_TICK                          # mm per tick
    rows, example = [], None
    for trig in trigs:
        # 500 ns grid (LMN-resampled, as in production); ticks count from the
        # frame's first sample, and T0 absorbs the frame's absolute time
        d, sig, _ = frames.frame(trig, a.anode)
        k0 = 0
        if lines is not None:
            if trig not in lines:
                continue
            o, u0 = lines[trig]
        else:
            o = c["origin"][trig - 1]
            u0 = c["direction"][trig - 1]
        az0 = np.arctan2(u0[0], u0[2])
        dip0 = np.arcsin(-u0[1])

        def port(par):
            """The port moved by par[3] across the beam: along u x (1,0,0), which has no
            drift (x) component.  The other port coordinates are not identifiable: a move
            along the beam's (y,z) projection is a slide along the beam plus an x shift,
            which T0 absorbs."""
            u = direction(par[0], par[1])
            e = np.cross(u, [1.0, 0.0, 0.0])
            return o + par[3] * e / np.linalg.norm(e)

        def predict(par, plane):
            u = direction(par[0], par[1])
            oo = port(par)
            segs_p, xp = plane
            cr = crossings(segs_p, oo, u)
            chans = np.array(sorted(cr))
            if not len(chans):
                return chans, np.array([])
            s = np.array([min(cr[ch]) for ch in chans])
            x = oo[0] + s * u[0]
            return chans - 2560 * a.anode, par[2] + (x - xp) / vdt     # rows of the anode frame

        # par: az, dip, T0, port offset, then one hit offset per induction plane
        nI = len(IND)
        par = np.r_[az0, dip0, 0.0, 0.0, np.zeros(nI)]
        # initial T0: align the CSV beam's predicted collection ticks with the data's peaks
        chV, tV = predict(par, COL)
        if len(chV) < 20:
            continue
        best = None
        for T0 in np.arange(-4000, 4000, 4.0):
            tt = tV + T0 - k0
            ok = (tt >= 0) & (tt < d.shape[1])
            if ok.sum() < 20:
                continue
            v = d[chV[ok], tt[ok].astype(int)].sum()
            if best is None or v > best[0]:
                best = (v, T0)
        if best is None:
            continue
        par[2] = best[1]

        for half in (60, 20):
            chV, tV = predict(par, COL)
            hV = hits(d, sig, k0, chV, tV, half, "peak")
            mV = ~np.isnan(hV)
            if mV.sum() < 20:
                break
            selV, yV = chV[mV], hV[mV]

            def resid(q3):
                q = par.copy()
                q[:3] = q3
                q[3] = 0.0
                cV, pV = predict(q, COL)
                mapV = dict(zip(cV, pV))
                r = np.array([yv - mapV.get(ch, np.nan) for ch, yv in zip(selV, yV)])
                return np.where(np.isnan(r), 50.0, r)

            fit = least_squares(resid, par[:3], loss="soft_l1", f_scale=2.0,
                                x_scale=[0.01, 0.01, 10.0])
            par[:3] = fit.x
        if mV.sum() < 20:
            continue
        # add the induction planes: each offset starts at the mode of its residuals
        # around the collection-fitted beam, then joint fits
        sel = {}
        for j, (P, plane) in enumerate(IND):
            chI, tI = predict(par, plane)
            hI = hits(d, sig, k0, chI, tI, a.u_window, "bipolar")
            mI = ~np.isnan(hI)
            if mI.sum() < 10:
                sel[P] = (chI[:0], hI[:0])
                continue
            rI = hI[mI] - tI[mI]
            hist, edges = np.histogram(rI, bins=np.arange(-a.u_window, a.u_window + 4, 4))
            k = int(np.argmax(hist))
            par[4 + j] = 0.5 * (edges[k] + edges[k + 1])
            keep = np.abs(rI - par[4 + j]) < 15
            sel[P] = (chI[mI][keep], hI[mI][keep])

        def residj(q):
            cV, pV = predict(q, COL)
            mV_ = dict(zip(cV, pV))
            rr = [np.array([yv - mV_.get(ch, np.nan) for ch, yv in zip(selV, yV)])]
            for j, (P, plane) in enumerate(IND):
                cI, pI = predict(q, plane)
                mI_ = dict(zip(cI, pI))
                ch_, y_ = sel[P]
                rr.append(np.array([yi - mI_.get(ch, np.nan) - q[4 + j] for ch, yi in zip(ch_, y_)]))
            r = np.concatenate(rr)
            return np.where(np.isnan(r), 50.0, r)

        have = [j for j, (P, _) in enumerate(IND) if len(sel[P][0]) >= 10]
        scale = np.r_[0.01, 0.01, 10.0, 20.0, 5.0 * np.ones(nI)]
        # stages: the offsets free first (from their modes); then, with fixed
        # offsets, those fixed and the port (with --free-port) taking up the
        # disagreement between planes
        fixed = {j: OFFS[P] for j, (P, _) in enumerate(IND) if P in OFFS}
        stages = [[0, 1, 2] + [4 + j for j in have] + ([3] if a.free_port else [])]
        if fixed:
            stages += [[0, 1, 2] + [4 + j for j in have if j not in fixed]
                       + ([3] if a.free_port else [])] * 2
        if have:
            for st, free in enumerate(stages):
                if st > 0:
                    for j, v in fixed.items():
                        par[4 + j] = v
                free = np.array(free)

                def rj(qf, free=free):
                    q = par.copy()
                    q[free] = qf
                    return residj(q)

                fit = least_squares(rj, par[free], loss="soft_l1", f_scale=2.0, x_scale=scale[free])
                par[free] = fit.x
                for j, (P, plane) in enumerate(IND):
                    cI2, tI2 = predict(par, plane)
                    hI2 = hits(d, sig, k0, cI2, tI2 + par[4 + j], 20, "bipolar")
                    m2 = ~np.isnan(hI2)
                    if m2.sum() >= 10:
                        sel[P] = (cI2[m2], hI2[m2])
                fit = least_squares(rj, par[free], loss="soft_l1", f_scale=2.0, x_scale=scale[free])
                par[free] = fit.x
        rall = residj(par)
        spreads, nI_hits, off = {}, {}, 0
        off = len(selV)
        for j, (P, _) in enumerate(IND):
            n_ = len(sel[P][0])
            nI_hits[P] = n_
            spreads[P] = float(1.4826 * np.median(np.abs(rall[off:off + n_]))) if n_ >= 10 else float("nan")
            if j not in have:
                par[4 + j] = float("nan")
            off += n_
        cVf, pVf = predict(par, COL)
        mapVf = dict(zip(cVf, pVf))
        r = np.array([yv - mapVf.get(ch, np.nan) for ch, yv in zip(selV, yV)])
        r = np.where(np.isnan(r), 50.0, r)
        u = direction(par[0], par[1])
        op = port(par)
        P0 = IND[0][0]
        row = dict(trigger=trig, ox=op[0], oy=op[1], oz=op[2],
                   ux=u[0], uy=u[1], uz=u[2], port_shift=par[3], T0=par[2],
                   # compatibility with the anode-0 layout: the first induction plane
                   dUV=par[4], dUV_spread=spreads[P0], nV=int(mV.sum()), nU=nI_hits[P0],
                   rms=float(1.4826 * np.median(np.abs(r))),
                   dang_mrad=float(1e3 * np.arccos(np.clip(u @ u0, -1, 1))),
                   csv_ux=u0[0], csv_uy=u0[1], csv_uz=u0[2])
        for j, (P, _) in enumerate(IND):
            row[f"off_{P}"] = par[4 + j]
            row[f"n_{P}"] = nI_hits[P]
            row[f"spread_{P}"] = spreads[P]
        rows.append(row)
        if example is None:
            selU, yU = sel[P0]
            example = (trig, d, k0, selV, yV, selU, yU, par, predict)

    with open(a.output, "w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    rms = np.array([r["rms"] for r in rows])
    dang = np.array([r["dang_mrad"] for r in rows])
    offs = []
    for P, _ in IND:
        v = np.array([r[f"off_{P}"] for r in rows if np.isfinite(r[f"off_{P}"])])
        if len(v):
            offs.append(f"{P}-{a.collection} offset median {np.median(v):.2f} ticks (robust spread "
                        f"{1.4826 * np.median(np.abs(v - np.median(v))):.2f}; {len(v)} shots)")
    print(f"fitted {len(rows)} of {len(trigs)} shots; residual rms median {np.median(rms):.2f} ticks; "
          f"direction change from CSV median {np.median(dang):.1f} mrad (90% {np.percentile(dang, 90):.1f}); "
          + "; ".join(offs))

    if a.png and example:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        trig, d, k0, selV, yV, selU, yU, par, predict = example
        fig, ax = plt.subplots(1, 2, figsize=(14, 5))
        rng = {"U": (0, 800), "V": (800, 1600), "W": (1600, 2560)}
        P0 = IND[0][0]
        for axx, sel, y, pl, nm in ((ax[0], selU, yU, U, P0), (ax[1], selV, yV, V, a.collection)):
            lo, hi = rng[nm]
            v = np.percentile(np.abs(d[lo:hi]), 99.5)
            axx.imshow(d[lo:hi].T, aspect="auto", origin="lower", cmap="RdBu_r", vmin=-v, vmax=v,
                       extent=[lo, hi, k0, k0 + d.shape[1]])
            axx.plot(sel, y, "k.", ms=3, label="measured hits")
            ch, t = predict(par, pl)
            off = par[4] if (nm == P0 and np.isfinite(par[4])) else 0.0
            axx.plot(ch, t + off, "g.", ms=1, label="fitted beam")
            axx.set(xlabel="channel", ylabel="tick", title=f"trigger {trig}: {nm}")
            axx.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(a.png, dpi=70)


if __name__ == "__main__":
    main()
