#!/usr/bin/env python3
"""Real laser shots prepared for learner 2: aligned, normalised, masked, windowed.

    real_l2_data.py RUNDIR TRIGGERS.txt PRIOR.npz MASK.npz OUTDIR --anode 0
                    [--pre 60] [--post 100] [--thr 0.5] [--gwin 15]

PRIOR.npz is the WCT simulation of the shots' fitted beams with the prior
field response (frame events 100, 101, ... in TRIGGERS order).  Per shot:

- the real frame (LMN-resampled to 500 ns, coherent noise subtracted;
  rawdata.RealFrames) is aligned to the prior (rawdata.Aligner: a delay
  found on the first shot plus the shot's own shift) and moved onto the
  simulation's time base, so data and any simulation of the same beams
  line up sample by sample;
- the laser's ionization varies along the track, which no field response
  describes; it is divided out.  On the collection plane (V on the bad APA,
  W elsewhere) each unmasked channel's collected signal (positive part)
  over the prior's, against the channel's distance s down the beam
  (track_mask.py), smoothed by a running median over +-GWIN channels, is
  the profile g(s); every channel of every plane is divided by g at its s.
  The overall scale stays the prior's.  Where g falls below GMIN of its
  median the track's charge is missing or unreliable (e.g. a shadowed or
  dead stretch), and those channels are masked instead of divided; a shot
  losing more than MAX_MASKED of its channels is skipped;
- windows (as l2_crop.py windows): channels where the prior exceeds THR
  ADC, from PRE ticks before to POST after; channels masked by
  track_mask.py (ends, overlaps, bends) are left out.

The data are stored cropped to the windows (as l2_crop.py crop), once per
time shift in SHIFTS (moved by -shift, as learner2.py does), so learner 2
can profile a residual common shift without the full frames.

For along-track time nuisances (learner2_tn.py) each plane's windows are
also stored unshifted with PAD ticks either side (``e<ev>_p<plane>_xpad``,
concatenated in window order) with each channel's distance down the beam
(``e<ev>_p<plane>_s``).

Writes OUTDIR/data.npz (``shifts``, ``s<j>_e<ev>_p<plane>``, ``pad`` and the
padded segments), windows.npz (all shots), windows-fit.npz (even shots) and windows-hold.npz (odd shots), and
profile.npz (g per shot).
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from rawdata import PLANES, RealFrames, Aligner, sim_frame, on_grid, fshift, SIM_TICK  # noqa: E402
from l2_crop import crop_event  # noqa: E402


def running_median(v, half):
    return np.array([np.median(v[max(0, i - half):i + half + 1]) for i in range(len(v))])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("rundir")
    ap.add_argument("triggers")
    ap.add_argument("prior")
    ap.add_argument("mask")
    ap.add_argument("outdir")
    ap.add_argument("--anode", type=int, default=0)
    ap.add_argument("--pre", type=int, default=60)
    ap.add_argument("--post", type=int, default=100)
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--gwin", type=int, default=15)
    ap.add_argument("--min-amp", type=float, default=0.2,
                    help="skip a shot whose amplitude (data over prior) after alignment is below this")
    ap.add_argument("--gmin", type=float, default=0.3,
                    help="mask channels where the profile is below this fraction of its median")
    ap.add_argument("--max-masked", type=float, default=0.5,
                    help="skip a shot losing more than this fraction of its windowed channels")
    ap.add_argument("--pad", type=int, default=8, help="ticks of padding kept around each window")
    ap.add_argument("--shifts", default="-2,2,0.5",
                    help="lo,hi,step [ticks]: the data are stored cropped at each of these shifts")
    a = ap.parse_args()
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    trigs = [int(x) for x in open(a.triggers).read().split()]
    frames = RealFrames(a.rundir)
    sf = np.load(a.prior)
    mk = np.load(a.mask)
    coll = "V" if a.anode == 0 else "W"
    al = Aligner(wide=800, local=80)
    lo_s, hi_s, st_s = (float(v) for v in a.shifts.split(","))
    shifts = np.arange(lo_s, hi_s + 1e-9, st_s)
    data, win, prof = {"shifts": shifts, "pad": np.array(a.pad)}, {}, {}
    nwin = {"fit": {}, "hold": {}}
    for i, trig in enumerate(trigs):
        ev = 100 + i
        x, _ = sim_frame(sf, a.anode, ev)
        d, sig, t0 = frames.frame(trig, a.anode)
        m_, delay = al.align(x, d, t0)
        amp = (d * m_).sum() / max((m_ * m_).sum(), 1e-30)
        if amp < a.min_amp:
            print(f"trigger {trig}: amplitude after alignment {amp:.3f}, misaligned or no beam, skipped")
            continue
        o = t0 / SIM_TICK - delay          # data sample j <-> simulation sample j + o
        y = on_grid(d, x.shape[1], -o)

        # the ionization profile g(s) from the collection plane
        key = lambda n, P: f"{n}_{trig}_{a.anode}_{P}"
        lo, hi = PLANES[coll]
        rows, s, msk = (mk[key(n, coll)] for n in ("row", "s", "mask"))
        ratio, sr = [], []
        for r, sv, m in zip(rows, s, msk):
            xm = np.clip(x[r], 0, None)
            if m or xm.sum() <= 0.05 * np.clip(x[lo:hi], 0, None).sum(1).max():
                continue
            ratio.append(np.clip(y[r], 0, None)[xm > 0.01 * xm.max()].sum() / xm[xm > 0.01 * xm.max()].sum())
            sr.append(sv)
        if len(ratio) < 20:
            print(f"trigger {trig}: too few clean collection channels ({len(ratio)}), skipped")
            continue
        o_ = np.argsort(sr)
        sr, ratio = np.array(sr)[o_], running_median(np.array(ratio)[o_], a.gwin)
        prof[f"s_{trig}"], prof[f"g_{trig}"] = sr, ratio
        masked = np.zeros(2560, bool)
        gmed = np.median(ratio)
        for P in PLANES:
            if key("row", P) not in mk:
                continue
            r_, s_, m_ = mk[key("row", P)], mk[key("s", P)], mk[key("mask", P)]
            gc = np.interp(s_, sr, ratio)
            low = gc < a.gmin * gmed          # charge missing there: mask, do not divide
            y[r_] /= np.where(low, 1.0, gc)[:, None]
            masked[r_[m_ | low]] = True
        act = np.abs(x) > a.thr
        rr = np.flatnonzero(act.any(1) & ~masked)
        if len(rr) < (1 - a.max_masked) * act.any(1).sum():
            print(f"trigger {trig}: {1 - len(rr) / act.any(1).sum():.0%} of channels masked, skipped")
            continue
        w0 = np.array([np.argmax(act[r]) for r in rr]) - a.pre
        w1 = np.array([x.shape[1] - np.argmax(act[r][::-1]) for r in rr]) + a.post
        part = {f"e{ev}_ch": rr, f"e{ev}_t0": np.clip(w0, 0, x.shape[1]),
                f"e{ev}_t1": np.clip(w1, 0, x.shape[1])}
        win.update(part)
        # the data cropped to the windows, moved by each profiled shift
        b0 = max(0, int(part[f"e{ev}_t0"].min()) - 32)
        b1 = min(x.shape[1], int(part[f"e{ev}_t1"].max()) + 32)
        rel = np.arange(2560)
        for js, sh in enumerate(shifts):
            yb = np.zeros_like(y)
            yb[:, b0:b1] = fshift(y[:, b0:b1], -sh)
            for ip, v in enumerate(crop_event(rel, yb, part[f"e{ev}_ch"], part[f"e{ev}_t0"],
                                              part[f"e{ev}_t1"])):
                data[f"s{js}_e{ev}_p{ip}"] = v
        # for along-track time nuisances (learner2_tn.py): each window's data with
        # PAD extra ticks either side (unshifted), and each channel's distance s
        # down the beam (track_mask.py; channels the beam does not cross take the
        # nearest crossed channel's s)
        P_ = a.pad
        ypad = np.zeros((y.shape[0], y.shape[1] + 2 * P_))
        ypad[:, P_:P_ + y.shape[1]] = y
        srow = {}
        for P in PLANES:
            if key("row", P) in mk:
                rk, sk = mk[key("row", P)], mk[key("s", P)]
                o2 = np.argsort(rk)
                srow[P] = (rk[o2], sk[o2])
        segs, svals = [[], [], []], [[], [], []]
        for c, a0, a1 in zip(part[f"e{ev}_ch"], part[f"e{ev}_t0"], part[f"e{ev}_t1"]):
            ip = 0 if c < 800 else 1 if c < 1600 else 2
            segs[ip].append(ypad[c, a0:a1 + 2 * P_])
            rk, sk = srow["UVW"[ip]]
            j = np.clip(np.searchsorted(rk, c), 1, len(rk) - 1)
            j = j if abs(rk[j] - c) < abs(rk[j - 1] - c) else j - 1
            svals[ip].append(sk[j])
        for ip in range(3):
            data[f"e{ev}_p{ip}_xpad"] = (np.concatenate(segs[ip]) if segs[ip] else np.zeros(0)).astype(np.float32)
            data[f"e{ev}_p{ip}_s"] = np.array(svals[ip], float)
        nwin["fit" if i % 2 == 0 else "hold"].update(part)
    np.savez(out / "data.npz", **data)
    np.savez_compressed(out / "windows.npz", **win)
    for k, v in nwin.items():
        np.savez_compressed(out / f"windows-{k}.npz", **v)
    np.savez_compressed(out / "profile.npz", **prof)
    nev = len([k for k in win if k.endswith("_ch")])
    print(f"anode {a.anode}: {nev} shots prepared ({len([k for k in nwin['fit'] if k.endswith('_ch')])} fit,"
          f" {len([k for k in nwin['hold'] if k.endswith('_ch')])} held out); "
          f"channels per shot in windows: median {np.median([len(win[k]) for k in win if k.endswith('_ch')]):.0f}")


if __name__ == "__main__":
    main()
