#!/usr/bin/env python3
"""Per-shot stability of a real laser run, shot selection, and the average.

    real_shots.py OUTDIR --tag TAG EXTRACTED.npz [EXTRACTED.npz ...]
                  [--anode 0] [--control 2] [--nsigma 4] [--recovery 30]

Inputs are files from ``daq_inspect.py extract`` (raw ADC, channels x ticks
in a window).  For every shot, after a per-channel baseline (median over the
window):

- target anode, per plane: channels hitting either ADC rail (0 or 16383);
- W of the target: summed positive and negative lobes over channels with
  signal (|x| > --thr), and the median tick of the W zero crossing between its
  lobes (arrival time);
- control anode: its collection plane's summed charge (intensity monitor) and
  saturated channels.

Shots whose W lobes, arrival tick or control charge lie more than --nsigma
robust standard deviations (1.4826 MAD) from the run median are rejected.

Real shots differ in time (the track's arrival jitters by ~10 us shot to
shot) and in intensity (tens of per cent), so the accepted shots are
*aligned and normalised* before averaging: each shot's time shift is found by
cross-correlating its target-W waveforms (W never saturates) with a reference
(the unaligned average, then the aligned one, twice), at 0.1-tick
resolution; its intensity is the rms of its target-W signal.  Each shot is
moved by its shift (FFT, fractional) and scaled to the median intensity.  A
sample counts only from shots in which it is not at a rail or within
--recovery ticks after one (cold electronics ring after saturating): the
average at that sample is over those shots, and ``valid_a<anode>`` is the
fraction of shots that contributed.  Weak shots thus fill in the peaks that
strong shots clip.

Writes OUTDIR/shots-TAG.csv (one row per shot), shots-TAG.pdf (metrics against
time), shots-TAG.tex (macros) and avg-TAG.npz with avg_a<anode>,
valid_a<anode> and satfrac_a<anode> = 1 - valid (channels x ticks), ticks,
triggers_used, shifts (ticks) and intensities of the used shots.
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


def rails(raw):
    return (raw <= 0) | (raw >= ADC_MAX)


def recovery_mask(sat, n):
    """Samples at a rail or within n ticks after one."""
    if n <= 0:
        return sat
    out = sat.copy()
    for k in range(1, n + 1):
        out[:, k:] |= sat[:, :-k]
    return out


def macro(name, value):
    return f"\\newcommand{{\\{name}}}{{{value}}}"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("outdir")
    ap.add_argument("files", nargs="+")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--anode", type=int, default=0)
    ap.add_argument("--control", type=int, default=2)
    ap.add_argument("--thr", type=float, default=50.0, help="ADC for 'has signal'")
    ap.add_argument("--nsigma", type=float, default=4.0)
    ap.add_argument("--recovery", type=int, default=30, help="ticks")
    a = ap.parse_args()
    if not a.tag.isalpha():
        raise ValueError("tag must be letters only")
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)

    shots = []          # (trigger, ts, file, key_target, key_control)
    for path in a.files:
        f = np.load(path)
        for trig, ts in zip(f["triggers"], f["timestamps"]):
            shots.append((int(trig), int(ts), path))
        ticks = f["ticks"]
    shots.sort()
    cache = {}

    def frames(path, trig):
        if path not in cache:
            cache.clear()
            cache[path] = np.load(path)
        f = cache[path]
        return (f[f"frame_a{a.anode}_{trig}"].astype(float),
                f[f"frame_a{a.control}_{trig}"].astype(float))

    rows = []
    for trig, ts, path in shots:
        rt, rc = frames(path, trig)
        bt = np.median(rt, axis=1, keepdims=True)
        bc = np.median(rc, axis=1, keepdims=True)
        xt, xc = rt - bt, rc - bc
        row = dict(trigger=trig, t_s=(ts - shots[0][1]) / CLOCK)
        for P, lo, hi in PLANES:
            row[f"sat_{P}"] = int(rails(rt[lo:hi]).any(1).sum())
        w = xt[1600:2560]
        act = np.abs(w).max(1) > a.thr
        row["w_pos"] = float(np.clip(w[act], 0, None).sum())
        row["w_neg"] = float(np.clip(w[act], None, 0).sum())
        # arrival: tick of the steepest positive-to-negative transition per channel
        if act.any():
            g = np.diff(w[act], axis=1)
            row["w_tick"] = float(np.median(np.argmin(g, axis=1))) + ticks[0]
        else:
            row["w_tick"] = np.nan
        cw = xc[1600:2560]                   # control's collection plane (W)
        row["c_charge"] = float(np.clip(cw, 0, None).sum())
        row["c_sat"] = int(rails(rc[1600:2560]).any(1).sum())
        rows.append(row)

    def robust(v):
        v = np.asarray(v, float)
        med = np.nanmedian(v)
        mad = 1.4826 * np.nanmedian(np.abs(v - med))
        return med, mad

    keep = np.ones(len(rows), bool)
    for k in ("w_pos", "w_neg", "w_tick", "c_charge"):
        v = np.array([r[k] for r in rows])
        med, mad = robust(v)
        if mad > 0:
            keep &= np.abs(v - med) <= a.nsigma * mad
    for r, k in zip(rows, keep):
        r["keep"] = int(k)

    # align and normalise the accepted shots, then average unsaturated samples
    used = [(trig, path) for (trig, ts, path), k in zip(shots, keep) if k]

    def baselined(raw):
        return raw - np.median(raw, axis=1, keepdims=True)

    def shift(x, sft):
        n = x.shape[1]
        k = np.fft.rfftfreq(n)
        return np.fft.irfft(np.fft.rfft(x, axis=1) * np.exp(-2j * np.pi * k * sft), n, axis=1)

    def w_of(trig, path):
        return baselined(frames(path, trig)[0])[1600:2560]

    ref = None
    for trig, path in used:
        w = w_of(trig, path)
        ref = w if ref is None else ref + w
    ref /= len(used)
    up = 10
    shifts = np.zeros(len(used))
    for _ in range(2):
        act = np.abs(ref).max(1) > a.thr
        R = np.fft.rfft(ref[act], axis=1)
        nt = ref.shape[1]
        new = None
        for i, (trig, path) in enumerate(used):
            w = w_of(trig, path)[act]
            c = np.fft.irfft(np.conj(np.fft.rfft(w, axis=1)) * R, nt * up, axis=1).sum(0)
            lag = int(np.argmax(c))
            if lag > nt * up // 2:
                lag -= nt * up
            shifts[i] = lag / up                      # move the shot by +lag to match ref
            ws = shift(w_of(trig, path), shifts[i])
            new = ws if new is None else new + ws
        ref = new / len(used)
    act = np.abs(ref).max(1) > a.thr
    inten = np.array([np.sqrt((shift(w_of(t, p), s_)[act] ** 2).mean())
                      for (t, p), s_ in zip(used, shifts)])
    scale = np.median(inten) / inten

    acc = {an: 0.0 for an in (a.anode, a.control)}
    cnt = {an: 0.0 for an in (a.anode, a.control)}
    for (trig, path), s_, g in zip(used, shifts, scale):
        for an, raw in zip((a.anode, a.control), frames(path, trig)):
            x = shift(baselined(raw), s_) * g
            bad = np.roll(recovery_mask(rails(raw), a.recovery), int(round(s_)), axis=1)
            ok = (~bad).astype(np.float32)
            acc[an] = acc[an] + x * ok
            cnt[an] = cnt[an] + ok
    nk = len(used)
    np.savez_compressed(out / f"avg-{a.tag}.npz", ticks=ticks,
                        triggers_used=np.array([t for t, _ in used]), shifts=shifts,
                        intensities=inten,
                        **{f"avg_a{an}": (acc[an] / np.maximum(cnt[an], 1)).astype(np.float32)
                           for an in acc},
                        **{f"valid_a{an}": (cnt[an] / nk).astype(np.float32) for an in cnt},
                        **{f"satfrac_a{an}": (1 - cnt[an] / nk).astype(np.float32) for an in cnt})

    with open(out / f"shots-{a.tag}.csv", "w", newline="") as fp:
        wr = csv.DictWriter(fp, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

    t = np.array([r["t_s"] for r in rows])
    fig, ax = plt.subplots(2, 3, figsize=(14, 7))
    for axx, (k, lab) in zip(ax.flat, [("w_pos", "W positive lobes [ADC sum]"),
                                       ("w_neg", "W negative lobes [ADC sum]"),
                                       ("w_tick", "W arrival tick"),
                                       ("c_charge", f"anode {a.control} W charge [ADC sum]"),
                                       ("sat_V", f"anode {a.anode} V saturated channels"),
                                       ("sat_U", f"anode {a.anode} U saturated channels")]):
        v = np.array([r[k] for r in rows], float)
        axx.plot(t[keep], v[keep], ".", ms=3)
        axx.plot(t[~keep], v[~keep], "rx", ms=5)
        axx.set(xlabel="seconds since first shot", title=lab)
    fig.suptitle(f"{a.tag}: {len(rows)} shots, {nk} kept", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / f"shots-{a.tag}.pdf")

    def rel(k):
        med, mad = robust([r[k] for r, kk in zip(rows, keep) if kk])
        return med, mad
    wp, wps = rel("w_pos")
    wn, wns = rel("w_neg")
    tk, tks = rel("w_tick")
    cc, ccs = rel("c_charge")
    lines = [f"% generated by {Path(__file__).name}; do not edit",
             macro(f"{a.tag}Nshots", len(rows)), macro(f"{a.tag}Nkept", nk),
             macro(f"{a.tag}Duration", f"{t[-1]:.0f}"),
             macro(f"{a.tag}WposSpread", f"{100 * wps / abs(wp):.1f}"),
             macro(f"{a.tag}WnegSpread", f"{100 * wns / abs(wn):.1f}"),
             macro(f"{a.tag}TickSpread", f"{tks:.2f}"),
             macro(f"{a.tag}CtrlSpread", f"{100 * ccs / abs(cc):.1f}"),
             macro(f"{a.tag}SatV", f"{np.median([r['sat_V'] for r in rows]):.0f}"),
             macro(f"{a.tag}SatU", f"{np.median([r['sat_U'] for r in rows]):.0f}"),
             macro(f"{a.tag}SatW", f"{np.median([r['sat_W'] for r in rows]):.0f}"),
             macro(f"{a.tag}ShiftRms", f"{shifts.std():.1f}"),
             macro(f"{a.tag}IntenSpread", f"{100 * inten.std() / inten.mean():.0f}")]
    (out / f"shots-{a.tag}.tex").write_text("\n".join(lines) + "\n")
    print(f"{a.tag}: {len(rows)} shots over {t[-1]:.1f} s, kept {nk}")
    print(f"  W lobes +{wp:.3g} (spread {100*wps/abs(wp):.1f}%), {wn:.3g} (spread {100*wns/abs(wn):.1f}%)")
    print(f"  W arrival tick {tk:.2f} +- {tks:.2f}; control charge spread {100*ccs/abs(cc):.1f}%")
    print(f"  alignment shifts: rms {shifts.std():.2f} ticks (range {shifts.min():.1f} to {shifts.max():.1f});"
          f" W intensity spread {100 * inten.std() / inten.mean():.0f}%")
    print("  median saturated channels: U %.0f V %.0f W %.0f; control W %.0f" % tuple(
        np.median([r[k] for r in rows]) for k in ("sat_U", "sat_V", "sat_W", "c_sat")))


if __name__ == "__main__":
    main()
