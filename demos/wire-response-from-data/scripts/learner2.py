#!/usr/bin/env python3
"""Learner 2: composition weights fitted to ADC by non-negative least squares.

    learner2.py DATA.npz WINDOWS.npz OUTDIR --tag TAG --columns COLS.json
                [--shift 6.5,8.5,0.25] [--noise 3.5] [--anode 0] [--weights-out W.json]

COLS.json lists the basis: [{"bin": K, "offset": D, "path": cropped.npz}, ...],
each the cropped analog WCT simulation (scaled to ADC) of one component field
response (component_fr.py).  The model is sum_c w_c S_c with w >= 0.  The data
(baseline-subtracted ADC) are moved by -dt ticks (profiled over --shift) to
firep's time origin, cropped with the same windows, and the fit solved from
per-plane Gram matrices G = S^T S and correlations b = S^T y:

    chi^2(w) = y.y - 2 b.w + w.G.w      (over all planes, / noise^2)

via NNLS on the Cholesky factor of G.  Reports per-plane residual relative to
the signal (y.y), the weights (per bin, by starting position), their sums (the
charge each bin carries) and writes the weights as [[bin, offset, w], ...].

Laser tracks cross every impact position alike, so they constrain the
track-averaged response much better than the individual bins: unregularised,
the weights can collapse onto a few components.  With --prior-weights and
--lams the fit minimises chi^2 + lambda s |w - w_prior|^2 (s the Gram
matrix's mean diagonal), and with --hold-windows lambda is chosen on
held-out shots: the largest whose held-out chi^2 is within LAM_TOL of the
best (the data barely prefer any composition, so the pull toward the
physical prior is kept wherever it costs nothing).

With --weights-in a given composition is evaluated instead of fitted (only
the shift is profiled): e.g. the learned weights on held-out shots, or the
prior's.  Data pre-cropped at a set of shifts (real_l2_data.py: keys
``shifts`` and ``s<j>_e<ev>_p<plane>``) are used as they are.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import nnls
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import l2_crop

PLANES = "UVW"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("data")
    ap.add_argument("windows")
    ap.add_argument("outdir")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--columns", required=True)
    ap.add_argument("--shift", default="6.5,8.5,0.25", help="data shift lo,hi,step [ticks]")
    ap.add_argument("--noise", type=float, default=3.5)
    ap.add_argument("--anode", type=int, default=0)
    ap.add_argument("--weights-out", required=True)
    ap.add_argument("--prior-weights", help="regularise toward these weights ([[bin, offset, w]...])")
    ap.add_argument("--lams", default="0", help="regularisation strengths (relative to the mean "
                    "diagonal of the Gram matrix); with --hold-windows the best on held-out shots is used")
    ap.add_argument("--hold-windows", help="windows of held-out shots, to choose the regularisation")
    ap.add_argument("--lam-tol", type=float, default=0.01,
                    help="choose the largest lambda whose held-out chi^2 is within this fraction "
                         "of the best")
    ap.add_argument("--weights-in", help="evaluate these weights ([[bin, offset, w], ...]) "
                    "instead of fitting (only the shift is profiled), e.g. on held-out shots")
    ap.add_argument("--balance", action="store_true",
                    help="divide each plane's chi^2 by its own signal energy, so the "
                         "small W signal counts as much as U and V")
    a = ap.parse_args()
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)

    cols = json.load(open(a.columns))
    C = [np.load(c["path"]) for c in cols]
    nc = len(cols)
    fd = np.load(a.data)
    precropped = "shifts" in fd.files
    if precropped:
        shifts = fd["shifts"]
    else:
        lo, hi, st = (float(x) for x in a.shift.split(","))
        shifts = np.arange(lo, hi + 1e-9, st)

    def accumulate(windows_path):
        """Gram matrices G (shift independent), correlations B and data energies YY."""
        win = np.load(windows_path)
        evs = sorted(int(k[1:].split("_")[0]) for k in win.files if k.endswith("_ch"))
        G = np.zeros((3, nc, nc))
        B = np.zeros((len(shifts), 3, nc))
        YY = np.zeros((len(shifts), 3))
        for ev in evs:
            S = [np.stack([c[f"e{ev}_p{ip}"].astype(float) for c in C]) for ip in range(3)]
            for ip in range(3):
                G[ip] += S[ip] @ S[ip].T
            if not precropped:
                rel, x = l2_crop.load(fd, a.anode, ev)
            for js, s_ in enumerate(shifts):
                if precropped:
                    parts = [fd[f"s{js}_e{ev}_p{ip}"] for ip in range(3)]
                else:
                    y = l2_crop.shift_ticks(x, -s_)
                    parts = l2_crop.crop_event(rel, y, win[f"e{ev}_ch"], win[f"e{ev}_t0"],
                                               win[f"e{ev}_t1"])
                for ip in range(3):
                    v = parts[ip].astype(float)
                    B[js, ip] += S[ip] @ v
                    YY[js, ip] += v @ v
        return G, B, YY, evs

    G, B, YY, evs = accumulate(a.windows)
    # plane weights: 1, or 1 / (signal energy) with --balance
    pw = (1.0 / YY.mean(0)) if a.balance else np.ones(3)
    Gt = (G * pw[:, None, None]).sum(0)
    scale = np.trace(Gt) / nc

    def weights_of(path):
        given = {(int(k), round(float(d), 4)): float(wv) for k, d, wv in json.load(open(path))}
        return np.array([given.get((c["bin"], round(float(c["offset"]), 4)), 0.0) for c in cols])

    def profile(Gp, Bp, YYp, solve):
        """Best shift: (chi, js, w) with w = solve(bt) or fixed."""
        best = None
        chis = []
        for js in range(len(shifts)):
            bt = (Bp[js] * pw[:, None]).sum(0)
            w = solve(bt)
            Gpt = (Gp * pw[:, None, None]).sum(0)
            chi = (YYp[js] * pw).sum() - 2 * bt @ w + w @ Gpt @ w
            chis.append(chi)
            if best is None or chi < best[0]:
                best = (chi, js, w)
        return best, chis

    def nnls_solver(lam, w0):
        # chi^2 + lam * scale * |w - w0|^2: G -> G + lam s I, b -> b + lam s w0
        Gl = Gt + (lam * scale + 1e-10 * scale) * np.eye(nc)
        L = np.linalg.cholesky(Gl)
        return lambda bt: nnls(L.T, np.linalg.solve(L, bt + lam * scale * w0), maxiter=5000)[0]

    lam_rows = []
    if a.weights_in:
        w_fix = weights_of(a.weights_in)
        (chi, js, w), chis = profile(G, B, YY, lambda bt: w_fix)
        lam = None
    else:
        w0 = weights_of(a.prior_weights) if a.prior_weights else np.zeros(nc)
        lams = [float(x) for x in a.lams.split(",")]
        if a.hold_windows and len(lams) > 1:
            Gh, Bh, YYh, _ = accumulate(a.hold_windows)
            for lam_ in lams:
                (c_, j_, w_), _ = profile(G, B, YY, nnls_solver(lam_, w0))
                (ch, jh, _), _ = profile(Gh, Bh, YYh, lambda bt, w_=w_: w_)
                relh = [(YYh[jh, ip] - 2 * Bh[jh, ip] @ w_ + w_ @ Gh[ip] @ w_) / YYh[jh, ip]
                        for ip in range(3)]
                lam_rows.append((lam_, ch, relh))
                print(f"  lambda {lam_:g}: held-out residual U {100*relh[0]:.3g}% V {100*relh[1]:.3g}%"
                      f" W {100*relh[2]:.3g}% (chi {ch:.5g})")
            # the data hardly tell compositions apart (laser tracks sample all impacts
            # alike): take the strongest pull toward the prior whose held-out chi^2 is
            # within LAM_TOL of the best
            cbest = min(r[1] for r in lam_rows)
            lam = max(r[0] for r in lam_rows if r[1] <= (1 + a.lam_tol) * cbest)
        else:
            lam = lams[0]
        (chi, js, w), chis = profile(G, B, YY, nnls_solver(lam, w0))
    per = np.array([YY[js, ip] - 2 * B[js, ip] @ w + w @ G[ip] @ w for ip in range(3)])
    rel = per / YY[js]
    noise2 = a.noise ** 2

    json.dump([[c["bin"], c["offset"], float(wi)] for c, wi in zip(cols, w)],
              open(a.weights_out, "w"), indent=1)

    bins = sorted({c["bin"] for c in cols})
    fig, ax = plt.subplots(1, len(bins) + 1, figsize=(3 * (len(bins) + 1), 3.2))
    for ib, k in enumerate(bins):
        sel = [i for i, c in enumerate(cols) if c["bin"] == k]
        x = [0.1 * k + cols[i]["offset"] for i in sel]
        ax[ib].bar(x, w[sel], width=0.015)
        ax[ib].axvline(0.1 * k, color="k", lw=0.5, ls=":")
        ax[ib].set_title(f"bin {0.1 * k:.1f}p: sum {w[sel].sum():.3f}", fontsize=9)
        ax[ib].set_xlabel("start (pitch)", fontsize=8)
    ax[-1].plot(shifts, (np.array(chis) - chi) / (1.0 if a.balance else noise2), "ko-")
    ax[-1].set(xlabel="data shift [ticks]", ylabel=r"$\Delta\chi^2$",
               title=f"U {100*rel[0]:.2g}% V {100*rel[1]:.2g}% W {100*rel[2]:.2g}%")
    fig.tight_layout()
    fig.savefig(out / f"l2-{a.tag}.pdf")

    def pct(v):
        return f"{v:.0f}" if v >= 10 else f"{v:.2g}"

    lines = [f"% generated by {Path(__file__).name}; do not edit",
             f"\\newcommand{{\\{a.tag}Nshots}}{{{len(evs)}}}",
             f"\\newcommand{{\\{a.tag}Ncols}}{{{nc}}}",
             f"\\newcommand{{\\{a.tag}Shift}}{{{shifts[js]:.2f}}}"]
    if lam is not None:
        lines.append(f"\\newcommand{{\\{a.tag}Lambda}}{{{lam:g}}}")
    for lam_, ch, relh in lam_rows:
        lines.append(f"% lambda {lam_:g}: held-out residual U {100*relh[0]:.3g}% V {100*relh[1]:.3g}% W {100*relh[2]:.3g}%")
    for ip in range(3):
        lines.append(f"\\newcommand{{\\{a.tag}Rel{PLANES[ip]}}}{{{pct(100 * rel[ip])}}}")
    for k in bins:
        sel = [i for i, c in enumerate(cols) if c["bin"] == k]
        lines.append(f"\\newcommand{{\\{a.tag}Sum{'ABCDEF'[k]}}}{{{w[sel].sum():.3f}}}")
    (out / f"l2-{a.tag}.tex").write_text("\n".join(lines) + "\n")
    print(f"{a.tag}: lambda {lam}; shift {shifts[js]:.2f} ticks; residual/signal U {100*rel[0]:.3g}% "
          f"V {100*rel[1]:.3g}% W {100*rel[2]:.3g}%; chi2 {chi/noise2:.4g}")
    for k in bins:
        sel = [i for i, c in enumerate(cols) if c["bin"] == k]
        print(f"  bin {0.1*k:.1f}p sum {w[sel].sum():.3f}: " +
              " ".join(f"{cols[i]['offset']:+.2f}:{w[i]:.3f}" for i in sel if w[i] > 1e-3))


if __name__ == "__main__":
    main()
