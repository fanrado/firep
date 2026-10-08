#!/usr/bin/env python3
"""Learner 2 with along-track time nuisances.

    learner2_tn.py DATA.npz WINDOWS.npz OUTDIR --tag TAG --columns COLS.json
                   --collection V [--balance] [--prior-weights P.json]
                   [--lams 0,0.01,...] [--hold-windows H.npz] [--lam-tol 0.01]
                   [--weights-in W.json] [--iters 4] [--weights-out W.json]

As learner2.py (a non-negative composition sum_c w_c S_c of basis field
responses, fitted to ADC by NNLS on Gram matrices), with one addition: the
measured track's drift time deviates from the straight fitted beam by a
tick or two along its length, and the bipolar induction signals are very
sensitive to that.  The deviation belongs to a position on the track, not
to a plane, so it is modelled as one smooth function tau(s) of the distance
s down the beam per shot, applied to every plane at each channel's s:

    y_c(t + tau(s_c)) = sum_k w_k S_kc(t) + noise

Plane-to-plane timing - field-response information - stays with the
composition.

Fit, alternating ITERS times (from the prior weights or zero):

1. model m = w . S per shot;
2. tau(s): per collection-plane channel (unipolar, clean), the lag within
   +-PAD ticks maximising the correlation of the padded data with the model
   (parabolic sub-tick refinement), for channels with a strong model signal;
   smoothed by a running median over +-SMOOTH channels in s;
3. every plane's data moved by tau(s_c) (Fourier, on the padded window);
4. w by NNLS (regularised toward the prior: chi^2 + lambda s |w - w0|^2).

The Gram matrices do not depend on tau, so only the correlations change.
With --weights-in, only tau is fitted (every composition scored gets its
own nuisances).  With --hold-windows, lambda is chosen as the largest
whose held-out chi^2 (with its own tau) is within LAM_TOL of the best.

Requires DATA.npz with padded windows (real_l2_data.py: ``pad``,
``e<ev>_p<plane>_xpad``, ``e<ev>_p<plane>_s``).  Writes the weights, a
figure (weights per bin; tau(s) for a few shots) and macros: per-plane
residual relative to the signal and the noise floor (each channel's noise
from the start of its window, which precedes any signal), lambda, bin
sums, and the rms of tau.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import nnls
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PLANES = "UVW"


def fshift1(x, s):
    """x(t + s) on the same samples (Fourier)."""
    n = len(x)
    k = np.fft.rfftfreq(n)
    return np.fft.irfft(np.fft.rfft(x) * np.exp(2j * np.pi * k * s), n)


def running_median(v, half):
    return np.array([np.median(v[max(0, i - half):i + half + 1]) for i in range(len(v))])


class Shots:
    """The data and basis of a set of shots, in memory."""

    def __init__(self, fd, C, windows_path, pad):
        win = np.load(windows_path)
        self.evs = sorted(int(k[1:].split("_")[0]) for k in win.files if k.endswith("_ch"))
        self.pad = pad
        self.S, self.xpad, self.lens, self.svals = {}, {}, {}, {}
        for ev in self.evs:
            ch, t0, t1 = win[f"e{ev}_ch"], win[f"e{ev}_t0"], win[f"e{ev}_t1"]
            pl = np.where(ch < 800, 0, np.where(ch < 1600, 1, 2))
            for ip in range(3):
                self.S[ev, ip] = np.stack([c[f"e{ev}_p{ip}"] for c in C]).astype(np.float32)
                self.lens[ev, ip] = (t1 - t0)[pl == ip]
                self.xpad[ev, ip] = fd[f"e{ev}_p{ip}_xpad"].astype(float)
                self.svals[ev, ip] = fd[f"e{ev}_p{ip}_s"]
        # noise per channel from the start of its window (PRE ticks before any
        # signal), for the residual a perfect model would leave
        self.noise_e = np.zeros(3)
        for ev in self.evs:
            for ip in range(3):
                L, a, ap = self.segments(ev, ip)
                xp = self.xpad[ev, ip]
                for l_, ap_ in zip(L, ap):
                    pre = xp[ap_ + pad:ap_ + pad + min(40, l_)]
                    sg = 1.4826 * np.median(np.abs(pre - np.median(pre)))
                    self.noise_e[ip] += l_ * sg * sg
        nc = len(C)
        self.G = np.zeros((3, nc, nc))
        for (ev, ip), S in self.S.items():
            self.G[ip] += S.astype(float) @ S.T.astype(float)

    def segments(self, ev, ip):
        """Offsets of each channel's window in the cropped and padded vectors."""
        L = self.lens[ev, ip]
        a = np.r_[0, np.cumsum(L)[:-1]]
        ap = np.r_[0, np.cumsum(L + 2 * self.pad)[:-1]]
        return L, a, ap

    def fit_tau(self, ev, w, coll, smooth):
        """tau(s) for one shot from the collection plane: (s sorted, tau smoothed)."""
        m = w @ self.S[ev, coll].astype(float)
        L, a, ap = self.segments(ev, coll)
        xp = self.xpad[ev, coll]
        P = self.pad
        e_all = np.array([np.sum(m[a_:a_ + l_] ** 2) for l_, a_ in zip(L, a)])
        if len(e_all) == 0 or e_all.max() <= 0:
            return np.array([0.0]), np.array([0.0])
        ss, tt = [], []
        for j, (l_, a_, ap_) in enumerate(zip(L, a, ap)):
            if e_all[j] < 0.05 * e_all.max():
                continue
            mm = m[a_:a_ + l_]
            seg = xp[ap_:ap_ + l_ + 2 * P]
            c = np.array([mm @ seg[P + k:P + k + l_] for k in range(-P, P + 1)])
            k = int(np.argmax(c))
            if 0 < k < 2 * P:
                den = c[k - 1] - 2 * c[k] + c[k + 1]
                d = 0.5 * (c[k - 1] - c[k + 1]) / den if den != 0 else 0.0
            else:
                d = 0.0
            ss.append(self.svals[ev, coll][j])
            tt.append(k - P + d)
        if len(ss) < 5:
            return np.array([0.0]), np.array([0.0])
        o = np.argsort(ss)
        return np.array(ss)[o], np.clip(running_median(np.array(tt)[o], smooth), -P + 1, P - 1)

    def shifted(self, ev, ip, s_tau, tau):
        """The cropped data of one plane, each channel moved by tau at its s."""
        L, a, ap = self.segments(ev, ip)
        xp = self.xpad[ev, ip]
        P = self.pad
        tv = np.interp(self.svals[ev, ip], s_tau, tau) if len(s_tau) > 1 else np.zeros(len(L))
        out = np.empty(int(L.sum()))
        for l_, a_, ap_, t_ in zip(L, a, ap, tv):
            seg = xp[ap_:ap_ + l_ + 2 * P]
            out[a_:a_ + l_] = (fshift1(seg, t_) if t_ else seg)[P:P + l_]
        return out

    def correlate(self, taus):
        """B (3, nc) and YY (3,) with the data moved by each shot's tau(s)."""
        nc = next(iter(self.S.values())).shape[0]
        B, YY = np.zeros((3, nc)), np.zeros(3)
        for ev in self.evs:
            s_tau, tau = taus[ev]
            for ip in range(3):
                v = self.shifted(ev, ip, s_tau, tau)
                B[ip] += self.S[ev, ip].astype(float) @ v
                YY[ip] += v @ v
        return B, YY


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("data")
    ap.add_argument("windows")
    ap.add_argument("outdir")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--columns", required=True)
    ap.add_argument("--collection", default="V", choices=list(PLANES))
    ap.add_argument("--balance", action="store_true")
    ap.add_argument("--prior-weights")
    ap.add_argument("--lams", default="0")
    ap.add_argument("--hold-windows")
    ap.add_argument("--lam-tol", type=float, default=0.01)
    ap.add_argument("--weights-in")
    ap.add_argument("--weights-out", required=True)
    ap.add_argument("--iters", type=int, default=4)
    ap.add_argument("--smooth", type=int, default=7, help="channels, running median of tau(s)")
    a = ap.parse_args()
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    cols = json.load(open(a.columns))
    C = [np.load(c["path"]) for c in cols]
    nc = len(cols)
    fd = np.load(a.data)
    pad = int(fd["pad"])
    coll = PLANES.index(a.collection)

    def weights_of(path):
        given = {(int(k), round(float(d), 4)): float(wv) for k, d, wv in json.load(open(path))}
        return np.array([given.get((c["bin"], round(float(c["offset"]), 4)), 0.0) for c in cols])

    fit = Shots(fd, C, a.windows, pad)
    w0 = weights_of(a.prior_weights) if a.prior_weights else np.zeros(nc)

    # plane weights from the unshifted data energies
    _, YY0 = fit.correlate({ev: (np.array([0.0]), np.array([0.0])) for ev in fit.evs})
    pw = (1.0 / (YY0 / len(fit.evs))) if a.balance else np.ones(3)
    Gt = (fit.G * pw[:, None, None]).sum(0)
    scale = np.trace(Gt) / nc

    def solve(B, lam):
        Gl = Gt + (lam * scale + 1e-10 * scale) * np.eye(nc)
        L = np.linalg.cholesky(Gl)
        bt = (B * pw[:, None]).sum(0)
        return nnls(L.T, np.linalg.solve(L, bt + lam * scale * w0), maxiter=5000)[0]

    def chi_rel(shots, w, taus):
        B, YY = shots.correlate(taus)
        per = np.array([YY[ip] - 2 * B[ip] @ w + w @ shots.G[ip] @ w for ip in range(3)])
        return float((per * pw).sum()), per / YY

    def taus_for(shots, w):
        if not np.any(w):
            w = w0 if np.any(w0) else np.ones(nc) / nc
        return {ev: shots.fit_tau(ev, w, coll, a.smooth) for ev in shots.evs}

    def fit_lam(lam):
        w = w0.copy() if np.any(w0) else None
        taus = {ev: (np.array([0.0]), np.array([0.0])) for ev in fit.evs}
        for it in range(a.iters):
            if w is not None:
                taus = taus_for(fit, w)
            B, _ = fit.correlate(taus)
            w = solve(B, lam)
        return w, taus_for(fit, w)

    lam_rows = []
    if a.weights_in:
        w = weights_of(a.weights_in)
        taus = taus_for(fit, w)
        lam = None
    else:
        lams = [float(x) for x in a.lams.split(",")]
        if a.hold_windows and len(lams) > 1:
            hold = Shots(fd, C, a.hold_windows, pad)
            for lam_ in lams:
                w_, _ = fit_lam(lam_)
                ch, relh = chi_rel(hold, w_, taus_for(hold, w_))
                lam_rows.append((lam_, ch, relh))
                print(f"  lambda {lam_:g}: held-out residual U {100*relh[0]:.3g}% V {100*relh[1]:.3g}%"
                      f" W {100*relh[2]:.3g}% (chi {ch:.5g})", flush=True)
            cbest = min(r[1] for r in lam_rows)
            lam = max(r[0] for r in lam_rows if r[1] <= (1 + a.lam_tol) * cbest)
        else:
            lam = lams[0]
        w, taus = fit_lam(lam)
    chi, rel = chi_rel(fit, w, taus)
    _, YYf = fit.correlate(taus)
    floor = fit.noise_e / YYf
    tau_rms = float(np.sqrt(np.mean(np.concatenate([t for _, t in taus.values()]) ** 2)))
    tau_spread = float(np.median([np.std(t) for _, t in taus.values()]))

    json.dump([[c["bin"], c["offset"], float(wi)] for c, wi in zip(cols, w)],
              open(a.weights_out, "w"), indent=1)

    bins = sorted({c["bin"] for c in cols})
    fig, ax = plt.subplots(1, len(bins) + 1, figsize=(3 * (len(bins) + 1), 3.2))
    for ib, k in enumerate(bins):
        sel = [i for i, c in enumerate(cols) if c["bin"] == k]
        ax[ib].bar([0.1 * k + cols[i]["offset"] for i in sel], w[sel], width=0.015)
        ax[ib].axvline(0.1 * k, color="k", lw=0.5, ls=":")
        ax[ib].set_title(f"bin {0.1 * k:.1f}p: sum {w[sel].sum():.3f}", fontsize=9)
        ax[ib].set_xlabel("start (pitch)", fontsize=8)
    for ev in fit.evs[:6]:
        s_, t_ = taus[ev]
        ax[-1].plot(s_, t_, lw=0.8)
    ax[-1].set(xlabel="s (mm)", ylabel=r"$\tau$ (ticks)",
               title=f"U {100*rel[0]:.2g}% V {100*rel[1]:.2g}% W {100*rel[2]:.2g}%")
    fig.tight_layout()
    fig.savefig(out / f"l2-{a.tag}.pdf")

    def pct(v):
        return f"{v:.0f}" if v >= 10 else f"{v:.2g}"

    lines = [f"% generated by {Path(__file__).name}; do not edit",
             f"\\newcommand{{\\{a.tag}Nshots}}{{{len(fit.evs)}}}",
             f"\\newcommand{{\\{a.tag}TauRms}}{{{tau_rms:.2f}}}",
             f"\\newcommand{{\\{a.tag}TauSpread}}{{{tau_spread:.2f}}}"]
    if lam is not None:
        lines.append(f"\\newcommand{{\\{a.tag}Lambda}}{{{lam:g}}}")
    for lam_, ch, relh in lam_rows:
        lines.append(f"% lambda {lam_:g}: held-out U {100*relh[0]:.3g}% V {100*relh[1]:.3g}% W {100*relh[2]:.3g}%")
    for ip in range(3):
        lines.append(f"\\newcommand{{\\{a.tag}Rel{PLANES[ip]}}}{{{pct(100 * rel[ip])}}}")
        lines.append(f"\\newcommand{{\\{a.tag}Floor{PLANES[ip]}}}{{{pct(100 * floor[ip])}}}")
    for k in bins:
        sel = [i for i, c in enumerate(cols) if c["bin"] == k]
        lines.append(f"\\newcommand{{\\{a.tag}Sum{'ABCDEF'[k]}}}{{{w[sel].sum():.3f}}}")
    (out / f"l2-{a.tag}.tex").write_text("\n".join(lines) + "\n")
    print(f"{a.tag}: lambda {lam}; residual/signal U {100*rel[0]:.3g}% V {100*rel[1]:.3g}% "
          f"W {100*rel[2]:.3g}% (noise floors {100*floor[0]:.2g}/{100*floor[1]:.2g}/{100*floor[2]:.2g}%); tau rms {tau_rms:.2f} ticks (per-shot spread {tau_spread:.2f})")
    for k in bins:
        sel = [i for i, c in enumerate(cols) if c["bin"] == k]
        print(f"  bin {0.1*k:.1f}p sum {w[sel].sum():.3f}: " +
              " ".join(f"{cols[i]['offset']:+.2f}:{w[i]:.3f}" for i in sel if w[i] > 1e-3))


if __name__ == "__main__":
    main()
