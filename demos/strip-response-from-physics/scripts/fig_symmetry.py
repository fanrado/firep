#!/usr/bin/env python3
"""Figures and macros of the weighting-cell study (symmetry.py output).

    fig_symmetry.py SYM.npz FIGDIR

Writes FIGDIR/sym-potential.pdf, sym-response.pdf, sym-offset.pdf and
symmetry.tex.  The largest cell is the reference.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from style import plt, SERIES, INK, MUTED, macro, sig

PW = 5.1
TICK = 0.1
NUM = {0: "Zero", 5: "Five", 8: "Eight", 10: "Ten", 20: "Twenty", 100: "Hundred"}
WORD = {21: "TwentyOne", 42: "FortyTwo", 84: "EightyFour", 168: "OneSixtyEight"}


def shaped(cur, tau=2.0):
    t = np.arange(0, 10 * tau, TICK)
    k = (t / tau) ** 2 * np.exp(-t / tau)
    k /= k.sum()
    return np.apply_along_axis(lambda c: np.convolve(c, k)[: len(c)], -1, cur)


def averaged(Q, k, kmax=10):
    """Impact-averaged current on strip offset k over a full pitch: offsets +k
    and -k over the half-pitch impacts (trapezoid weights)."""
    cur = np.diff(Q, axis=-1) / TICK
    w = np.ones(Q.shape[1])
    w[[0, -1]] = 0.5
    w /= w.sum()
    return 0.5 * (np.tensordot(w, cur[kmax + k], (0, 0)) + np.tensordot(w, cur[kmax - k], (0, 0)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sym")
    ap.add_argument("figdir")
    a = ap.parse_args()
    z = np.load(a.sym)
    out = Path(a.figdir)
    Ns = sorted(int(k[4:]) for k in z.files if k.startswith("prof") and k[4:].isdigit())
    ref = Ns[-1]
    h = 0.0025

    def xs_of(N):
        """Each window's own x (pitches); older files kept only one."""
        if f"x{N}" in z.files:
            return z[f"x{N}"] / PW
        L = z[f"prof{N}"].shape[1]
        return h * (np.arange(L) - L // 2) / PW

    x = xs_of(ref)

    def prof(N, iy):
        return np.interp(x, xs_of(N), z[f"prof{N}"][iy])
    H = list(z["heights"])
    L = []
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.0), sharex=True)
    for col, y in enumerate((20.0, 100.0)):
        iy = H.index(y)
        for i, N in enumerate(Ns):
            axs[0, col].semilogy(x, np.abs(prof(N, iy)), color=SERIES[i], label=f"{N} strips")
            if N != ref:
                d = np.abs(prof(N, iy) - prof(ref, iy))
                axs[1, col].semilogy(x, d, color=SERIES[i], label=f"{N} strips")
                for kk in (5, 10):
                    j = int(np.argmin(np.abs(x - kk)))
                    L.append(macro(f"sy{WORD[N]}Y{NUM[int(y)]}K{NUM[kk]}", sig(100 * d[j] / abs(prof(ref, iy)[j]), 2)))
        axs[0, col].set_title(f"$y$ = {y:g} mm", fontsize=9, color=INK)
        axs[1, col].set_xlabel("$x$ across W [pitches]")
    axs[0, 0].set_ylabel("$|\\phi_W|$")
    axs[1, 0].set_ylabel(f"$|\\phi_N - \\phi_{{{ref}}}|$")
    axs[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "sym-potential.pdf")

    # responses: N = smallest against the reference
    t = z["time"]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6))
    s_ref = shaped(np.stack([averaged(z[f"Q{ref}"], k) for k in range(11)]))
    for i, N in enumerate(Ns[:-1]):
        s = shaped(np.stack([averaged(z[f"Q{N}"], k) for k in range(11)]))
        rel = [np.abs(s[k] - s_ref[k]).max() / np.abs(s_ref[k]).max() for k in range(11)]
        axs[2].semilogy(range(11), [100 * r for r in rel], "o-", color=SERIES[i], ms=3, label=f"{N} strips")
        for k in (0, 5, 8, 10):
            L.append(macro(f"syResp{WORD[N]}K{NUM[k]}", sig(100 * rel[k], 2)))
        if i == 0:
            for ax, k in zip(axs[:2], (5, 10)):
                ax.plot(t[: s.shape[1]], s_ref[k], color=SERIES[len(Ns) - 1], label=f"{ref} strips")
                ax.plot(t[: s.shape[1]], s[k], color=SERIES[0], ls="--", label=f"{N} strips")
                ax.set_title(f"strip $\\pm${k}, shaped", fontsize=8.5, color=INK)
                ax.set_xlabel("time [$\\mu$s]")
            axs[0].set_ylabel("current [e/$\\mu$s]")
            axs[0].legend(fontsize=6.5)
    for k in (0, 5, 10):
        L.append(macro(f"syPeak{['Zero', '', '', '', '', 'Five', '', '', '', '', 'Ten'][k]}",
                       sig(np.abs(s_ref[k]).max() / np.abs(s_ref[0]).max(), 2)))
    axs[2].set_xlabel("strip offset $|k|$")
    axs[2].set_ylabel(f"max $|\\Delta|$ / peak vs {ref} [%]")
    axs[2].legend(fontsize=6.5)
    fig.tight_layout()
    fig.savefig(out / "sym-response.pdf")

    # 3D: two cell sizes, averaged along W
    n3 = sorted(int(k[6:]) for k in z.files if k.startswith("prof3d"))
    if len(n3) == 2:
        d3 = np.abs(z[f"prof3d{n3[0]}"] - z[f"prof3d{n3[1]}"])
        x3 = z["x3d"] / PW
        for y in (20.0, 100.0):
            iy = H.index(y)
            j = int(np.argmin(np.abs(x3 - 10)))
            L.append(macro(f"syThreeDY{NUM[int(y)]}KTen", sig(100 * d3[iy][j] / abs(z[f"prof3d{n3[1]}"][iy][j]), 2)))
            j0 = int(np.argmin(np.abs(x3)))
            L.append(macro(f"syThreeDY{NUM[int(y)]}KZero", sig(100 * d3[iy][j0] / abs(z[f"prof3d{n3[1]}"][iy][j0]), 2)))
    summary = json.loads(str(z["summary"]))
    (out / "symmetry.tex").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
