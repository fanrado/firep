#!/usr/bin/env python3
"""Figure, table and macros for Garfield's evaluation-order test
(garfield_order.py).

    fig_garfield_order.py ORDER.json FIGDIR [--frdir runs/fr]

Writes FIGDIR/gforder.tex (macros), tab-gforder.tex, gforder.pdf.  The
reference band is the physical bound for a non-collecting wire X:
Q_X >= -phi_X(start), with phi_X from the single-wire far field
(integrals.py, Eq. strip) of Garfield's cell, whose plane-summed W
weighting potential at 100 mm is taken from firep's solution of that cell.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import plt, SERIES, MUTED, INK, macro  # noqa: E402

VARS = {"A": "baseline", "B": "one process, forward", "C": "one process, reversed",
        "D": "rows reversed", "E": "tracks mirrored"}


def phi_cell(frdir):
    d = np.load(f"{frdir}/gfgeom-aligned-89k.npz")
    Q = d["Q"].astype(float).sum(axis=1)
    return float(Q[d["label"] == "w"][:, 0].mean())       # plane-summed potential at the start


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("order")
    ap.add_argument("figdir")
    ap.add_argument("--frdir", default="runs/fr")
    a = ap.parse_args()
    D = json.loads(Path(a.order).read_text())
    fig = Path(a.figdir)
    Phi = phi_cell(a.frdir)
    p, h = 3.0, 100.0

    def bound(X, x):
        d = x - X
        return -(Phi / np.pi) * (np.arctan((d + p / 2) / h) - np.arctan((d - p / 2) / h))

    fg, ax = plt.subplots(1, 3, figsize=(7.6, 2.8), sharey=True)
    for j, var in enumerate(("A", "E", "D")):
        tr = sorted(D[var].items(), key=lambda kv: abs(float(kv[0])))
        for k, (xs, q) in enumerate(tr):
            X = np.array(sorted(float(w) for w in q))
            Q = np.array([q[f"{w:+.1f}"] for w in X])
            sel = np.abs(X) > 0.01
            ax[j].plot(X[sel], Q[sel], "o-", ms=2.5, lw=0.9, color=SERIES[k % len(SERIES)],
                       label=f"x = {float(xs):+.1f} mm")
        Xs = np.linspace(-30, 30, 200)
        ax[j].plot(Xs, bound(Xs, 0.75 * (1 if var != "E" else -1)), color=INK, ls="--", lw=1.0,
                   label="$-\\phi_X$(start)")
        ax[j].set_yscale("symlog", linthresh=1e-3, linscale=0.5)
        ax[j].axhline(0, color=MUTED, lw=0.5)
        ax[j].set_xlabel("W wire position $X$ [mm]")
        ax[j].set_title(f"({'abc'[j]}) {VARS[var]}", fontsize=9)
    ax[0].set_ylabel("charge on wire $X$ [$e$]")
    ax[0].legend(fontsize=5.5, loc="lower right")
    fg.tight_layout()
    fg.savefig(fig / "gforder.pdf")

    L = ["\\begin{tabular}{lrrrrr}", "\\toprule",
         "variant & $Q_0$ range & left sum & right sum & total & identical to A \\\\", "\\midrule"]
    A = D["A"]
    stats = {}
    for var in "ABCDE":
        q0, ls, rs, tot = [], [], [], []
        for xs, q in D[var].items():
            ws = {float(k): v for k, v in q.items()}
            q0.append(ws[0.0])
            ls.append(sum(v for k, v in ws.items() if k < -0.01))
            rs.append(sum(v for k, v in ws.items() if k > 0.01))
            tot.append(sum(ws.values()))
        same = "yes" if (var in "ABC" and all(
            abs(D[var][xs][w] - A[xs][w]) < 1e-12 for xs in A for w in A[xs])) else "no"
        stats[var] = dict(q0=(min(q0), max(q0)), left=(min(ls), max(ls)), right=(min(rs), max(rs)),
                          tot=(min(tot), max(tot)))
        rng = lambda lo, hi, f: f"${lo:{f}}$ to ${hi:{f}}$"
        L.append(f"{var}: {VARS[var]} & {rng(min(q0), max(q0), '.4f')} & {rng(min(ls), max(ls), '+.4f')} & "
                 f"{rng(min(rs), max(rs), '+.4f')} & {rng(min(tot), max(tot), '.4f')} & {same} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    (fig / "tab-gforder.tex").write_text("\n".join(L) + "\n")

    # largest charge on a non-collecting wire, and the bound at the same place
    worst, wb = 0.0, 0.0
    for xs, q in A.items():
        for w, v in q.items():
            X = float(w)
            if abs(X) > 0.01 and v < worst:
                worst, wb = v, float(bound(X, float(xs)))
    dAD = max(abs(D["D"][xs][w] - A[xs][w]) for xs in A for w in A[xs])
    M = [macro("GoWorst", f"{worst:+.4f}"), macro("GoBound", f"{wb:+.5f}"),
         macro("GoPhiCell", f"{Phi:.4f}"),
         macro("GoTotLo", f"{stats['A']['tot'][0]:.3f}"), macro("GoTotHi", f"{stats['A']['tot'][1]:.3f}"),
         macro("GoQzLo", f"{stats['A']['q0'][0]:.4f}"), macro("GoQzHi", f"{stats['A']['q0'][1]:.4f}"),
         macro("GoLeftLo", f"{stats['A']['left'][0]:+.4f}"), macro("GoLeftHi", f"{stats['A']['left'][1]:+.4f}"),
         macro("GoRightLo", f"{stats['A']['right'][0]:+.4f}"), macro("GoRightHi", f"{stats['A']['right'][1]:+.4f}"),
         macro("GoRowDiff", f"{dAD:.4f}")]
    (fig / "gforder.tex").write_text("\n".join(M) + "\n")
    print("\n".join(L))
    print("\n".join(M))


if __name__ == "__main__":
    main()
