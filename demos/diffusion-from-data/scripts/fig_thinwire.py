#!/usr/bin/env python3
"""Figure, table and macros for the thin-wire test (thinwire.py) against
Garfield (garfield_order.py, baseline runs).

    fig_thinwire.py THINWIRE.json ORDER.json FIGDIR

Writes FIGDIR/thinwire.tex (macros), tab-thinwire.tex, thinwire.pdf.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import plt, SERIES, MUTED, macro  # noqa: E402


def series(charge, tracks):
    """For each track: wire positions and charges, the collecting wire left out."""
    out = []
    for x in tracks:
        q = charge[f"{x:+.2f}"] if f"{x:+.2f}" in charge else charge[f"{x:+.2f}".replace("+0.00", "+0.00")]
        X = np.array(sorted(float(w) for w in q))
        Q = np.array([q[f"{w:+.1f}"] for w in X])
        keep = np.arange(len(X)) != np.argmax(Q)
        out.append((x, X[keep], Q[keep], X[np.argmax(Q)], Q.max()))
    return out


def stats(ser):
    """Charge on the wires 3 mm either side of the collecting wire, and the
    sums over the wires on the track's side and the far side."""
    near, far, s_near, s_far, qc = [], [], [], [], []
    for x, X, Q, xc, qmax in ser:
        side = np.sign(x) if abs(x) > 1e-6 else 1.0
        rel = (X - xc) * side                      # > 0: towards the track's side
        near.append(float(Q[np.isclose(rel, 3.0)][0]))
        far.append(float(Q[np.isclose(rel, -3.0)][0]))
        s_near.append(float(Q[rel > 0].sum()))
        s_far.append(float(Q[rel < 0].sum()))
        qc.append(qmax)
    r = lambda v: (min(v), max(v))
    return dict(near=r(near), far=r(far), s_near=r(s_near), s_far=r(s_far), qc=r(qc))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("thinwire")
    ap.add_argument("order")
    ap.add_argument("figdir")
    a = ap.parse_args()
    T = json.loads(Path(a.thinwire).read_text())
    O = json.loads(Path(a.order).read_text())
    fig = Path(a.figdir)
    pos = [x for x in T["tracks"] if x >= 0]
    sets = {"firep, with dipoles": series(T["variants"]["dipole"]["charge"], pos),
            "firep, monopoles only": series(T["variants"]["monopole"]["charge"], pos),
            "Garfield": series(O["A"], pos)}
    fg, ax = plt.subplots(1, 3, figsize=(7.6, 2.8), sharey=True)
    for j, (lab, ser) in enumerate(sets.items()):
        for k, (x, X, Q, xc, qm) in enumerate(ser):
            ax[j].plot(X - xc, Q, "o-", ms=2.5, lw=0.9, color=SERIES[k % len(SERIES)], label=f"x = {x:+.1f} mm")
        ax[j].set_yscale("symlog", linthresh=1e-3, linscale=0.5)
        ax[j].axhline(0, color=MUTED, lw=0.5)
        ax[j].set_xlabel("$X - X_{\\rm coll}$ [mm]")
        ax[j].set_title(f"({'abc'[j]}) {lab}", fontsize=9)
    ax[0].set_ylabel("charge on wire [$e$]")
    ax[0].legend(fontsize=5.5, loc="lower left")
    fg.tight_layout()
    fg.savefig(fig / "thinwire.pdf")

    mirror = stats(series(T["variants"]["monopole"]["charge"], [x for x in T["tracks"] if x < 0]))
    rows = {k: stats(v) for k, v in sets.items()}
    rows["firep, monopoles only, mirrored"] = mirror
    f = lambda t, fmt="+.4f": f"${t[0]:{fmt}}$ to ${t[1]:{fmt}}$"
    L = ["\\begin{tabular}{lrrrrr}", "\\toprule",
         "model & far wire & near wire & far sum & near sum & coll.\\ wire \\\\", "\\midrule"]
    short = {"firep, with dipoles": "firep, dipoles", "firep, monopoles only": "firep, monopoles",
             "Garfield": "Garfield", "firep, monopoles only, mirrored": "monopoles, mirrored"}
    for lab, s in rows.items():
        L.append(f"{short[lab]} & {f(s['far'])} & {f(s['near'])} & {f(s['s_far'])} & {f(s['s_near'])} & {f(s['qc'], '.4f')} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    (fig / "tab-thinwire.tex").write_text("\n".join(L) + "\n")
    dv, mv = T["variants"]["dipole"], T["variants"]["monopole"]
    M = [macro("TwDriftDip", f"{dv['derr']['w']:.2f}"), macro("TwDriftMono", f"{mv['derr']['w']:.1f}"),
         macro("TwDriftMonoV", f"{mv['derr']['v']:.1f}"),
         macro("TwWeightDip", f"{1e6 * dv['werr']['w']:.0f}"), macro("TwWeightMono", f"{1e3 * mv['werr']['w']:.1f}"),
         macro("TwFarMono", f(rows['firep, monopoles only']['far'])),
         macro("TwFarGf", f(rows['Garfield']['far'])),
         macro("TwFarDip", f(rows['firep, with dipoles']['far']))]
    (fig / "thinwire.tex").write_text("\n".join(M) + "\n")
    print("\n".join(L))
    print("\n".join(M))


if __name__ == "__main__":
    main()
