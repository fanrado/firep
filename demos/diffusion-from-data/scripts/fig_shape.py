#!/usr/bin/env python3
"""Why the response shape changes with the drift field: the method-1
intercept of each response variant against the run.

    fig_shape.py SHAPE.json FIGDIR [--rundir runs]

SHAPE.json is shape.py's output.  Writes FIGDIR/shape.tex (macros),
tab-shape.tex and shape.pdf.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import forward as F  # noqa: E402
from style import plt, MODEL, MUTED, INK, macro  # noqa: E402

RUNS = ["nominal", "hv80", "hv65", "hv55"]
# variant: (label, conductor behind W, macro stem)
VARIANTS = {
    "aligned": ("aligned 2D", "mesh 3 mm", "Aligned"),
    "aligned-thin": ("aligned 2D, thin wire", "mesh 3 mm", "AlignedThin"),
    "slices": ("phase slices", "mesh 3 mm", "Slices"),
    "full3d": ("full 3D", "mesh 3 mm", "Full"),
    "aligned-g20": ("aligned 2D", "ground 20 mm", "AlignedGnd"),
    "slices-g20": ("phase slices", "ground 20 mm", "SlicesGnd"),
    "full3d-g20": ("full 3D", "ground 20 mm", "FullGnd"),
    "gfcell-full": ("firep, Garfield's cell", "ground 20 mm", "Gfcell"),
    "gfcell-thin": ("firep, Garfield's cell, thin wire", "ground 20 mm", "GfcellThin"),
    "garfield": ("Garfield (WCT)", "ground 20 mm", "Garfield"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("shape")
    ap.add_argument("figdir")
    ap.add_argument("--rundir", default="runs")
    a = ap.parse_args()
    fig = Path(a.figdir)
    rows = json.loads(Path(a.shape).read_text())["rows"]
    s0 = {(r["variant"], r["run"]): r["gaus"]["sigma0_sq"] for r in rows}
    qu = {(r["variant"], r["run"]): r.get("q_above_u") for r in rows}
    E = {rn: F.load_response(f"{a.rundir}/fr/{rn}-aligned.npz").bulk_field * 10.0 for rn in RUNS}
    d = {v: s0[(v, RUNS[-1])] - s0[(v, RUNS[0])] for v in VARIANTS}

    L = ["\\begin{tabular}{llrrrrrr}", "\\toprule",
         " & & \\multicolumn{4}{c}{$\\sigma_0^2$ [$\\mu$s$^2$]} & & \\\\",
         "response & behind W & " + " & ".join(f"{E[r]:.0f}" for r in RUNS)
         + " & change & above U [\\%] \\\\", "\\midrule"]
    for k, v in enumerate(VARIANTS):
        lab, behind, _ = VARIANTS[v]
        if k in (4, 7):
            L.append("\\midrule")
        q = qu[(v, RUNS[0])]
        L.append(f"{lab} & {behind} & " + " & ".join(f"{s0[(v, r)]:.3f}" for r in RUNS)
                 + f" & {d[v]:+.3f} & " + (f"{100 * q:.2f}" if q is not None else "--") + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    (fig / "tab-shape.tex").write_text("\n".join(L) + "\n")

    x = np.array([E[r] for r in RUNS])
    fg, ax = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=True)
    for m, lab in (("aligned", "aligned 2D"), ("slices", "phase slices"), ("full3d", "full 3D")):
        for suf, ls, mk, tag in (("", "-", "o", "mesh 3 mm"), ("-g20", "--", "s", "ground 20 mm")):
            y = [s0[(m + suf, r)] - s0[(m + suf, RUNS[0])] for r in RUNS]
            ax[0].plot(x, y, ls, marker=mk, ms=3, mfc="none" if suf else None, color=MODEL[m],
                       label=f"{lab}, {tag}")
    ax[0].set_title("(a) SBND models", fontsize=9)
    for v, col, ls, mk in (("garfield", MODEL["garfield"], "-", "D"),
                           ("gfcell-full", INK, "-", "o"),
                           ("gfcell-thin", MUTED, ":", "x"),
                           ("aligned-g20", MODEL["aligned"], "--", "s")):
        y = [s0[(v, r)] - s0[(v, RUNS[0])] for r in RUNS]
        lab = {"aligned-g20": "SBND aligned 2D, ground 20 mm"}.get(v, VARIANTS[v][0])
        ax[1].plot(x, y, ls, marker=mk, ms=3, color=col, label=lab)
    ax[1].set_title("(b) Garfield's cell", fontsize=9)
    for k in (0, 1):
        ax[k].set_xlabel("drift field [V/cm]")
        ax[k].legend(fontsize=6.5)
        ax[k].axhline(0, color=MUTED, lw=0.8)
    ax[0].set_ylabel(r"$\sigma_0^2 - \sigma_0^2(-100$ kV$)$ [$\mu$s$^2$]")
    fg.tight_layout()
    fg.savefig(fig / "shape.pdf")

    thin = max(abs(s0[("aligned-thin", r)] - s0[("aligned", r)]) for r in RUNS)
    thin_gf = max(abs(s0[("gfcell-thin", r)] - s0[("gfcell-full", r)]) for r in RUNS)
    M = [macro(f"ShapeD{VARIANTS[v][2]}", f"{d[v]:+.3f}") for v in VARIANTS]
    M += [macro("ShapeThinMax", f"{thin:.3f}"), macro("ShapeThinGfMax", f"{thin_gf:.3f}"),
          macro("ShapeGfResid", f"{d['garfield'] - d['gfcell-full']:+.2f}"),
          macro("ShapeGndCell", f"{abs(s0[('aligned-g20', RUNS[-1])] - s0[('gfcell-full', RUNS[-1])]):.3f}"),
          macro("ShapeQU", f"{100 * qu[('full3d', RUNS[0])]:.2f}"),
          macro("ShapeQUGnd", f"{100 * qu[('full3d-g20', RUNS[0])]:.2f}"),
          macro("ShapeQUGfcell", f"{100 * qu[('gfcell-full', RUNS[0])]:.2f}"),
          macro("ShapeQUSpread", f"{100 * max(abs(qu[(m, RUNS[0])] - qu[('full3d', RUNS[0])]) for m in ('aligned', 'slices')):.2f}")]
    (fig / "shape.tex").write_text("\n".join(M) + "\n")
    print("\n".join(L))
    print("\n".join(M))


if __name__ == "__main__":
    main()
