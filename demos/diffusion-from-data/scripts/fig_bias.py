#!/usr/bin/env python3
"""Transparency against the induction-plane biases at -100 kV.

    fig_bias.py V.json UV.json FIGDIR [--target 0.001]

V.json and UV.json are biasscan.py's lines (V alone; U and V together).
Writes FIGDIR/bias.tex (macros), tab-bias.tex and bias.pdf.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import plt, MODEL, MODEL_LABEL, WIRE, MUTED, INK, macro  # noqa: E402

GEOMS = [("full3d", "-", "o"), ("slices", "--", "s"), ("aligned", ":", "^")]


def lost(m):
    return m["u"] + m["v"] + m["mesh"]


def worst(row):
    """Largest loss over the geometry models."""
    return max(lost(row["models"][g]) for g, _, _ in GEOMS)


def crossing(x, y, level):
    """First x at which y reaches ``level`` (linear interpolation)."""
    for i in range(1, len(x)):
        if (y[i - 1] - level) * (y[i] - level) <= 0 and y[i] != y[i - 1]:
            return x[i - 1] + (level - y[i - 1]) * (x[i] - x[i - 1]) / (y[i] - y[i - 1])
    return float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("vline")
    ap.add_argument("uvline")
    ap.add_argument("figdir")
    ap.add_argument("--target", type=float, default=0.001)
    a = ap.parse_args()
    fig = Path(a.figdir)
    V = json.loads(Path(a.vline).read_text())
    UV = json.loads(Path(a.uvline).read_text())
    need = V["need"]

    L = ["\\begin{tabular}{rrrrrrrrrrr}", "\\toprule",
         " & & & & & & \\multicolumn{2}{c}{full 3D} & \\multicolumn{2}{c}{phase slices} & aligned \\\\",
         "U [V] & V [V] & $E_{UV}$ & $E_{VW}$ & ratio U & ratio V & on V & on U & on V & on U & on U \\\\",
         "\\midrule"]
    for k, line in enumerate((V, UV)):
        if k:
            L.append("\\midrule")
        for r in line["rows"]:
            f, s, al = (r["models"][g] for g in ("full3d", "slices", "aligned"))
            L.append(f"{r['bias']['u']:.0f} & {r['bias']['v']:.0f} & {r['euv']:.0f} & {r['evw']:.0f} & "
                     f"{r['ru']:.3f} & {r['rv']:.3f} & {100 * f['v']:.2f} & {100 * f['u']:.2f} & "
                     f"{100 * s['v']:.2f} & {100 * s['u']:.2f} & {100 * al['u']:.2f} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    (fig / "tab-bias.tex").write_text("\n".join(L) + "\n")

    fg, ax = plt.subplots(2, 2, figsize=(7.2, 5.0))
    for k, (line, xl) in enumerate(((V, "V bias [V] (U $-200$, W $+430$ V)"),
                                    (UV, "U and V both shifted by [V] (W $+430$ V)"))):
        x = np.array([r["bias"]["v"] if k == 0 else r["step"] for r in line["rows"]])
        ax[k, 0].plot(x, [r["ru"] for r in line["rows"]], "o-", ms=3, color=WIRE["u"], label="across U")
        ax[k, 0].plot(x, [r["rv"] for r in line["rows"]], "o-", ms=3, color=WIRE["v"], label="across V")
        ax[k, 0].axhline(need, color=MUTED, ls="--", lw=1)
        ax[k, 0].text(x[-1], need, "Bunemann", color=MUTED, fontsize=7, ha="left", va="bottom")
        ax[k, 0].set_ylabel("field ratio below/above")
        for g, ls, mk in GEOMS:
            for w in ("v", "u"):
                y = [100 * r["models"][g][w] for r in line["rows"]]
                ax[k, 1].plot(x, y, ls, marker=mk, ms=3, mfc="none", color=WIRE[w],
                              label=f"on {w.upper()}, {MODEL_LABEL[g]}")
        ax[k, 1].axhline(100 * a.target, color=INK, ls="--", lw=0.9)
        ax[k, 1].set_ylabel("electrons lost [%]")
        for j in (0, 1):
            ax[k, j].set_xlabel(xl)
            ax[k, j].invert_xaxis()
    ax[0, 0].set_title("(a) V alone: fields", fontsize=9)
    ax[0, 1].set_title(f"(b) V alone: traced ({V['n']} electrons)", fontsize=9)
    ax[1, 0].set_title("(c) U and V together: fields", fontsize=9)
    ax[1, 1].set_title("(d) U and V together: traced", fontsize=9)
    ax[0, 0].legend(fontsize=7)
    ax[0, 1].legend(fontsize=6, ncol=2)
    fg.tight_layout()
    fg.savefig(fig / "bias.pdf")

    # field coefficients, V/cm per volt made more negative (fields are linear in the biases)
    def slope(line, key):
        st = np.array([r["step"] for r in line["rows"]])
        return -np.polyfit(st, [r[key] for r in line["rows"]], 1)[0]
    cv = {k: slope(V, k) for k in ("euv", "evw")}
    cu = {k: slope(UV, k) - cv[k] for k in ("euv", "evw")}
    nom = V["rows"][0]
    assert nom["step"] == 0.0
    best = min(V["rows"], key=worst)
    ok = [r for r in UV["rows"] if worst(r) < a.target]
    zero = [r for r in UV["rows"] if worst(r) == 0.0]
    first = max(ok, key=lambda r: r["step"]) if ok else None
    first0 = max(zero, key=lambda r: r["step"]) if zero else None
    st = [r["step"] for r in UV["rows"]]
    pass_u = crossing(st, [r["ru"] for r in UV["rows"]], need)
    pass_v = crossing(st, [r["rv"] for r in UV["rows"]], need)
    vpass = crossing([r["step"] for r in V["rows"]], [r["rv"] for r in V["rows"]], need)
    M = [macro("BiasCvUV", f"{cv['euv']:+.2f}"), macro("BiasCvVW", f"{cv['evw']:+.2f}"),
         macro("BiasCuUV", f"{cu['euv']:+.2f}"), macro("BiasCuVW", f"{cu['evw']:+.2f}"),
         macro("BiasN", f"{V['n']}"), macro("BiasTarget", f"{100 * a.target:g}"),
         macro("BiasNomLost", f"{100 * worst(nom):.2f}"),
         macro("BiasVPassV", f"{nom['bias']['v'] + vpass:.0f}"),
         macro("BiasVBest", f"{best['bias']['v']:.0f}"),
         macro("BiasVBestLost", f"{100 * worst(best):.2f}"),
         macro("BiasVBestOnU", f"{100 * best['models']['full3d']['u']:.2f}"),
         macro("BiasUVPassU", f"{pass_u:.0f}"), macro("BiasUVPassV", f"{pass_v:.0f}")]
    if first:
        M += [macro("BiasOkU", f"{first['bias']['u']:.0f}"), macro("BiasOkV", f"{first['bias']['v']:.0f}"),
              macro("BiasOkLost", f"{100 * worst(first):.3f}"),
              macro("BiasOkRu", f"{first['ru']:.3f}"), macro("BiasOkRv", f"{first['rv']:.3f}")]
    if first0:
        M += [macro("BiasZeroU", f"{first0['bias']['u']:.0f}"), macro("BiasZeroV", f"{first0['bias']['v']:.0f}"),
              macro("BiasZeroRu", f"{first0['ru']:.3f}"), macro("BiasZeroRv", f"{first0['rv']:.3f}")]
    (fig / "bias.tex").write_text("\n".join(M) + "\n")
    print("\n".join(L))
    print("\n".join(M))


if __name__ == "__main__":
    main()
