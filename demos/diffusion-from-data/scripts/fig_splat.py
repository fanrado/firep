#!/usr/bin/env python3
"""Figure, table and macros for the DepoFluxSplat study (splat.py).

    fig_splat.py SPLAT.json FIGDIR

Writes FIGDIR/splat.tex (macros), tab-splat.tex, splat.pdf.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sbnd  # noqa: E402
from style import plt, SERIES, MUTED, MODEL, MODEL_LABEL, macro  # noqa: E402

SHORT = {"aligned": "aligned", "slices": "slices", "full3d": "3D", "garfield": "Garfield"}


def closure(row, T, L, key):
    """Origin-fit D_L of sim+SP Gaussian widths with sigma0 = smear (ticks), no T^2/12."""
    v = row["v"]
    td = (L - sbnd.RESPONSE_PLANE) / v
    sd2 = np.array(row["simsp_morse"]["s2"]) - (row[key] * T) ** 2
    return float((td @ sd2) / (td @ td) * v ** 2 / 2 / sbnd.CM2S)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("splat")
    ap.add_argument("figdir")
    a = ap.parse_args()
    S = json.loads(Path(a.splat).read_text())
    fig = Path(a.figdir)
    T, L, dl0 = S["tick"], np.array(S["L"]), S["dl_true"]
    rows = S["rows"]
    for r in rows:
        r["close_equal"] = closure(r, T, L, "smear_ticks")
        r["close_unif"] = closure(r, T, L, "smear_unif_ticks")

    # ---------------- table -------------------------------------------------
    hdr = ("truth & SP & \\multicolumn{3}{c}{smear\\_long [ticks]} & \\multicolumn{2}{c}{splat} & "
           "\\multicolumn{2}{c}{sim+SP} & \\multicolumn{2}{c}{M3, splat fwd} & uniform \\\\")
    sub = (" & & Morse & trap. & unif. & $\\sigma_0^2$ & $\\DL$ & $\\sigma_0^2$ & $\\DL$ & free & origin & origin \\\\")
    Lt = ["\\begin{tabular}{llrrrrrrrrrr}", "\\toprule", hdr, sub, "\\midrule"]
    for r in rows:
        sp_, si, m3 = r["splat_morse"], r["simsp_morse"], r["m3splat_morse"]
        Lt.append(f"{SHORT[r['truth']]} & {SHORT[r['sp']]} & {r['smear_ticks']:.3f} & {r['smear_trap_ticks']:.3f} & "
                  f"{r['smear_unif_ticks']:.3f} & {sp_['sigma0_sq']:.3f} & {sp_['dl']:.2f} & "
                  f"{si['sigma0_sq']:.3f} & {si['dl']:.2f} & {m3['dl']:.2f} & {m3['dl_origin']:.2f} & "
                  f"{r['close_unif']:.2f} \\\\")
    Lt += ["\\bottomrule", "\\end{tabular}"]
    (fig / "tab-splat.tex").write_text("\n".join(Lt) + "\n")

    # ---------------- figure ------------------------------------------------
    fg, ax = plt.subplots(1, 2, figsize=(7.2, 3.2))
    pick = [r for r in rows if r["truth"] == "full3d"]
    for r, c in zip(pick, (SERIES[0], SERIES[1])):
        v = r["v"]
        td = (L - sbnd.RESPONSE_PLANE) / v
        ax[0].plot(td, r["splat_morse"]["s2"], "o", ms=3, color=c, mfc="none",
                   label=f"splat, SP {SHORT[r['sp']]} smear")
        ax[0].plot(td, r["simsp_morse"]["s2"], "s", ms=3, color=c,
                   label=f"sim+SP, SP {SHORT[r['sp']]}")
    ax[0].set_xlabel("$t_d$ [$\\mu$s]")
    ax[0].set_ylabel("Gaussian-fit $\\sigma^2$ [$\\mu$s$^2$]")
    ax[0].set_title("(a) full-3D truth", fontsize=9)
    ax[0].legend(fontsize=6.5, loc="upper left")
    # intercept decomposition, matched SP
    matched = [r for r in rows if r["sp"] == r["truth"]]
    y = np.arange(len(matched))
    marks = [("sim+SP $\\sigma_0^2$", lambda r: r["simsp_morse"]["sigma0_sq"], "s", SERIES[0]),
             ("(smear$\\cdot T)^2$, uniform", lambda r: (r["smear_unif_ticks"] * T) ** 2, "^", SERIES[2]),
             ("(smear$\\cdot T)^2$, Morse", lambda r: (r["smear_ticks"] * T) ** 2, "v", SERIES[3]),
             ("splat $\\sigma_0^2$", lambda r: r["splat_morse"]["sigma0_sq"], "o", SERIES[1])]
    for j, (lab, f, m, c) in enumerate(marks):
        ax[1].plot([f(r) for r in matched], y + 0.12 * (j - 1.5), m, ms=4, color=c, label=lab)
    ax[1].set_yticks(y)
    ax[1].set_yticklabels([MODEL_LABEL[r["truth"]] for r in matched], fontsize=7)
    ax[1].set_xlabel("$\\mu$s$^2$")
    ax[1].set_title("(b) intercepts, matched SP", fontsize=9)
    ax[1].legend(fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
    ax[1].grid(axis="y", visible=False)
    fg.tight_layout()
    fg.savefig(fig / "splat.pdf")

    # ---------------- macros ------------------------------------------------
    def rng(vals, fmt="{:.2f}"):
        lo, hi = min(vals), max(vals)
        return fmt.format(lo) if fmt.format(lo) == fmt.format(hi) else fmt.format(lo) + "--" + fmt.format(hi)
    binsq = [r["splat_morse"]["sigma0_sq"] - (r["smear_ticks"] * T) ** 2 for r in rows]
    M = [macro("SplatTickSq", f"{T * T / 12:.4f}"),
         macro("SplatBinSq", rng(binsq, "{:.4f}")),
         macro("SplatDL", rng([r["splat_morse"]["dl"] for r in rows])),
         macro("SplatDLrms", rng([r["splat_rms"]["dl"] for r in rows])),
         macro("SplatDLfwhm", rng([r["splat_fwhm"]["dl"] for r in rows])),
         macro("SplatExcess", rng([r["splat_morse"]["sigma0_sq"] - r["simsp_morse"]["sigma0_sq"] for r in matched], "{:.3f}")),
         macro("SplatWeightSq", rng([(r["smear_ticks"] * T) ** 2 - (r["smear_unif_ticks"] * T) ** 2
                                     for r in matched if r["truth"] != "garfield"], "{:.3f}")),
         macro("SplatUnifMatch", rng([abs((r["smear_unif_ticks"] * T) ** 2 - r["simsp_morse"]["sigma0_sq"])
                                      for r in matched if r["truth"] != "garfield"], "{:.4f}")),
         macro("SplatMthreeOrigin", rng([r["m3splat_morse"]["dl_origin"] for r in matched])),
         macro("SplatMthreeFree", rng([r["m3splat_morse"]["dl"] for r in rows])),
         macro("SplatCloseMatched", rng([r["close_unif"] for r in matched])),
         macro("SplatCloseGarf", rng([r["close_unif"] for r in rows if r["sp"] != r["truth"]])),
         macro("SplatSmearPhase", f"{max(max(r['smear_ticks_phase']) - min(r['smear_ticks_phase']) for r in rows):.3f}")]
    (fig / "splat.tex").write_text("\n".join(M) + "\n")
    print("\n".join(Lt))
    print("\n".join(M))


if __name__ == "__main__":
    main()
