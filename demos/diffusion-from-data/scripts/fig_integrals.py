#!/usr/bin/env python3
"""Figure, table and macros for the per-path charge integrals (integrals.py).

    fig_integrals.py INTEGRALS.json FIGDIR

Writes FIGDIR/integrals.tex (macros), tab-integrals.tex, integrals.pdf.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import plt, MODEL, MODEL_LABEL, MUTED, macro  # noqa: E402

PLANES = ["u", "v", "w"]
PNAME = {"u": "U", "v": "V", "w": "W"}
MODELS = ["aligned", "slices", "full3d", "garfield"]
MNAME = {"aligned": "Aligned", "slices": "Slices", "full3d": "Full", "garfield": "Garfield"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("integrals")
    ap.add_argument("figdir")
    a = ap.parse_args()
    D = json.loads(Path(a.integrals).read_text())
    K = D["kmax"]
    fig = Path(a.figdir)
    m_idx = np.arange(-K, K + 1)

    fg, ax = plt.subplots(2, 3, figsize=(7.6, 4.6), sharex=True)
    for j, pl in enumerate(PLANES):
        for mod in MODELS:
            s = D["models"][mod][pl]
            mk = "o" if mod != "garfield" else "D"
            ax[0, j].plot(m_idx, s["mean_by_region"], mk + "-", ms=2.8, lw=1.0, color=MODEL[mod], label=MODEL_LABEL[mod])
            ax[1, j].plot(m_idx, s["maxabs_by_region"], mk + "-", ms=2.8, lw=1.0, color=MODEL[mod])
        for i in (0, 1):
            ax[i, j].set_yscale("symlog", linthresh=1e-3, linscale=0.6)
            ax[i, j].axhline(0, color=MUTED, lw=0.5)
        ax[0, j].set_title(f"plane {PNAME[pl]}", fontsize=9)
        ax[1, j].set_xlabel("start region (wire $m$)")
    ax[0, 0].set_ylabel("mean charge on wire 0 [$e$]")
    ax[1, 0].set_ylabel("largest $|$charge$|$ (signed) [$e$]")
    ax[1, 0].legend(*ax[0, 0].get_legend_handles_labels(), fontsize=6, loc="upper left")
    fg.tight_layout()
    fg.savefig(fig / "integrals.pdf")

    L = ["\\begin{tabular}{llrrrrr}", "\\toprule",
         " & & \\multicolumn{2}{c}{central region} & \\multicolumn{2}{c}{side regions ($\\pm$1..$\\pm$10)} & \\\\",
         "plane & model & mean & max & mean & max & $\\Phi_P(y_0)$ \\\\", "\\midrule"]
    for pl in PLANES:
        for mod in MODELS:
            s = D["models"][mod][pl]
            phi = f"{s['phi_sum_start']:.4f}" if "phi_sum_start" in s else "--"
            L.append(f"{PNAME[pl]} & {MODEL_LABEL[mod]} & {s['central_mean']:+.4f} & {s['central_max']:+.4f} & "
                     f"{s['side_mean']:+.5f} & {s['side_max']:+.4f} & {phi} \\\\")
        L.append("\\midrule" if pl != "w" else "\\bottomrule")
    L.append("\\end{tabular}")
    (fig / "tab-integrals.tex").write_text("\n".join(L) + "\n")

    M = [macro("IntN", f"{D['n']}"), macro("IntImages", f"{D['images']}")]
    for pl in PLANES:
        for mod in MODELS:
            s = D["models"][mod][pl]
            p = f"Int{PNAME[pl]}{MNAME[mod]}"
            M += [macro(p + "CenMean", f"{s['central_mean']:+.4f}"), macro(p + "SideMean", f"{s['side_mean']:+.5f}")]
            if "raw_supercell" in s:
                M.append(macro(p + "SideRaw", f"{s['raw_supercell']['side_mean']:+.4f}"))
                M.append(macro(p + "Phi", f"{s['phi_sum_start']:.3f}"))
    (fig / "integrals.tex").write_text("\n".join(M) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
