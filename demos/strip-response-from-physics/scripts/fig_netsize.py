#!/usr/bin/env python3
"""Network-size scan on the 2D aligned drift problem.

    fig_netsize.py SIZEDIR FIGDIR

Reads SIZEDIR/{basis,plain}-h*-l*.json (train_siren.py); writes
FIGDIR/netsize.pdf and netsize.tex.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np

from style import plt, SERIES, INK, macro, sig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sizedir")
    ap.add_argument("figdir")
    a = ap.parse_args()
    rows = []
    for f in sorted(Path(a.sizedir).glob("*.json")):
        m = re.match(r"(basis|plain)-h(\d+)-l(\d+)\.json", f.name)
        if not m:
            continue
        r = json.loads(f.read_text())
        rows.append(dict(base=m[1], hidden=int(m[2]), layers=int(m[3]), nparam=r["nparam"],
                         full=r["full"]["node_rms"], basis=r["basis"]["node_rms"],
                         fullint=r["full"]["interior_rms"], pde=r["pde"]["rms_scaled"],
                         net=r["network"]["rms"], span=r["span"], wall=r["wall_s"]))
    basis = [r for r in rows if r["base"] == "basis"]
    plain = [r for r in rows if r["base"] == "plain"]
    bc = np.median([r["basis"] for r in basis])
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6))
    for i, L in enumerate(sorted({r["layers"] for r in basis})):
        rs = sorted((r for r in basis if r["layers"] == L), key=lambda r: r["nparam"])
        n = [r["nparam"] for r in rs]
        axs[0].loglog(n, [r["full"] for r in rs], "o-", color=SERIES[i], ms=4, label=f"$B_c$ + SIREN, {L} layers")
        axs[1].loglog(n, [r["pde"] for r in rs], "o-", color=SERIES[i], ms=4)
        axs[2].loglog(n, [r["net"] for r in rs], "o-", color=SERIES[i], ms=4)
    rs = sorted(plain, key=lambda r: r["nparam"])
    n = [r["nparam"] for r in rs]
    axs[0].loglog(n, [r["full"] for r in rs], "s-", color=SERIES[3], ms=4, label="SIREN alone (+ ramp)")
    axs[1].loglog(n, [r["pde"] for r in rs], "s-", color=SERIES[3], ms=4)
    axs[0].axhline(bc, color=INK, ls="--", lw=0.9)
    axs[0].text(0.02, bc * 1.5, "$B_c$ alone", color=INK, fontsize=7, transform=axs[0].get_yaxis_transform())
    axs[0].set_ylabel("RMS copper error [V]")
    axs[1].set_ylabel("RMS scaled Laplacian")
    axs[2].set_ylabel("RMS network output [V]")
    for ax, t in zip(axs, ("copper", "PDE residual", "network size")):
        ax.set_xlabel("SIREN parameters")
        ax.set_title(t, fontsize=8.5, color=INK)
    axs[0].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(Path(a.figdir) / "netsize.pdf")
    L = [macro("nsBc", sig(1e3 * bc, 3)),
         macro("nsBasisLo", sig(1e3 * min(r["full"] for r in basis), 3)),
         macro("nsBasisHi", sig(1e3 * max(r["full"] for r in basis), 3)),
         macro("nsPdeHi", "$" + sig(max(r["pde"] for r in basis)) + "$"),
         macro("nsPdeLo", "$" + sig(min(r["pde"] for r in basis)) + "$"),
         macro("nsNetHi", sig(1e3 * max(r["net"] for r in basis), 2)),
         macro("nsParamLo", f"{min(r['nparam'] for r in basis):,}".replace(",", "\\,")),
         macro("nsParamHi", f"{max(r['nparam'] for r in basis):,}".replace(",", "\\,"))]
    if plain:
        L += [macro("nsPlainLo", sig(min(r["full"] for r in plain), 3)),
              macro("nsPlainHi", sig(max(r["full"] for r in plain), 3)),
              macro("nsPlainPct", sig(100 * min(r["full"] for r in plain) / plain[0]["span"], 2))]
    (Path(a.figdir) / "netsize.tex").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
