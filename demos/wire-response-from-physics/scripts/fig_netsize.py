#!/usr/bin/env python3
"""Network-size scan: errors against the number of SIREN parameters.

    fig_netsize.py SIZEDIR FIGDIR

Reads SIZEDIR/{basis,plain}-drift-h*-l*.json and basis-w-h*-l*.json; writes
FIGDIR/netsize.pdf and netsize.tex (macros).
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np

from style import plt, SERIES, INK, MUTED, macro, sig


def load(d):
    rows = []
    for f in sorted(d.glob("*.json")):
        if f.name.endswith(".lsq.json"):
            continue
        m = re.match(r"(basis|plain)-(drift|w)-h(\d+)-l(\d+)\.json", f.name)
        if not m:
            continue
        r = json.loads(f.read_text())
        lsq = f.with_suffix(".lsq.json")
        if lsq.exists():
            r["wires"]["all"]["basis"] = json.loads(lsq.read_text())["wires"]["all"]
        rows.append(dict(base=m[1], prob=m[2], hidden=int(m[3]), layers=int(m[4]),
                         nparam=r["nparam"], wire=r["wires"]["all"]["full"]["rms"],
                         wire_bc=r["wires"]["all"]["basis"]["rms"],
                         face=max(r["faces"]["mesh"]["full"]["rms"], r["faces"]["cathode"]["full"]["rms"]),
                         pde=r["pde"]["rms_scaled"], net=r["network"]["rms"],
                         span=r["span"], wall=r["wall_s"]))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sizedir")
    ap.add_argument("figdir")
    a = ap.parse_args()
    d, out = Path(a.sizedir), Path(a.figdir)
    rows = load(d)
    basis = [r for r in rows if r["base"] == "basis" and r["prob"] == "drift"]
    plain = [r for r in rows if r["base"] == "plain"]
    wgt = [r for r in rows if r["prob"] == "w"]
    layers = sorted({r["layers"] for r in basis})
    bc = np.median([r["wire_bc"] for r in basis])

    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.4))
    ax = axs[0, 0]
    for i, L in enumerate(layers):
        rs = sorted((r for r in basis if r["layers"] == L), key=lambda r: r["nparam"])
        ax.loglog([r["nparam"] for r in rs], [r["wire"] for r in rs], "o-", color=SERIES[i],
                  ms=4, label=f"$B_c$ + SIREN, {L} layers")
    rs = sorted(plain, key=lambda r: r["nparam"])
    ax.loglog([r["nparam"] for r in rs], [r["wire"] for r in rs], "s-", color=SERIES[3], ms=4,
              label="SIREN alone (+ ramp), 4 layers")
    ax.axhline(bc, color=INK, ls="--", lw=0.9)
    ax.text(0.02, bc * 1.4, "$B_c$ alone", color=INK, fontsize=7, transform=ax.get_yaxis_transform())
    ax.set_ylabel("RMS wire error [V]")
    ax.set_title("drift: wires", color=INK)
    ax.legend(fontsize=6.5, loc="center right")

    ax = axs[0, 1]
    for i, L in enumerate(layers):
        rs = sorted((r for r in basis if r["layers"] == L), key=lambda r: r["nparam"])
        ax.loglog([r["nparam"] for r in rs], [max(r["face"], 1e-12) for r in rs], "o-",
                  color=SERIES[i], ms=4)
    rs = sorted(plain, key=lambda r: r["nparam"])
    ax.loglog([r["nparam"] for r in rs], [r["face"] for r in rs], "s-", color=SERIES[3], ms=4)
    ax.set_ylabel("RMS face error [V]")
    ax.set_title("drift: faces ($B_c$ alone: 0)", color=INK)

    ax = axs[1, 0]
    for i, L in enumerate(layers):
        rs = sorted((r for r in basis if r["layers"] == L), key=lambda r: r["nparam"])
        ax.loglog([r["nparam"] for r in rs], [r["pde"] for r in rs], "o-", color=SERIES[i], ms=4)
    rs = sorted(plain, key=lambda r: r["nparam"])
    ax.loglog([r["nparam"] for r in rs], [r["pde"] for r in rs], "s-", color=SERIES[3], ms=4)
    ax.set_ylabel("RMS scaled Laplacian $p^2\\nabla^2\\Phi/V_{\\rm ref}$")
    ax.set_xlabel("SIREN parameters")
    ax.set_title("drift: PDE residual ($B_c$ alone: 0)", color=INK)

    ax = axs[1, 1]
    rs = sorted(wgt, key=lambda r: r["nparam"])
    ax.loglog([r["nparam"] for r in rs], [1e6 * r["wire"] for r in rs], "o-", color=SERIES[1],
              ms=4, label="$B_c$ + SIREN, 4 layers")
    ax.axhline(1e6 * np.median([r["wire_bc"] for r in rs]), color=INK, ls="--", lw=0.9,
               label="$B_c$ alone")
    ax.loglog([r["nparam"] for r in rs], [1e6 * r["face"] for r in rs], "^:", color=SERIES[1],
              ms=4, label="face error")
    ax.set_ylabel("RMS error [ppm of unit]")
    ax.set_xlabel("SIREN parameters")
    ax.set_title("weighting (W sensing)", color=INK)
    ax.legend(fontsize=6.5)
    fig.tight_layout()
    fig.savefig(out / "netsize.pdf")

    lines = []
    bw = [r["wire"] for r in basis]
    lines += [macro("nsBc", sig(1e3 * bc, 3)),
              macro("nsBasisLo", sig(1e3 * min(bw), 3)), macro("nsBasisHi", sig(1e3 * max(bw), 3)),
              macro("nsPlainLo", sig(min(r["wire"] for r in plain), 3)),
              macro("nsPlainHi", sig(max(r["wire"] for r in plain), 3)),
              macro("nsPlainLoPct", sig(100 * min(r["wire"] for r in plain) / plain[0]["span"], 2)),
              macro("nsPlainHiPct", sig(100 * max(r["wire"] for r in plain) / plain[0]["span"], 2)),
              macro("nsPlainFaceLo", sig(min(r["face"] for r in plain), 3)),
              macro("nsPlainFaceHi", sig(max(r["face"] for r in plain), 3)),
              macro("nsFaceLo", sig(1e3 * min(r["face"] for r in basis), 2)),
              macro("nsFaceHi", sig(1e3 * max(r["face"] for r in basis), 2)),
              macro("nsPdeLo", "$" + sig(min(r["pde"] for r in basis)) + "$"),
              macro("nsPdeHi", "$" + sig(max(r["pde"] for r in basis)) + "$"),
              macro("nsParamLo", f"{min(r['nparam'] for r in basis):,}".replace(",", "\\,")),
              macro("nsParamHi", f"{max(r['nparam'] for r in basis):,}".replace(",", "\\,")),
              macro("nsWallLo", f"{min(r['wall'] for r in basis):.0f}"),
              macro("nsWallHi", f"{max(r['wall'] for r in basis):.0f}"),
              macro("nsWeightLo", sig(1e6 * min(r["wire"] for r in wgt), 3)),
              macro("nsWeightHi", sig(1e6 * max(r["wire"] for r in wgt), 3)),
              macro("nsWeightBc", sig(1e6 * np.median([r["wire_bc"] for r in wgt]), 3))]
    (out / "netsize.tex").write_text("\n".join(lines) + "\n")
    (out / "netsize.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
