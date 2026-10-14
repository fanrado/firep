#!/usr/bin/env python3
"""Figure and macros of the parameterised-solution study (param.py output).

    fig_param.py PARAM.json FIGDIR
"""
import argparse
import json
from pathlib import Path

import numpy as np

from style import plt, WIRE, INK, MUTED, MESH, macro, sig

COL = {"w": WIRE["w"], "v": WIRE["v"], "u": WIRE["u"], "shield": "#6e6e6e", "fr4": "black"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("param")
    ap.add_argument("figdir")
    a = ap.parse_args()
    r = json.loads(Path(a.param).read_text())
    out = Path(a.figdir)
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6))
    for ax, key, xl in ((axs[0], "scan_w", "$V_W$ [V]"), (axs[1], "scan_v", "$V_V$ [V]"),
                        (axs[2], "scan_r", "hole radius [mm]")):
        rows = r[key]
        xs = [row["R"] if key == "scan_r" else row["v"] for row in rows]
        for lab in ("w", "v", "u", "shield", "fr4"):
            ys = [row["landing"].get(lab, 0.0) for row in rows]
            if max(ys) > 0:
                ax.plot(xs, ys, "o-", color=COL[lab], ms=3, label=lab if lab in ("shield", "fr4") else lab.upper())
        ax.set_xlabel(xl)
        ax.set_ylabel("electrons landing [%]")
    axs[0].axvline(1000, color=MUTED, ls=":", lw=0.8)
    axs[1].axvline(0, color=MUTED, ls=":", lw=0.8)
    axs[2].axvline(1.25, color=MUTED, ls=":", lw=0.8)
    axs[0].legend(fontsize=6.5)
    fig.tight_layout()
    fig.savefig(out / "param.pdf")
    s = r["superposition"]
    L = [macro("paSuperMax", sig(s["max_diff"], 2)), macro("paSuperRms", sig(s["rms_diff"], 2)),
         macro("paDirectRms", sig(s["direct_rms"], 2))]

    def threshold(rows, key, lab, above=True):
        """First scanned value at which landing on ``lab`` exceeds 0.5%."""
        for row in (rows if above else rows[::-1]):
            if row["landing"].get(lab, 0.0) > 0.5:
                return row[key]
        return None
    tw = [row for row in r["scan_w"] if row["landing"].get("w", 0) >= 99.0]
    L.append(macro("paWmin", f"{min(row['v'] for row in tw):.0f}" if tw else "--"))
    tv = [row for row in r["scan_v"] if row["landing"].get("w", 0) >= 99.0]
    L.append(macro("paVmax", f"{max(row['v'] for row in tv):.0f}" if tv else "--"))
    L.append(macro("paVmin", f"{min(row['v'] for row in tv):.0f}" if tv else "--"))
    for row in r["scan_r"]:
        tag = {1.0: "A", 1.125: "B", 1.25: "C", 1.375: "D"}[row["R"]]
        L.append(macro(f"paR{tag}W", f"{row['landing'].get('w', 0):.1f}"))
    (out / "param.tex").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
