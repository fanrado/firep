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
    ap.add_argument("--charged", default=None, help="directory of chargeup.py scan results")
    a = ap.parse_args()
    r = json.loads(Path(a.param).read_text())
    out = Path(a.figdir)
    # charged scans (finite volumes, uniform permittivity): rows like param.py's
    ch = {}
    if a.charged:
        cd = Path(a.charged)
        for key, par, vals, conv in (("scan_w", "vw", [row["v"] for row in r["scan_w"]], "v"),
                                     ("scan_v", "vv", [row["v"] for row in r["scan_v"]], "v"),
                                     ("scan_r", "r", [row["R"] for row in r["scan_r"]], "R")):
            rows = []
            for f in sorted(cd.glob(f"lar-e500-{par}*.json")):
                j = json.loads(f.read_text())
                x = {"vw": j["vw"], "vv": j["vv"], "r": j["radius"]}[par]
                rows.append({conv: x, "landing": j["landing_after"], "before": j["landing_before"]})
            ch[key] = sorted(rows, key=lambda row: row[conv])
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6))
    for ax, key, xl in ((axs[0], "scan_w", "$V_W$ [V]"), (axs[1], "scan_v", "$V_V$ [V]"),
                        (axs[2], "scan_r", "hole radius [mm]")):
        rows = r[key]
        xs = [row["R"] if key == "scan_r" else row["v"] for row in rows]
        for lab in ("w", "v", "u", "shield", "fr4"):
            ys = [row["landing"].get(lab, 0.0) for row in rows]
            if max(ys) > 0:
                ax.plot(xs, ys, "o-", color=COL[lab], ms=3, label=lab if lab in ("shield", "fr4") else lab.upper())
            if ch.get(key):
                xc = [row["R"] if key == "scan_r" else row["v"] for row in ch[key]]
                yc = [row["landing"].get(lab, 0.0) for row in ch[key]]
                if max(yc) > 0:
                    ax.plot(xc, yc, "s--", color=COL[lab], ms=2.5, lw=0.9, alpha=0.8)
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
    if ch:
        tw = [row for row in ch.get("scan_w", []) if row["landing"].get("w", 0) >= 99.0]
        L.append(macro("paCWmin", f"{min(row['v'] for row in tw):.0f}" if tw else "--"))
        tv = [row for row in ch.get("scan_v", []) if row["landing"].get("w", 0) >= 99.0]
        L.append(macro("paCVmax", f"{max(row['v'] for row in tv):.0f}" if tv else "--"))
        L.append(macro("paCVmin", f"{min(row['v'] for row in tv):.0f}" if tv else "--"))
        for row in ch.get("scan_r", []):
            tag = {1.0: "A", 1.125: "B", 1.25: "C", 1.375: "D"}[row["R"]]
            L.append(macro(f"paCR{tag}W", f"{row['landing'].get('w', 0):.1f}"))
            L.append(macro(f"paCBR{tag}W", f"{row['before'].get('w', 0):.1f}"))
        for row in ch.get("scan_w", []):
            if row["v"] in (100, 300, 600):
                tag = {100: "Hundred", 300: "ThreeHundred", 600: "SixHundred"}[row["v"]]
                L += [macro(f"paCW{tag}", f"{row['landing'].get('w', 0):.1f}"),
                      macro(f"paCBW{tag}", f"{row['before'].get('w', 0):.1f}")]
    (out / "param.tex").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
