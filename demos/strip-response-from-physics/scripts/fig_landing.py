#!/usr/bin/env python3
"""Landing fractions, transit times and electron paths for the four models.

    fig_landing.py LANDDIR FIGDIR [--slices 8]

Writes FIGDIR/landing.pdf (fractions, transit-time distributions),
paths.pdf (paths through the holes, 3D models) and landing.tex.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from style import plt, SERIES, WIRE, INK, MUTED, macro, sig

LAB = {"slots": "2D aligned", "slice": "2D slices", "nofr4": "3D uniform", "fr4": "3D FR4"}
COL = {"slots": SERIES[0], "slice": SERIES[1], "nofr4": SERIES[2], "fr4": SERIES[3]}
NAME = {"slots": "Slots", "slice": "Slice", "nofr4": "Uni", "fr4": "Fr"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("landdir")
    ap.add_argument("figdir")
    ap.add_argument("--slices", type=int, default=8)
    ap.add_argument("--charged", default=None, help="chargeup.py outputs (charged boards)")
    a = ap.parse_args()
    d, out = Path(a.landdir), Path(a.figdir)
    data = {}
    for g in ("slots", "nofr4", "fr4"):
        z = np.load(d / f"{g}.npz", allow_pickle=True)
        data[g] = [z]
    data["slice"] = [np.load(d / f"slice{k}.npz", allow_pickle=True) for k in range(a.slices)]
    charged = {}
    if a.charged:
        cd = Path(a.charged)
        files = {"slots": ["slots.npz"], "slice": [f"slice{k}.npz" for k in range(a.slices)],
                 "nofr4": ["nofr4-vw1000-e500.npz"], "fr4": ["fr4-vw1000-e500.npz"]}
        for g, fs in files.items():
            if all((cd / f).exists() for f in fs):
                charged[g] = [np.load(cd / f, allow_pickle=True) for f in fs]
    L = []
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for i, g in enumerate(("slots", "slice", "nofr4", "fr4")):
        labels = np.concatenate([z["label"] for z in data[g]])
        times = np.concatenate([z["time"] for z in data[g]])
        n = len(labels)
        fr = {k: 100 * np.mean(labels == k) for k in ("w", "v", "u", "shield", "fr4", "stalled")}
        for k, v in fr.items():
            L.append(macro(f"la{NAME[g]}{'Board' if k == 'fr4' else k.capitalize()}", f"{v:.2f}"))
        w = labels == "w"
        q = np.quantile(times[w], [0.05, 0.5, 0.95])
        L += [macro(f"la{NAME[g]}TimeMed", f"{q[1]:.1f}"), macro(f"la{NAME[g]}TimeSpread", f"{q[2] - q[0]:.2f}"),
              macro(f"la{NAME[g]}N", str(n))]
        wd = 0.38 if charged else 0.6
        axs[0].bar(i - (0.2 if charged else 0), 100 - fr["w"], color=COL[g], width=wd)
        axs[0].text(i - (0.2 if charged else 0), 100 - fr["w"], f"{100 - fr['w']:.2f}", ha="center", va="bottom",
                    fontsize=6, color=INK)
        if g in charged:
            lc = np.concatenate([z["label"] for z in charged[g]])
            lb = np.concatenate([z["label_before"] for z in charged[g]])
            tc = np.concatenate([z["time"] for z in charged[g]])
            for tag, lab_ in (("C", lc), ("CB", lb)):
                for k in ("w", "v", "u", "shield", "fr4", "stalled"):
                    L.append(macro(f"la{tag}{NAME[g]}{'Board' if k == 'fr4' else k.capitalize()}",
                                   f"{100 * np.mean(lab_ == k):.2f}"))
            fc = 100 * np.mean(lc == "w")
            axs[0].bar(i + 0.2, 100 - fc, color=COL[g], width=wd, alpha=0.45, hatch="////", edgecolor=COL[g], lw=0)
            axs[0].text(i + 0.2, 100 - fc, f"{100 - fc:.2f}", ha="center", va="bottom", fontsize=6, color=INK)
            wc = lc == "w"
            if wc.any():
                qc = np.quantile(tc[wc], [0.05, 0.5, 0.95])
                L += [macro(f"laC{NAME[g]}TimeMed", f"{qc[1]:.1f}"), macro(f"laC{NAME[g]}TimeSpread", f"{qc[2] - qc[0]:.2f}")]
        tt = times[w] - np.median(times[w])
        axs[1].hist(tt, bins=np.linspace(-1.0, 2.0, 61), histtype="step", color=COL[g], label=LAB[g], density=True)
    axs[0].set_xticks(range(4), [LAB[g] for g in ("slots", "slice", "nofr4", "fr4")], fontsize=7)
    axs[0].set_ylabel("electrons not reaching W [%]")
    axs[0].set_title("from $y$ = 100 mm" + (" (hatched: boards charged up)" if charged else ""), fontsize=8.5,
                     color=INK)
    axs[1].set_xlabel("transit time to W minus the median [$\\mu$s]")
    axs[1].set_ylabel("density")
    axs[1].legend(fontsize=6.5)
    fig.tight_layout()
    fig.savefig(out / "landing.pdf")

    # paths through the anode, 3D models: side view (y vs x) and top view near W
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.4), sharey=True)
    for ax, g in zip(axs, ("nofr4", "fr4")):
        z = data[g][0]
        for p, lab in zip(z["paths"], z["path_label"]):
            p = np.asarray(p, float)
            s = p[:, 1] < 20
            ax.plot(p[s, 0], p[s, 1], lw=0.6, color=WIRE.get(str(lab), MUTED) if str(lab) != "fr4" else "black")
        for b0, b1 in ((0.0, 3.2), (13.2, 16.4)):
            ax.axhspan(b0, b1, color="#d9c27a", alpha=0.35 if g == "fr4" else 0.12, lw=0)
        ax.set_title(f"{LAB[g]}, paths below 20 mm", fontsize=8.5, color=INK)
        ax.set_xlabel("$x$ [mm]")
        ax.set_ylim(-2, 20)
    axs[0].set_ylabel("$y$ [mm]")
    fig.tight_layout()
    fig.savefig(out / "paths.pdf")
    (out / "landing.tex").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
