#!/usr/bin/env python3
"""Activation-function comparison on the aligned 2D drift problem.

    fig_activation.py RUNDIR FIGDIR

Runs: RUNDIR/act/{tanh,silu}-{basis,plain}-x4, {sine,tanh}-plain-x32, and the
sine 128x4 runs of the network-size scan (RUNDIR/size/{basis,plain}-drift-
h128-l4).  Writes FIGDIR/activation.pdf (wire and face error against step)
and activation.tex (one macro per table cell).
"""
import argparse
import json
from pathlib import Path

import numpy as np

from style import plt, SERIES, INK, MUTED, macro, sig

ACTS = {"sine": SERIES[0], "tanh": SERIES[1], "silu": SERIES[2]}
CAP = {"sine": "Sine", "tanh": "Tanh", "silu": "Silu"}


def path(rd, act, base, nh):
    if act == "sine" and nh == 4:
        return rd / "size" / f"{base}-drift-h128-l4"
    return rd / "act" / f"{act}-{base}-x{nh}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rundir")
    ap.add_argument("figdir")
    a = ap.parse_args()
    rd, out = Path(a.rundir), Path(a.figdir)
    lines = []
    runs = {}
    for act in ACTS:
        for base in ("basis", "plain"):
            for nh in (4, 32):
                p = path(rd, act, base, nh)
                if not p.with_suffix(".json").exists():
                    continue
                r = json.loads(p.with_suffix(".json").read_text())
                runs[act, base, nh] = (r, np.load(p.with_suffix(".npz")))
                face = max(r["faces"]["mesh"]["full"]["rms"], r["faces"]["cathode"]["full"]["rms"])
                k = f"ac{CAP[act]}{base.capitalize()}{'Four' if nh == 4 else 'Many'}"
                lines += [macro(k + "Wire", sig(r["wires"]["all"]["full"]["rms"], 3)),
                          macro(k + "Face", sig(face, 2)),
                          macro(k + "Pde", "$" + sig(r["pde"]["rms_scaled"], 2) + "$"),
                          macro(k + "Wall", f"{r['wall_s']:.0f}")]
    (out / "activation.tex").write_text("\n".join(lines) + "\n")

    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9), sharex=True)
    for (act, base, nh), (r, z) in runs.items():
        ls = "-" if nh == 4 else ":"
        ax = axs[0] if base == "plain" else axs[1]
        ax.loglog(z["hist_step"], z["hist_rms_surface_v"], color=ACTS[act], ls=ls, lw=1.1,
                  label=f"{act}" + ("" if nh == 4 else f", {nh} harmonics"))
    axs[0].set_title("network alone (+ linear ramp)", color=INK)
    axs[1].set_title("$B_c$ + network", color=INK)
    for ax in axs:
        ax.set_xlabel("Adam step")
    axs[0].set_ylabel("RMS wire error (training batch) [V]")
    axs[0].legend(fontsize=7)
    axs[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "activation.pdf")


if __name__ == "__main__":
    main()
