#!/usr/bin/env python3
"""Compute-performance tables from scripts/bench.py output.

    fig_bench.py BENCH.json FIGDIR

Writes FIGDIR/bench.tex: \\benchStepRows (time per iteration, task x
configuration), \\benchThroughRows (iterations per second summed over the
simultaneous tasks, and relative to one CPU thread), host and monitoring
facts, and headline ratios.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from style import macro

CFG = ["CPU, 1 thread", "CPU, 16 threads", "CPU, 16 tasks x 1 thread",
       "GPU, 1 task", "GPU, 2 tasks", "GPU, 4 tasks"]
LABEL = {"2D fit": "2D fit iteration", "3D fit": "3D fit iteration", "3D FV": "3D FV iteration",
         "2D SIREN": "2D SIREN step", "3D SIREN": "3D SIREN step"}
TAG = {"2D fit": "TwoFit", "3D fit": "ThreeFit", "3D FV": "Fv", "2D SIREN": "TwoSiren", "3D SIREN": "ThreeSiren"}


def ratio(x):
    return f"{x:.1f}" if x < 10 else f"{x:.0f}"


def g(x):
    return f"{x:.3g}" if x < 1000 else f"{x:.0f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bench")
    ap.add_argument("figdir")
    a = ap.parse_args()
    b = json.loads(Path(a.bench).read_text())
    rows = b["rows"]
    tasks = list(dict.fromkeys(r["task"] for r in rows))

    def get(t, c):
        return next((r for r in rows if r["task"] == t and r["config"] == c and "error" not in r), None)

    def failed(t, c):
        r = next((r for r in rows if r["task"] == t and r["config"] == c and "error" in r), None)
        return None if r is None else ("memory" if "out of memory" in r["error"].lower() else "failed")

    def blank(t, c):
        f = failed(t, c)
        return "--" if f is None else f"\\emph{{{f}}}"

    step_rows, thr_rows, L = [], [], []
    for t in tasks:
        rs = [get(t, c) for c in CFG]
        step_rows.append(LABEL[t] + " & " + " & ".join(g(r["step_ms"]) if r else blank(t, c) for r, c in zip(rs, CFG)) + " \\\\")
        base = rs[0]["throughput"]
        thr_rows.append(LABEL[t] + " & " + " & ".join(
            (blank(t, c) if r is None else (g(r['throughput']) if r is rs[0]
                                      else f"{g(r['throughput'])} ({ratio(r['throughput'] / base)}$\\times$)"))
            for r, c in zip(rs, CFG)) + " \\\\")
        r1, r16, g1 = rs[0], rs[1], rs[3]
        T = TAG[t]
        L += [macro(f"bn{T}Threads", f"{r1['step_ms'] / r16['step_ms']:.1f}"),
              macro(f"bn{T}GpuOne", f"{r1['step_ms'] / g1['step_ms']:.0f}"),
              macro(f"bn{T}GpuSixteen", f"{r16['step_ms'] / g1['step_ms']:.1f}"),
              macro(f"bn{T}GpuMs", g(g1["step_ms"])), macro(f"bn{T}CpuMs", g(r16["step_ms"]))]
        if rs[2]:
            L.append(macro(f"bn{T}Tasks", f"{rs[2]['throughput'] / r1['throughput']:.1f}"))
        if rs[4]:
            L.append(macro(f"bn{T}GpuTwo", f"{rs[4]['throughput'] / g1['throughput']:.2f}"))
        if rs[5]:
            L.append(macro(f"bn{T}GpuFour", f"{rs[5]['throughput'] / g1['throughput']:.2f}"))
        if g1.get("mem_mib"):
            L.append(macro(f"bn{T}Mem", f"{g1['mem_mib']:.0f}"))
        if g1.get("restart_ms"):
            L += [macro(f"bn{T}RestartGpu", g(g1["restart_ms"])), macro(f"bn{T}RestartCpu", g(r1["restart_ms"]))]
        if g1.get("unknowns"):
            L.append(macro(f"bn{T}Unknowns", f"{g1['unknowns']:,}".replace(",", "\\,")))
    L += ["\\newcommand{\\benchStepRows}{" + "\n".join(step_rows) + "}",
          "\\newcommand{\\benchThroughRows}{" + "\n".join(thr_rows) + "}"]
    h = b["host"]
    mon = b["monitor"]
    L += [macro("benchCpu", h["cpu"]), macro("benchNcpu", str(h["ncpu"])), macro("benchGpu", h["gpu"]),
          macro("benchTorch", h["torch"].split("+")[0]), macro("benchNquiet", str(len(mon))),
          macro("benchLoadMax", f"{max(m['load1'] for m in mon):.1f}"),
          macro("benchForeign", str(sum(len(m["busy"]) + len(m["gpu_apps"]) for m in mon)))]
    (Path(a.figdir) / "bench.tex").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
