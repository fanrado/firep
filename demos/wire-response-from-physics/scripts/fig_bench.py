#!/usr/bin/env python3
"""Compute-performance tables and scaling plots from scripts/bench.py (and
scripts/bench_overhead.py) output.

    fig_bench.py BENCH.json FIGDIR [--overhead OVERHEAD.json]

Writes FIGDIR/bench.tex (table rows as macros, host and monitoring facts,
scaling exponents) and bench.pdf.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from style import plt, SERIES, INK, macro

STEPS = {"drift": 20000, "weighting": 6000}
CFG = ["CPU, 1 thread", "CPU, 16 threads", "CPU, 16 tasks x 1 thread",
       "GPU, 1 task", "GPU, 2 tasks", "GPU, 4 tasks"]
SHORT = {"2D drift": "2D drift", "2D weighting (21 wires)": "2D weighting",
         "3D drift, crossed": "3D drift, crossed", "3D drift, full": "3D drift, full",
         "3D weighting, full (W)": "3D weighting, full"}


def g(x):
    return f"{x:.3g}" if x < 1000 else f"{x:.0f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bench")
    ap.add_argument("figdir")
    ap.add_argument("--overhead", default=None)
    a = ap.parse_args()
    b = json.loads(Path(a.bench).read_text())
    out = Path(a.figdir)
    lines = []
    cases = list(dict.fromkeys(r["case"] for r in b["rows"]))

    def row(case, cfg):
        return next(r for r in b["rows"] if r["case"] == case and r["config"] == cfg)

    step_rows, thr_rows, fit_rows = [], [], []
    for c in cases:
        rs = [row(c, k) for k in CFG]
        step_rows.append(SHORT[c] + " & " + " & ".join(g(r["step_ms"]) for r in rs) + " \\\\")
        base = rs[0]["throughput"]
        thr_rows.append(SHORT[c] + " & " + " & ".join(
            f"{r['throughput']:.3g} ({r['throughput'] / base:.0f}$\\times$)" if r is not rs[0]
            else f"{r['throughput']:.3g}" for r in rs) + " \\\\")
        n = STEPS["weighting" if "weighting" in c else "drift"]
        gpu, c16 = row(c, "GPU, 1 task"), row(c, "CPU, 16 threads")
        fit_rows.append(f"{SHORT[c]} & {rs[0]['precision'][5:]} & {rs[0]['columns']} & "
                        f"{g(rs[0]['fit_s'])} & {g(c16['fit_s'])} & {g(gpu['fit_s'])} & "
                        f"{g(gpu['warmup_s'])} & "
                        + f"{n:,}".replace(",", "\\,")
                        + f" & {(c16['fit_s'] + n * c16['step_ms'] / 1e3) / 60:.2g} & "
                        f"{(gpu['fit_s'] + n * gpu['step_ms'] / 1e3) / 60:.2g} \\\\")
    lines += ["\\newcommand{\\benchStepRows}{" + "\n".join(step_rows) + "}",
              "\\newcommand{\\benchThroughRows}{" + "\n".join(thr_rows) + "}",
              "\\newcommand{\\benchFitRows}{" + "\n".join(fit_rows) + "}"]
    h = b["host"]
    lines += [macro("benchCpu", h["cpu"]), macro("benchNcpu", str(h["ncpu"])),
              macro("benchGpu", h["gpu"]), macro("benchTorch", h["torch"].split("+")[0])]

    # Headline ratios, per problem.
    for c, tag in (("2D drift", "Drift"), ("2D weighting (21 wires)", "Weight"),
                   ("3D weighting, full (W)", "ThreeW"), ("3D drift, full", "ThreeD")):
        r1, r16, rt = row(c, "CPU, 1 thread"), row(c, "CPU, 16 threads"), row(c, "CPU, 16 tasks x 1 thread")
        g1, g2, g4 = row(c, "GPU, 1 task"), row(c, "GPU, 2 tasks"), row(c, "GPU, 4 tasks")
        lines += [macro(f"bench{tag}Threads", f"{r1['step_ms'] / r16['step_ms']:.1f}"),
                  macro(f"bench{tag}Tasks", f"{rt['throughput'] / r1['throughput']:.1f}"),
                  macro(f"bench{tag}GpuOne", f"{r1['step_ms'] / g1['step_ms']:.0f}"),
                  macro(f"bench{tag}GpuSixteen", f"{r16['step_ms'] / g1['step_ms']:.1f}"),
                  macro(f"bench{tag}GpuTasks", f"{g1['throughput'] / rt['throughput']:.1f}"),
                  macro(f"bench{tag}GpuTwo", f"{g2['throughput'] / g1['throughput']:.2f}"),
                  macro(f"bench{tag}GpuFour", f"{g4['throughput'] / g1['throughput']:.2f}"),
                  macro(f"bench{tag}Mem", f"{g1['mem_mib']:.0f}")]
    for c, tag in (("2D drift", "Drift"), ("3D weighting, full (W)", "ThreeW")):
        for dev in ("GPU", "CPU"):
            s = {p["precision"]: p["step_ms"] for p in b["precision"]
                 if p["case"] == c and p["device"] == dev}
            lines.append(macro(f"benchDouble{tag}{dev.capitalize()}", f"{s['float64'] / s['float32']:.1f}"))

    # Monitoring summary.
    mon = b["monitor"]
    loads = [m["load1"] for m in mon]
    lines += [macro("benchLoadMax", f"{max(loads):.1f}"), macro("benchLoadMed", f"{np.median(loads):.1f}"),
              macro("benchNquiet", str(len(mon))),
              macro("benchNnotQuiet", str(sum(1 for m in mon if m.get("warning"))))]

    # ---- figure ---------------------------------------------------------------
    fig, axs2 = plt.subplots(2, 2, figsize=(7.2, 5.2))
    axs = axs2.flat
    labels = {("GPU", 4): "GPU", ("CPU", 16): "CPU, 16 threads", ("CPU", 1): "CPU, 1 thread"}
    for k, key, xl in ((0, "batch", "collocation points per step"),
                       (1, "width", "hidden units per layer (4 layers)")):
        ax = axs[k]
        for i, (dev, th) in enumerate(labels):
            rs = [r for r in b[key] if r["device"] == dev and r["threads"] == th]
            xs = np.array([r["batch" if key == "batch" else "hidden"] for r in rs], float)
            ys = np.array([r["step_ms"] for r in rs])
            ax.loglog(xs, ys, "o-", color=SERIES[i], ms=4, label=labels[dev, th])
            slope = np.polyfit(np.log(xs[-2:]), np.log(ys[-2:]), 1)[0]
            lines.append(macro(f"bench{key.capitalize()}Slope{dev.capitalize()}{'One' if th == 1 else ''}",
                               f"{slope:.1f}"))
        ax.set_xlabel(xl)
        ax.set_ylabel("ms per step")
        ax.set_title("2D drift, float32", color=INK, fontsize=8.5)
        ax.legend(fontsize=7)
    ax = axs[2]
    for i, th in enumerate((1, 16)):
        rs = [r for r in b["fit"] if r["threads"] == th]
        cols = np.array([r["columns"] for r in rs], float)
        secs = np.array([r["fit_s"] for r in rs])
        ax.loglog(cols, secs, "o-", color=SERIES[i + 1], ms=4,
                  label=f"2D, {th} thread{'s' if th > 1 else ''}")
        if th == 16:
            lines.append(macro("benchFitSlope",
                               f"{np.polyfit(np.log(cols[-2:]), np.log(secs[-2:]), 1)[0]:.1f}"))
            for r in rs:
                nm = {5: "Five", 21: "TwentyOne", 41: "FortyOne", 81: "EightyOne"}[r["wires"]]
                lines.append(macro(f"benchFitWires{nm}", f"{r['fit_s']:.2g}"))
    r3 = [r for r in b["rows"] if r["case"].startswith("3D") and r["config"] == "CPU, 16 threads"]
    ax.loglog([r["columns"] for r in r3], [r["fit_s"] for r in r3], "s", color=SERIES[3], ms=5,
              label="3D, 16 threads")
    ax.set_xlabel("basis columns")
    ax.set_ylabel("least-squares fit [s]")
    ax.set_title("fit, float64", color=INK, fontsize=8.5)
    ax.legend(fontsize=7)

    ax = axs[3]
    if a.overhead:
        ov = json.loads(Path(a.overhead).read_text())
        th = np.array([r["threads"] for r in ov["threads"]], float)
        ms = np.array([r["step_ms"] for r in ov["threads"]])
        ax.loglog(th, ms, "o-", color=SERIES[1], ms=4, label="CPU")
        gpu = next(r["step_ms"] for r in ov["variants"]
                   if r["device"] == "GPU" and r["variant"] == "+ compiled loss")
        ax.axhline(gpu, color=SERIES[0], ls="--", lw=1, label="GPU")
        ax.set_xlabel("CPU threads")
        ax.set_ylabel("ms per step")
        ax.set_title("3D step (compiled, float32)", color=INK, fontsize=8.5)
        ax.legend(fontsize=7)
        rows = []
        for v in dict.fromkeys(r["variant"] for r in ov["variants"]):
            def get_v(dev, t):
                return next(r["step_ms"] for r in ov["variants"]
                            if r["variant"] == v and r["device"] == dev and r["threads"] == t)
            rows.append(f"{v} & {get_v('GPU', 16):.3g} & {get_v('CPU', 16):.3g} & {get_v('CPU', 1):.3g} \\\\")
        lines.append("\\newcommand{\\overheadRows}{" + "\n".join(rows) + "}")
        c1 = next(r["step_ms"] for r in ov["threads"] if r["threads"] == 1)
        c16 = next(r["step_ms"] for r in ov["threads"] if r["threads"] == 16)
        best = min(ov["threads"], key=lambda r: r["step_ms"])
        g0 = next(r["step_ms"] for r in ov["variants"]
                  if r["device"] == "GPU" and r["variant"] == "as first written")
        lines += [macro("ovGpu", f"{gpu:.2g}"), macro("ovGpuFirst", f"{g0:.2g}"),
                  macro("ovGpuGain", f"{g0 / gpu:.1f}"),
                  macro("ovCpuOne", f"{c1:.0f}"), macro("ovCpuSixteen", f"{c16:.0f}"),
                  macro("ovCpuBest", f"{best['step_ms']:.0f}"),
                  macro("ovCpuBestThreads", str(best["threads"])),
                  macro("ovThreadGain", f"{c1 / c16:.1f}"),
                  macro("ovSpeedupOne", f"{c1 / gpu:.0f}"),
                  macro("ovSpeedupBest", f"{best['step_ms'] / gpu:.0f}"),
                  macro("ovWarm", f"{max(r['warmup_s'] for r in ov['variants'] if r['variant'] == '+ compiled loss'):.0f}")]
    else:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out / "bench.pdf")
    (out / "bench.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
