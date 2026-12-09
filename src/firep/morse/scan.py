"""Scans: many Morse cases, one summary.

A scan spec (YAML) is any of::

    base: {detector: pdhd, ...}          # defaults for every case
    grid: {variant: [aligned-2D, full-3D], sim_scheme: [wct, fine]}

    cases: [{...}, {...}]                # explicit cases (merged onto base)

    blocks: [{base:..., grid:...}, ...]  # several grids, concatenated

Outputs in ``outdir``: ``results.json`` (every case), ``summary.md`` (table),
``summary.png`` (Morse numbers per case and plane), and with ``pdfs`` one PDF
per case of every stage, with ``closure`` the closure test per case
(``closure.png``, ``closure-<n>.pdf``).
"""

from __future__ import annotations

import re
import time
from copy import deepcopy
from pathlib import Path

import numpy as np

from . import run as R


def cases_from(spec: dict) -> list[R.Case]:
    if "blocks" in spec:
        out = []
        for b in spec["blocks"]:
            bb = dict(b)
            bb["base"] = {**spec.get("base", {}), **b.get("base", {})}
            out += cases_from(bb)
        return out
    if "cases" in spec:
        return [R.Case(**{**deepcopy(spec.get("base", {})), **c}) for c in spec["cases"]]
    return R.expand(spec)


def slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_")[:90]


def run_scan(spec: dict, outdir, pdfs=False, closure=False, echo=print):
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    cases = cases_from(spec)
    rows, crow = [], []
    for i, case in enumerate(cases):
        t = time.time()
        res = R.run_case(case, keep=pdfs)
        d = res.to_dict()
        d["index"] = i
        rows.append(d)
        echo(f"[{i + 1}/{len(cases)}] {time.time() - t:5.1f}s  " + res.table().replace("\n", "\n    "))
        if pdfs:
            from . import plots as P
            P.case_pdf(res, out / f"case-{i:03d}-{slug(case.label())}.pdf")
        if closure:
            from . import closure as C
            from .plots import _mpl
            from matplotlib.backends.backend_pdf import PdfPages
            cl = C.run_closure(case, res)
            c = cl.to_dict()
            c["index"] = i
            crow.append(c)
            plt, _, _ = _mpl()
            with PdfPages(out / f"closure-{i:03d}-{slug(case.label())}.pdf") as pdf:
                for f in C.closure_figures(cl):
                    pdf.savefig(f)
                    plt.close(f)
        R.save_json(out / "results.json", dict(spec=spec, cases=rows, closure=crow))
    from . import plots as P
    P.scan_summary(rows, out / "summary.png", key_label=lambda r: f"{r['index']:2d} {r['label']}")
    (out / "summary.md").write_text(summary_md(rows, crow))
    if crow:
        closure_summary(crow, out / "closure.png")
    echo(f"wrote {out}/results.json, summary.md, summary.png" + (", closure.png" if crow else ""))
    return rows, crow


def summary_md(rows, crow=()) -> str:
    L = ["| # | case | plane | smear_long [tick] | smear_tran [pitch] | binned long | binned tran |",
         "|---|---|---|---|---|---|---|"]
    for r in rows:
        for p in r["planes"]:
            L.append(f"| {r['index']} | {r['label']} | {p['plane']} | {p['smear_long']:.3f} | "
                     f"{p['smear_tran']:.3f} | {p['binned_long']:.3f} | {p['binned_tran']:.3f} |")
    if crow:
        L += ["", "Closure (sim+SP minus splat; widths^2 of the sum over positions across the pitch; sigma_L 1 us):", "",
              "| # | plane | d long^2 [tick^2] at sigma_T 0 | ... at max sigma_T | d tran^2 [wire^2] at max sigma_T | L2 at max |",
              "|---|---|---|---|---|---|"]
        for c in crow:
            smax = max(c["sig_t"])
            sl = 1.0 if 1.0 in c["sig_l"] else c["sig_l"][len(c["sig_l"]) // 2]
            for pl in "uvw":
                rr = {r["sig_t"]: r for r in c["rows"] if r["plane"] == pl and r["sig_l"] == sl}
                if not rr:
                    continue
                L.append(f"| {c['index']} | {pl} | {rr[0.0]['d_long2']:+.3f} | {rr[smax]['d_long2']:+.3f} | "
                         f"{rr[smax]['d_tran2']:+.3f} | {rr[smax]['l2']:.3f} |")
    return "\n".join(L) + "\n"


def closure_summary(crow, path):
    """Per case and plane: longitudinal and transverse width^2 residual at
    sigma_L = 1 us and the largest sigma_T (charge spread over the pitch)."""
    from .plots import _mpl, PLANE_COLOR, INK
    plt, _, _ = _mpl()
    n = len(crow)
    fig, ax = plt.subplots(1, 2, figsize=(12, 0.32 * n + 1.8), constrained_layout=True, sharey=True)
    y = np.arange(n)[::-1]
    for a, key, unit in ((ax[0], "d_long2", "tick^2"), (ax[1], "d_tran2", "wire^2")):
        for j, pl in enumerate("uvw"):
            v0, v1 = [], []
            for c in crow:
                sl = 1.0 if 1.0 in c["sig_l"] else c["sig_l"][0]
                rr = {r["sig_t"]: r for r in c["rows"] if r["plane"] == pl and r["sig_l"] == sl}
                v0.append(rr[min(c["sig_t"])][key] if rr else np.nan)
                v1.append(rr[max(c["sig_t"])][key] if rr else np.nan)
            off = (1 - j) * 0.22
            a.scatter(v1, y + off, color=PLANE_COLOR[pl], s=26, zorder=3, edgecolor="#fcfcfb",
                      label=f"{pl.upper()} (max sigma_T)")
            a.scatter(v0, y + off, facecolor="none", edgecolor=PLANE_COLOR[pl], s=22, zorder=3,
                      label=f"{pl.upper()} (sigma_T 0)")
        a.axvline(0, color=INK, lw=0.7)
        a.set_xlabel(f"sim+SP minus splat, {key[2:]} [{unit}]")
        a.grid(axis="y", visible=False)
    ax[0].set_yticks(y)
    ax[0].set_yticklabels([f"{c['index']:2d} {c['label']}" for c in crow], fontsize=7)
    ax[1].legend(fontsize=7, loc="lower right", ncol=2)
    fig.suptitle("Closure of the Morse smearing: width^2 residuals (sigma_L 1 us)", color=INK)
    fig.savefig(path, dpi=150)
    plt.close(fig)
