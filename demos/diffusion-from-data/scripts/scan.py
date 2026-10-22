#!/usr/bin/env python3
"""Pulse widths against drift distance for every truth response, method and
width estimator, and the D_L each analysis method extracts.

    scan.py OUT.json --truth NAME=SPEC ... [--sp NAME=SPEC ...]
                     [--dl 4.0] [--dt 8.8] [--temperature 88.4] [--incell]

SPEC is ``garfield`` or an fr.py npz.  Noise-free: these are the biases of
the methods themselves.

Methods
-------
raw     method 1: widths of the raw collection ADC pulse.
sp      method 2: widths after 1D deconvolution with the response ``--sp``
        and SBND's Gaus_wide filter (exact for a uniform line source).
fwd     method 3: the analysis model B (each ``--sp``) predicts width
        against diffusion, W_B(sigma_d), for the same estimator; each
        measured width is inverted to sigma_d and sigma_d^2 is fitted
        linearly in drift time.  Done on raw and on deconvolved widths.

Each method fits sigma^2 = sigma_0^2 + (2 D_L / v^2) t_d with v the bulk
drift speed and t_d the drift time to the response plane.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import forward as F  # noqa: E402
import sbnd  # noqa: E402

LGRID = np.arange(200.0, 2001.0, 150.0)
PHASES = np.linspace(0.0, sbnd.TICK, 8, endpoint=False)
RAW_EST = ["rms", "gaus", "fwhm"]
SP_EST = ["gaus", "rms"]
SIG_GRID = np.linspace(0.0, 1.6, 33)       # us, diffusion widths for method 3


def widths_raw(fr, tr, T, est, sig=None, L=None):
    out = []
    for ph in PHASES:
        if sig is None:
            _, _, ta, a = F.waveform_ens(fr, L, tr, T, phase=ph)
        else:
            _, _, ta, a = F.waveform_ens(fr, 1000.0, tr, T, phase=ph, sig_t_override=sig)
        out.append(F.ESTIMATORS[est](ta, a) ** 2)
    return float(np.mean(out))


def widths_sp(fr, sp, tr, T, est, sig=None, L=None):
    out = []
    for ph in PHASES:
        if sig is None:
            _, _, ta, a = F.waveform_ens(fr, L, tr, T, phase=ph)
        else:
            _, _, ta, a = F.waveform_ens(fr, 1000.0, tr, T, phase=ph, sig_t_override=sig)
        q = F.deconvolve(a, sp)
        out.append(F.ESTIMATORS[est](ta, q) ** 2)
    return float(np.mean(out))


def linfit(x, y):
    A = np.column_stack((np.ones_like(x), x))
    c, *_ = np.linalg.lstsq(A, y, rcond=None)
    resid = y - A @ c
    return float(c[0]), float(c[1]), float(np.sqrt(np.mean(resid ** 2)))


def dl_from_slope(slope, v):
    return slope * v ** 2 / 2.0 / sbnd.CM2S


def invert(table_s2, w2):
    """sigma_d from a measured width^2 by monotone interpolation of the
    forward table (SIG_GRID -> width^2); extrapolates linearly in s^2."""
    s2 = SIG_GRID ** 2
    if np.all(np.diff(table_s2) > 0):
        return float(np.interp(w2, table_s2, s2, left=np.nan, right=np.nan))
    return float("nan")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out")
    ap.add_argument("--truth", nargs="+", required=True)
    ap.add_argument("--sp", nargs="+", default=["garfield=garfield"])
    ap.add_argument("--dl", type=float, default=4.0)
    ap.add_argument("--dt", type=float, default=8.8)
    ap.add_argument("--temperature", type=float, default=88.4)
    ap.add_argument("--incell", action="store_true")
    a = ap.parse_args()
    T = a.temperature
    tr = F.Transport(d_long=a.dl, d_tran=a.dt, incell=a.incell)
    truths = dict(s.split("=", 1) for s in a.truth)
    sps = dict(s.split("=", 1) for s in a.sp)
    # truths and analysis responses are kept apart: a name may mean a
    # different file in each (e.g. "garfield" = the run's Garfield response
    # as a truth, the fixed nominal one as an SP response)
    RT = {k: F.load_response(v) for k, v in truths.items()}
    RS = {k: F.load_response(v) for k, v in sps.items()}
    res = dict(dl_true=a.dl, dt_true=a.dt, temperature=T, incell=a.incell,
               L=LGRID.tolist(), sig_grid=SIG_GRID.tolist(), truths=list(truths),
               sps=list(sps), rows=[], tables={})

    # method-3 forward tables: analysis model B, raw or after SP with S
    for b in sps:
        for est in RAW_EST:
            res["tables"][f"raw/{b}/{est}"] = [widths_raw(RS[b], tr, T, est, sig=s) for s in SIG_GRID]
        for s_name in sps:
            for est in SP_EST:
                res["tables"][f"sp/{b}/{s_name}/{est}"] = [
                    widths_sp(RS[b], RS[s_name], tr, T, est, sig=s) for s in SIG_GRID]
        print(f"tables for {b} done", flush=True)

    for tname in truths:
        fr = RT[tname]
        v = F.bulk_speed(fr, tr, T)
        td = (LGRID - sbnd.RESPONSE_PLANE) / v
        series = {}
        for est in RAW_EST:
            series[("raw", est, "")] = [widths_raw(fr, tr, T, est, L=L) for L in LGRID]
        for s_name in sps:
            for est in SP_EST:
                series[("sp", est, s_name)] = [widths_sp(fr, RS[s_name], tr, T, est, L=L) for L in LGRID]
        for (meth, est, s_name), s2 in series.items():
            s0, slope, rr = linfit(td, np.array(s2))
            res["rows"].append(dict(truth=tname, method=meth, est=est, sp=s_name, s2=s2,
                                    sigma0_sq=s0, dl=dl_from_slope(slope, v), resid=rr, v=v))
            # method 3 with every analysis model B
            for b in sps:
                key = f"raw/{b}/{est}" if meth == "raw" else f"sp/{b}/{s_name}/{est}"
                tab = np.array(res["tables"][key])
                sd2 = np.array([invert(tab, w) for w in s2])
                ok = np.isfinite(sd2)
                if ok.sum() >= 3:
                    c0, sl, r3 = linfit(td[ok], sd2[ok])
                    sl0 = float((td[ok] @ sd2[ok]) / (td[ok] @ td[ok]))
                else:
                    c0 = sl = r3 = sl0 = float("nan")
                res["rows"].append(dict(truth=tname, method="fwd-" + meth, est=est, sp=s_name,
                                        model=b, sd2=sd2.tolist(), offset=c0,
                                        dl=dl_from_slope(sl, v), dl_origin=dl_from_slope(sl0, v),
                                        resid=r3, v=v))
        print(f"truth {tname}: v = {v:.4f} mm/us", flush=True)
        for r in res["rows"]:
            if r["truth"] == tname and r["method"] in ("raw", "sp"):
                print(f"  {r['method']:4s} {r['est']:5s} {r['sp']:9s} D_L {r['dl']:.3f}  "
                      f"sigma0^2 {r['sigma0_sq']:.3f}  resid {r['resid']:.4f}", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
