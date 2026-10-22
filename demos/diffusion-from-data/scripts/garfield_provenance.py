#!/usr/bin/env python3
"""Which Garfield run produced wire-cell-data's garfield-sbnd-v1?

    garfield_provenance.py OUT.json [--build DIR]

Compares every path of garfield-sbnd-v1 against the Garfield outputs of
Yichen Li's SBND decks (copy in /nfs/data/1/bviren/garfield-yichen):

sbnd_run/   cell_sbnd_run.gar + signal_sbnd_run.gar (2022-04-15): Y +430 V,
            21 readout wires per plane, 6 track positions (0..1.5 mm).
sbnd/       cell_sbnd.gar + signal_sbnd.gar (2016-05-12): Y +500 V, 7
            readout wires per plane (a..g at -9..9 mm), 6 track positions.

Garfield writes, per wire, a "Direct signal" (non-zero only on the wire that
collects the electron) and a "Cross-talk" signal (the current induced on
every other wire); the response is their sum.  Pitch position = wire x
minus track x.  One global scale per plane is fitted (it is the unit
conversion, uA -> Wire-Cell units, times Garfield's charge normalisation).
"""
import argparse
import bz2
import glob
import json
import re
from pathlib import Path

import numpy as np

BUILD = "/nfs/data/1/bviren/garfield-yichen/yichen/garfield-build"
WCT = "/home/bviren/dune/xerosere/reference/wire-cell-data/garfield-sbnd-v1.json.bz2"
WIRE = re.compile(r"Wire\s+(\d+) with label (\S+) at \(x,y\)=\(([-\d.E+]+),([-\d.E+]+)\)")
NUM = re.compile(r"[-+]?\d\.\d+E[-+]\d+")


def parse(path):
    """Garfield SPICE-format signal file -> list of (title, wires, values)."""
    out, cur = [], None
    for line in open(path, errors="replace"):
        if line.startswith("%") and "SIGNAL" in line:
            if cur:
                out.append(cur)
            cur = [line.strip(), [], []]
            continue
        if cur is None:
            continue
        m = WIRE.search(line)
        if m:
            cur[1].append((int(m.group(1)), m.group(2), float(m.group(3)), float(m.group(4))))
        elif line.startswith(" +"):
            nums = NUM.findall(line)
            if len(nums) == 2:
                cur[2].append(float(nums[1]))
    if cur:
        out.append(cur)
    return [(t, w, np.array(v)) for t, w, v in out]


def wct_paths():
    d = json.load(bz2.open(WCT))["FieldResponse"]
    out = {}
    for ip, nm in enumerate("UVY"):
        pl = d["planes"][ip]["PlaneResponse"]
        out[nm] = {round(p["PathResponse"]["pitchpos"], 2): np.array(p["PathResponse"]["current"]["array"]["elements"])
                   for p in pl["paths"]}
    return out, dict(origin=d["origin"], period=d["period"], speed=d["speed"], tstart=d["tstart"])


def compare(sigs, W):
    res = {}
    for nm in "UVY":
        keys = sorted(k for k in sigs[nm] if k in W[nm])
        if not keys:
            res[nm] = dict(matched=0, total=len(W[nm]))
            continue
        a = np.concatenate([sigs[nm][k] for k in keys])
        b = np.concatenate([W[nm][k] for k in keys])
        s = float((a @ b) / (a @ a))
        worst = max(float(np.max(np.abs(s * sigs[nm][k] - W[nm][k])) / np.max(np.abs(W[nm][k])))
                    for k in keys)
        res[nm] = dict(matched=len(keys), total=len(W[nm]), scale=s, worst=worst)
    return res


def run_2022(build):
    sigs = {n: {} for n in "UVY"}
    for f in glob.glob(f"{build}/sbnd_run/*_[UVY].dat"):
        p = float(Path(f).name.split("_")[0])            # track x [mm]
        nm = f[-5]
        for _, wires, v in parse(f):
            if len(wires) == 1 and len(v) == 1000:
                k = round(wires[0][2] * 10.0 - p, 2)     # wire x (cm -> mm) - track x
                sigs[nm][k] = sigs[nm].get(k, 0) + v
    return sigs


def run_2016(build):
    sigs = {n: {} for n in "UVY"}
    for f in glob.glob(f"{build}/sbnd/sbnd_*_[UVY][1-7].dat"):
        b = Path(f).stem.split("_")
        p, nm, j = float(b[1]), b[2][0], int(b[2][1])
        X = -9.0 + 3.0 * (j - 1)                         # wires a..g at -0.9..0.9 cm
        for _, wires, v in parse(f):
            if len(v) == 1000:
                k = round(X - p, 2)
                sigs[nm][k] = sigs[nm].get(k, 0) + v
    return sigs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--build", default=BUILD)
    a = ap.parse_args()
    W, meta = wct_paths()
    res = dict(wct=WCT, wct_meta=meta,
               decks={"2022 sbnd_run (cell_sbnd_run.gar)": compare(run_2022(a.build), W),
                      "2016 sbnd (cell_sbnd.gar)": compare(run_2016(a.build), W)})
    print(json.dumps(res, indent=1))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
