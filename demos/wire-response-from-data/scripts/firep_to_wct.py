#!/usr/bin/env python3
"""Write a firep field response as a WCT FieldResponse file (.json.bz2).

    firep_to_wct.py CONFIG.yaml RESPONSE.npz OUTPUT.json.bz2 [--y-start 100]
                    [--nticks 1000] [--speed MM_PER_US] [--bin-average]

RESPONSE.npz is ``firep response`` output on the Garfield impact grid
(``response.impacts: 6``, 0 to 1/2 pitch) with ``--y-start`` at the WCT
response plane (100 mm for PDHD), and one weighting solve per plane with 21
wires.

Layout, matching the Garfield-derived files: per plane, for each wire region
n = -10..10, six paths at pitchpos (n - 1/2) p + k p/10, k = 0..5, holding the
current on the central wire.  By mirror symmetry the path at pitchpos
n p - x is firep's current on wire offset n from an electron at impact x.

With --bin-average, RESPONSE.npz holds a finer regular impact grid (e.g.
``--impacts 51``, p/100 steps) and each of the six output paths is the
trapezoid average of the current over its bin, pitchpos +- p/20, instead of
the value at one point.  Positions outside the tabulated half pitch map back
by translation and mirror symmetry: the current on wire o from an electron at
relative position r depends only on |r - o p|.

Units: WCT currents are e/ns of electron charge, firep's are e/us of induced
charge, so wct = firep / -1000.  Time starts at launch (tstart 0), sampled at
firep's tick.  Plane locations come from the firep drift CONFIG.  ``speed``
is informational in WCT simulation; by default it is the Walkowiak speed at
the config's drift field.
"""
import argparse
import bz2
import json

import numpy as np

# The layout and the symmetry handling live in firep; re-exported here for the
# scripts that import them from this file.
from firep.export import wct
from firep.export.wct import FIREP_TO_WCT, bin_average, current_at  # noqa: F401


def build(arrays, meta, nticks=None, speed=None, bin_avg=False):
    return wct.build(arrays, [str(p) for p in meta["planes"]], meta["locations"],
                     meta["y_start"], speed, nticks, bin_avg)


def main():
    import yaml
    from firep.response import walkowiak_speed

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("config", help="firep drift config the response was made with")
    ap.add_argument("response")
    ap.add_argument("output")
    ap.add_argument("--y-start", type=float, default=100.0,
                    help="launch height used for the response [mm]")
    ap.add_argument("--nticks", type=int, default=1000)
    ap.add_argument("--speed", type=float, default=None, help="[mm/us]")
    ap.add_argument("--bin-average", action="store_true",
                    help="average a fine impact grid over each path's bin")
    a = ap.parse_args()

    f = np.load(a.response, allow_pickle=False)
    meta = json.loads(str(f["metadata"]))
    cfg = yaml.safe_load(open(a.config))
    meta["locations"] = {e["name"]: e["plane"] for e in cfg["electrodes"]}
    meta["y_start"] = a.y_start
    arrays = {k: f[k] for k in ("impact", "offsets", "current", "time")}
    speed = a.speed
    if speed is None:
        e_kv_cm = cfg["bias"]["drift_field"] / 1000.0
        speed = float(walkowiak_speed(np.array([e_kv_cm]), meta["temperature_K"])[0])
    fr = build(arrays, meta, a.nticks, speed, a.bin_average)
    with bz2.open(a.output, "wt") as fp:
        json.dump(fr, fp)


if __name__ == "__main__":
    main()
