#!/usr/bin/env python3
"""Write a WCT analog simulation of laser shots in the extracted-data format.

    sim_as_real.py SIM.npz TRIGGERS.txt OUT.npz [--anode 0]
                   [--noise 3.5] [--seed 1]

Frame events 100, 101, ... of SIM.npz are the shots of TRIGGERS.txt in
order.  Each is converted to ADC (2^14 / 1.4 V), resampled (LMN) onto the
real 512 ns grid, given white noise of --noise ADC rms, and stored as
``frame_a{anode}_{trigger}`` (channels in anode order) with ``triggers``,
``timestamps`` (zero) and ``ticks`` - so analyses of real shots (e.g.
track_fit.py) run unchanged on simulation.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from rawdata import RAW_TICK, lmn_resample, sim_frame  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("sim")
    ap.add_argument("triggers")
    ap.add_argument("output")
    ap.add_argument("--anode", type=int, default=0)
    ap.add_argument("--noise", type=float, default=3.5)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    trigs = [int(x) for x in open(a.triggers).read().split()]
    sf = np.load(a.sim)
    rng = np.random.default_rng(a.seed)
    out = {}
    for i, t in enumerate(trigs):
        x, _ = sim_frame(sf, a.anode, 100 + i)
        y = lmn_resample(x, 0.5, RAW_TICK)
        out[f"frame_a{a.anode}_{t}"] = (y + a.noise * rng.standard_normal(y.shape)).astype(np.float32)
    n = y.shape[1]
    np.savez(a.output, triggers=np.array(trigs), timestamps=np.zeros(len(trigs), np.int64),
             anodes=np.array([a.anode]), ticks=np.array([0, n]), **out)


if __name__ == "__main__":
    main()
