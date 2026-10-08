#!/usr/bin/env python3
"""Check steps 1 and 2 of X. Ning's PDHD-APA1 recipe against the repository.

    garfield_repro.py OURS.npz REF.tar.gz OURS_FR.json.bz2 REF_FR.json.bz2 OUT.json

1. Our deck writer's six paths (garfield_run.py) against her Garfield
   tarball, .dat by .dat.
2. convert-garfield (patched) on our tarball against the toolkit's
   np04hd-garfield-6paths-mcmc-bestfit, path by path.
3. garfield_tools.tune on our table, delayed and scaled as convert-garfield
   does, against the same file: the tune is understood.
4. Facts the README leaves implicit: Garfield's charge per electron (the
   reason for -n), that the gas has no diffusion (a nodiffusion run is
   identical), and Garfield's numerical precision (the same cell with the rows
   in reverse order).
"""
import bz2
import json
import sys
import tarfile

import numpy as np

import garfield_run as GR
import garfield_tools as G


def ref_table(tgz):
    out = {}
    with tarfile.open(tgz) as tf:
        for m in tf.getmembers():
            if m.name.endswith(".dat"):
                tag, pl = m.name.rsplit("/", 1)[-1][:-4].split("_")
                out[(float(tag), {"U": "u", "V": "v", "Y": "w"}[pl])] = GR.parse_dat(
                    tf.extractfile(m).read().decode())
    return out


def fr_paths(path):
    fr = json.load(bz2.open(path))["FieldResponse"]
    out = {}
    for ip, pl in enumerate(fr["planes"]):
        for p in pl["PlaneResponse"]["paths"]:
            p = p["PathResponse"]
            out[(ip, round(p["pitchpos"], 4))] = np.array(p["current"]["array"]["elements"])
    return out


def rel(a, b):
    return float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-300))


def main():
    ours, ref_tgz, our_fr, ref_fr, out = sys.argv[1:6]
    tab = G.load(ours)
    res = {}

    ref = ref_table(ref_tgz)
    worst = 0.0
    for k, x in enumerate(tab["impact"]):
        for j, pl in enumerate("uvw"):
            r = ref[(round(float(x), 3), pl)]
            a = np.array([r[w][2] for w in sorted(r)]) / GR.E_PER_US_IN_UA
            worst = max(worst, rel(tab["current"][j, :, k], a))
    res["dat_max_rel_diff"] = worst

    A, B = fr_paths(our_fr), fr_paths(ref_fr)
    res["fr_paths"] = len(B)
    res["fr_same_keys"] = sorted(A) == sorted(B)
    res["fr_max_rel_diff"] = max(rel(A[k], B[k]) for k in B)

    tuned = G.tune(tab)
    nd = G.DELAY
    worst = 0.0
    for k, x in enumerate(tab["impact"]):
        for j in range(3):
            # central wire, region 0: pitchpos = -impact
            c = B[(j, round(-float(x), 4))]
            mine = np.concatenate((np.zeros(nd), tuned["current"][j, 10, k, :-nd])) * G.NORM
            s = np.dot(c, mine) / np.dot(mine, mine)
            worst = max(worst, rel(c / s, mine))
    res["tune_max_rel_diff"] = worst
    res["tune_start_us_after_launch"] = (G.TUNE_BEST[4] - nd) * float(tab["time"][1] - tab["time"][0])

    t = tab["time"]
    q = tab["current"].sum(-1) * (t[1] - t[0])
    col = [q[1, 10, k] for k in range(4)] + [q[2, 10, 4]]
    res["garfield_charge_per_electron"] = [float(-c) for c in col]
    res["norm_inverse"] = 1.0 / G.NORM

    nodiff = GR.run_table(tab["impact"], diffusion=False, jobs=6)
    res["nodiffusion_max_rel_diff"] = rel(nodiff["current"], tab["current"])
    saved = GR.PLANES
    GR.PLANES = saved[::-1]
    try:
        rev = GR.run_table(tab["impact"], jobs=6)
    finally:
        GR.PLANES = saved
    res["row_order_rel_diff_by_path"] = {
        f"{pl}{x:.3f}": rel(rev["current"][j, :, k], tab["current"][j, :, k])
        for j, pl in enumerate("uvw") for k, x in enumerate(tab["impact"])}
    res["row_order_max_rel_diff"] = max(res["row_order_rel_diff_by_path"].values())
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "row_order_rel_diff_by_path"}, indent=1))


if __name__ == "__main__":
    main()
