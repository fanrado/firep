#!/usr/bin/env python3
"""Where the time of a 3D training step goes: the step with and without
host-device synchronisation in the sampling, a fused optimiser, and a
compiled loss; and CPU thread scaling.  Run it alone on the machine.

    bench_overhead.py OUT.json [--gpu cuda:0]

The step is that of scripts/wrp3d.py (full 3D W weighting, 128x4 network,
float32, 4096 bulk + 4096 near-wire points, 1024 wire-surface points).  The
"synchronising" sampler rejects bulk points inside wires and loops until it
has enough, which makes the host wait for the device; the sync-free one
weights them 0 instead (as wrp3d.py now does).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wrp3d as M  # noqa: E402
from bench import snapshot, wait_quiet  # noqa: E402

DRIFT = str(Path(__file__).resolve().parent.parent / "configs/good-drift.yaml")
N = 4096


def setup(device):
    ns = argparse.Namespace(config=DRIFT, model="full3d", problem="w", images=16, device=device)
    cfg, planes, faces, prob, model, region, treg = M.build(ns)
    from firep import wires3d as W
    G = [h * g for g in W.reciprocal_vectors(planes) for h in range(1, 5)]
    smp = M.Sampler3D(model, treg, device, 1, dtype=torch.float32)
    pool = smp.surface(4000)[0]
    return planes, faces, G, smp, pool


def timed(device, smp, pool, planes, faces, G, sync_free, fused, compiled, n):
    dt = torch.float32
    enc = M.Encoding(G, planes, 100., 104.)
    corr = M.Correction(enc, 128, 4, 30., 1e-4, faces[0], faces[1]).to(device, dt)
    opt = torch.optim.Adam(corr.parameters(), lr=1e-4, fused=fused)
    res = torch.zeros(len(pool), device=device, dtype=dt)

    def loss_fn(col, wt, sp, sr):
        lap = corr.laplacian(col)[:, 0]
        return (wt * lap * lap).sum() / wt.sum() + 10 * ((corr(sp)[:, 0] - sr) ** 2).mean()

    lf = torch.compile(loss_fn) if compiled else loss_fn
    cuda = device.startswith("cuda")

    def step():
        if sync_free:
            col, wt = smp.collocation(N, N)
        else:
            col = torch.cat((smp.bulk(N), smp.near(N)))
            wt = torch.ones(len(col), device=device, dtype=dt)
        idx = torch.randint(0, len(pool), (1024,), device=device, generator=smp.gen)
        loss = lf(col, wt, pool[idx], res[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    t0 = time.perf_counter()
    for _ in range(10):
        step()
    if cuda:
        torch.cuda.synchronize(device)
    warm = time.perf_counter() - t0
    t0 = time.perf_counter()
    for _ in range(n):
        step()
    if cuda:
        torch.cuda.synchronize(device)
    return 1e3 * (time.perf_counter() - t0) / n, warm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--gpu", default="cuda:0")
    a = ap.parse_args()
    torch.set_default_dtype(torch.float64)
    out = dict(variants=[], threads=[], monitor=[])

    def quiet(tag):
        s = wait_quiet(lambda x: print(json.dumps(x), flush=True))
        s["tag"] = tag
        out["monitor"].append(s)
    variants = [("as first written", False, False, False), ("sync-free sampling", True, False, False),
                ("+ fused Adam", True, True, False), ("+ compiled loss", True, True, True)]
    for dev, threads, n in ((a.gpu, 16, 200), ("cpu", 16, 30), ("cpu", 1, 10)):
        torch.set_num_threads(threads)
        planes, faces, G, smp, pool = setup(dev)
        for name, sf, fu, co in variants:
            quiet(f"{name} {dev} {threads}")
            ms, warm = timed(dev, smp, pool, planes, faces, G, sf, fu, co, n)
            r = dict(device="GPU" if dev != "cpu" else "CPU", threads=threads, variant=name,
                     step_ms=ms, warmup_s=warm)
            out["variants"].append(r)
            print(json.dumps(r), flush=True)
    planes, faces, G, smp, pool = setup("cpu")
    for threads in (1, 2, 4, 8, 16, 32, 64):
        torch.set_num_threads(threads)
        quiet(f"threads {threads}")
        ms, _ = timed("cpu", smp, pool, planes, faces, G, True, True, True, 10)
        r = dict(threads=threads, step_ms=ms)
        out["threads"].append(r)
        print(json.dumps(r), flush=True)
    out["monitor_after"] = snapshot()
    Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
