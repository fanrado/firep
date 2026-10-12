#!/usr/bin/env python3
"""Compute benchmark: least-squares fit time and time per training step for
each problem, under several ways of using the machine, run one after another
on an otherwise quiet system.

    bench.py OUT.json [--gpu cuda:0] [--quick] [--no-wait]

Problems (each in the precision the note uses):
    2D drift (float32), 2D weighting, 21 wires (float64),
    3D drift, crossed and full, 3D weighting, full, W (network float32;
    basis float64).

Execution configurations:
    CPU, 1 thread;  CPU, 16 threads;  CPU, 16 simultaneous 1-thread tasks;
    GPU, 1, 2 and 4 simultaneous tasks on one device.

Simultaneous tasks are separate processes.  Each builds its problem, warms
up (including compilation), reports ready, and waits; when all are ready they
are released together and time the same number of steps.  Before every
configuration the benchmark waits until the system is quiet (load average,
busy processes, GPU compute processes) and records what it saw.  It also
measures scaling with batch size and network width, the fit against the
number of basis columns, and single against double precision.

``bench.py --worker JSON`` runs one task (used internally).
"""
import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEMO = HERE.parent
DRIFT = str(DEMO / "configs/good-drift.yaml")
WEIGHT = str(DEMO / "configs/good-weighting.yaml")

CASES = {
    "2D drift": dict(kind="2d", config=DRIFT, sets=[], precision="float32"),
    "2D weighting (21 wires)": dict(kind="2d", config=WEIGHT, sets=["problem.weighting.electrode=w"],
                                    precision="float64"),
    "3D drift, crossed": dict(kind="3d", model="crossed", problem="drift", precision="float32"),
    "3D drift, full": dict(kind="3d", model="full3d", problem="drift", precision="float32"),
    "3D weighting, full (W)": dict(kind="3d", model="full3d", problem="w", precision="float32"),
}
CONFIGS = [  # name, device, threads per task, tasks
    ("CPU, 1 thread", "cpu", 1, 1),
    ("CPU, 16 threads", "cpu", 16, 1),
    ("CPU, 16 tasks x 1 thread", "cpu", 1, 16),
    ("GPU, 1 task", "gpu", 4, 1),
    ("GPU, 2 tasks", "gpu", 4, 2),
    ("GPU, 4 tasks", "gpu", 4, 4),
]


# ---------------------------------------------------------------------------
# one task
# ---------------------------------------------------------------------------

def make_2d(spec, device, precision, extra_sets=()):
    """firep's own 2D training step (firep.train.Trainer)."""
    import torch
    from firep import config as C, train as T
    cfg = C.load_with_overrides(spec["config"], tuple(spec.get("sets", [])) + tuple(extra_sets)
                                + (f"train.device={device}", f"train.precision={precision}"))
    geom, model, dev, dt, sol = T.build(cfg)
    tr = T.Trainer(cfg, geom, model, dev, dt)
    xy, vals = tr.sampler.surfaces(max(64, cfg.sampling.n_surface))
    t0 = time.perf_counter()
    model.baseline.warm_start(tr._t(xy), tr._t(vals))
    fit = time.perf_counter() - t0
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)

    def step():
        batch = tr.draw()
        opt.zero_grad(set_to_none=True)
        loss, _ = tr.losses(batch)
        loss.backward()
        opt.step()
    return step, dict(fit_s=fit, columns=int(model.baseline.ncols),
                      nparam=int(sum(p.numel() for p in model.net.parameters())))


def make_3d(spec, device, precision):
    """The training step of scripts/wrp3d.py: sync-free sampling, fused Adam
    on a GPU, compiled loss, network in ``precision``, basis in float64."""
    import torch
    sys.path.insert(0, str(HERE))
    import wrp3d as M
    from firep import wires3d as W
    torch.set_default_dtype(torch.float64)
    ns = argparse.Namespace(config=DRIFT, model=spec["model"], problem=spec["problem"],
                            images=16, device=device)
    t0 = time.perf_counter()
    cfg, planes, faces, prob, model, region, treg = M.build(ns)
    n_fit = max(3000, model.ncols) if prob.kind == "drift" else max(16000, 2 * model.ncols)
    model.fit(n_per=n_fit, region=region)
    fit = time.perf_counter() - t0
    G = [h * g for g in W.reciprocal_vectors(planes) for h in range(1, 5)]
    if prob.kind == "weighting":
        s = next(p for p in planes if p.name == prob.sense)
        n_s, _ = M.unit(s.a)
        G += [h * 2 * math.pi / (16 * s.pitch) * n_s for h in range(1, 5)]
    dt = {"float32": torch.float32, "float64": torch.float64}[precision]
    smp = M.Sampler3D(model, treg, device, 1, dtype=dt)
    pool = smp.surface(4000)[0]
    res = torch.zeros(len(pool), device=device, dtype=dt)
    enc = M.Encoding(G, planes, 0.5 * (faces[0] + faces[1]), 0.5 * (faces[1] - faces[0]))
    corr = M.Correction(enc, 128, 4, 30., 1e-4, faces[0], faces[1]).to(device, dt)
    opt = torch.optim.Adam(corr.parameters(), lr=1e-4, fused=device.startswith("cuda"))

    def loss_fn(col, wt, sp, sr):
        lap = corr.laplacian(col)[:, 0]
        return (wt * lap * lap).sum() / wt.sum() + 10 * ((corr(sp)[:, 0] - sr) ** 2).mean()

    lf = torch.compile(loss_fn)
    npl = len(planes)

    def step():
        col, wt = smp.collocation(4096, 4096)
        idx = torch.randint(0, len(pool), (npl * 256,), device=device, generator=smp.gen)
        loss = lf(col, wt, pool[idx], res[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return step, dict(fit_s=fit, columns=int(model.ncols),
                      nparam=int(sum(p.numel() for p in corr.net.parameters())))


def worker(job):
    import torch
    torch.set_num_threads(job["threads"])
    dev = job["device"]
    spec = job["spec"]
    if spec["kind"] == "2d":
        step, info = make_2d(spec, dev, job["precision"], job.get("sets", ()))
    else:
        step, info = make_3d(spec, dev, job["precision"])
    cuda = dev.startswith("cuda")

    def sync():
        if cuda:
            torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    for _ in range(job["warm"]):
        step()
    sync()
    info["warmup_s"] = time.perf_counter() - t0
    if cuda:
        torch.cuda.reset_peak_memory_stats(dev)
    if job.get("ready"):
        Path(job["ready"]).touch()
        while not Path(job["go"]).exists():
            time.sleep(0.01)
    t0 = time.perf_counter()
    for _ in range(job["steps"]):
        step()
    sync()
    info["step_ms"] = 1e3 * (time.perf_counter() - t0) / max(job["steps"], 1)
    info["mem_mib"] = torch.cuda.max_memory_allocated(dev) / 2 ** 20 if cuda else None
    print(json.dumps(info), flush=True)


# ---------------------------------------------------------------------------
# the quiet-system check
# ---------------------------------------------------------------------------

def snapshot():
    """Load average, processes using more than half a core right now (from a
    second ``top`` frame, not lifetime averages), GPU compute processes other
    than this one, and GPU utilisation."""
    load = os.getloadavg()[0]
    top = subprocess.run(["top", "-b", "-n", "2", "-d", "1", "-w", "200"], capture_output=True,
                         text=True).stdout
    frame = top.split("\ntop - ")[-1].splitlines()
    busy = []
    try:
        head = next(i for i, l in enumerate(frame) if l.strip().startswith("PID"))
        cols = frame[head].split()
        ipid, icpu, iuser, icmd = (cols.index(k) for k in ("PID", "%CPU", "USER", "COMMAND"))
        for l in frame[head + 1:]:
            f = l.split()
            if len(f) > icmd and float(f[icpu].replace(",", ".")) > 50.0 and int(f[ipid]) != os.getpid():
                busy.append(dict(pid=int(f[ipid]), user=f[iuser], pcpu=float(f[icpu].replace(",", ".")),
                                 comm=f[icmd]))
    except (StopIteration, ValueError):
        pass
    try:
        apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                               "--format=csv,noheader"], capture_output=True, text=True).stdout
        gpu_apps = [l.strip() for l in apps.splitlines()
                    if l.strip() and l.split(",")[0].strip() != str(os.getpid())]
        util = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu",
                               "--format=csv,noheader,nounits"],
                              capture_output=True, text=True).stdout.split()
    except FileNotFoundError:
        gpu_apps, util = [], []
    return dict(time=time.time(), load1=load, busy=busy, gpu_apps=gpu_apps,
                gpu_util=[int(u) for u in util])


def wait_quiet(log, max_load=4.0, timeout=3600):
    """Wait until nothing else uses the machine: 1-minute load below max_load (it lags: our own previous run decays slowly),
    no process above 50% CPU, no GPU compute process."""
    t0 = time.time()
    while True:
        s = snapshot()
        if s["load1"] < max_load and not s["busy"] and not s["gpu_apps"]:
            return s
        if time.time() - t0 > timeout:
            s["warning"] = "system not quiet after an hour; proceeding"
            return s
        log(dict(waiting=s))
        time.sleep(20)


# ---------------------------------------------------------------------------
# orchestration
# ---------------------------------------------------------------------------

def run_tasks(spec, device, threads, ntasks, precision, steps, warm, sets=()):
    """Run ntasks simultaneous workers and return their results."""
    with tempfile.TemporaryDirectory() as td:
        go = Path(td) / "go"
        procs = []
        for i in range(ntasks):
            job = dict(spec=spec, device=device, threads=threads, precision=precision,
                       steps=steps, warm=warm, sets=list(sets),
                       ready=str(Path(td) / f"ready{i}") if ntasks > 1 else None, go=str(go))
            env = dict(os.environ, OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads))
            procs.append(subprocess.Popen([sys.executable, __file__, "--worker", json.dumps(job)],
                                          stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                          text=True, env=env))
        if ntasks > 1:
            while not all((Path(td) / f"ready{i}").exists() for i in range(ntasks)):
                if any(p.poll() not in (None, 0) for p in procs):
                    break
                time.sleep(0.05)
            go.touch()
        out = []
        for p in procs:
            o, _ = p.communicate()
            lines = [l for l in o.splitlines() if l.startswith("{")]
            if p.returncode != 0 or not lines:
                raise RuntimeError(f"worker failed ({p.returncode})")
            out.append(json.loads(lines[-1]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?")
    ap.add_argument("--gpu", default="cuda:0")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--worker", default=None)
    ap.add_argument("--no-wait", action="store_true", help="skip the quiet-system check")
    ap.add_argument("--only", default=None,
                    help="re-run only the problems whose name contains this, merging into OUT")
    a = ap.parse_args()
    if a.worker:
        worker(json.loads(a.worker))
        return
    import torch
    cpu = next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), "")
    res = dict(host=dict(cpu=cpu, ncpu=os.cpu_count(), gpu=torch.cuda.get_device_name(0),
                         torch=torch.__version__),
               rows=[], precision=[], batch=[], width=[], fit=[], monitor=[])
    if a.only:
        res = json.loads(Path(a.out).read_text())
        res["rows"] = [r for r in res["rows"] if a.only not in r["case"]]
        res["precision"] = [r for r in res["precision"] if a.only not in r["case"]]

    def log(x):
        print(json.dumps(x), flush=True)

    def save():
        Path(a.out).write_text(json.dumps(res, indent=1))

    def quiet(tag):
        s = snapshot() if a.no_wait else wait_quiet(log)
        s["tag"] = tag
        res["monitor"].append(s)
        return s

    gs, cs1, cs = (20, 3, 5) if a.quick else (300, 20, 40)   # timed steps: GPU, CPU 1 thread, CPU

    def nsteps(device, threads):
        return gs if device != "cpu" else (cs1 if threads == 1 else cs)

    # Problems x configurations.
    for case, spec in CASES.items():
        if a.only and a.only not in case:
            continue
        for name, dev, threads, ntasks in CONFIGS:
            device = a.gpu if dev == "gpu" else "cpu"
            snap = quiet(f"{case} | {name}")
            t0 = time.time()
            out = run_tasks(spec, device, threads, ntasks, spec["precision"],
                            nsteps(device, threads), 5 if dev == "gpu" else 2)
            step = sum(o["step_ms"] for o in out) / len(out)
            r = dict(case=case, config=name, device=dev.upper(), threads=threads, tasks=ntasks,
                     precision=spec["precision"], step_ms=step,
                     step_ms_max=max(o["step_ms"] for o in out),
                     throughput=1e3 * ntasks / step,            # steps per second, all tasks
                     fit_s=out[0]["fit_s"], warmup_s=out[0]["warmup_s"],
                     columns=out[0]["columns"], nparam=out[0]["nparam"],
                     mem_mib=out[0]["mem_mib"], wall_s=time.time() - t0,
                     load_before=snap["load1"])
            res["rows"].append(r)
            log(r)
            save()

    # Single against double precision: GPU, 1 task, and CPU, 16 threads.
    for case in ("2D drift", "3D weighting, full (W)"):
        if a.only and a.only not in case:
            continue
        for prec in ("float32", "float64"):
            for dev, threads in (("gpu", 4), ("cpu", 16)):
                device = a.gpu if dev == "gpu" else "cpu"
                quiet(f"precision {case} {prec} {dev}")
                out = run_tasks(CASES[case], device, threads, 1, prec, nsteps(device, threads), 3)
                r = dict(case=case, device=dev.upper(), threads=threads, precision=prec,
                         step_ms=out[0]["step_ms"])
                res["precision"].append(r)
                log(r)
    save()

    if a.only:
        res["rows"].sort(key=lambda r: list(CASES).index(r["case"]))
        res["monitor_after"] = snapshot()
        save()
        return

    # Scaling with the collocation batch and network width (2D drift, float32).
    spec = CASES["2D drift"]
    for nb in (1024, 4096, 16384, 65536):
        for dev, threads in (("gpu", 4), ("cpu", 16), ("cpu", 1)):
            device = a.gpu if dev == "gpu" else "cpu"
            quiet(f"batch {nb} {dev} {threads}")
            out = run_tasks(spec, device, threads, 1, "float32", nsteps(device, threads), 3,
                            sets=[f"sampling.n_bulk={nb}", f"sampling.n_near={nb}"])
            r = dict(batch=2 * nb, device=dev.upper(), threads=threads, step_ms=out[0]["step_ms"])
            res["batch"].append(r)
            log(r)
    for h in (32, 128, 512):
        for dev, threads in (("gpu", 4), ("cpu", 16), ("cpu", 1)):
            device = a.gpu if dev == "gpu" else "cpu"
            quiet(f"width {h} {dev} {threads}")
            out = run_tasks(spec, device, threads, 1, "float32", nsteps(device, threads), 3,
                            sets=[f"model.hidden={h}"])
            r = dict(hidden=h, device=dev.upper(), threads=threads, step_ms=out[0]["step_ms"])
            res["width"].append(r)
            log(r)
    save()

    # Least-squares fit against basis size: 2D weighting cells of N wires.
    wspec = CASES["2D weighting (21 wires)"]
    for nw in (5, 21, 41, 81):
        half = 0.5 * nw * 4.71
        sets = [f"domain.bounds.x=[{-half},{half}]"] + \
               [f"electrodes.{i}.lattice.count={nw}" for i in range(4)]
        for threads in (1, 16):
            quiet(f"fit {nw} wires, {threads} threads")
            out = run_tasks(wspec, "cpu", threads, 1, "float64", 0, 0, sets=sets)
            r = dict(wires=nw, threads=threads, fit_s=out[0]["fit_s"], columns=out[0]["columns"])
            res["fit"].append(r)
            log(r)
    res["monitor_after"] = snapshot()
    save()


if __name__ == "__main__":
    main()
