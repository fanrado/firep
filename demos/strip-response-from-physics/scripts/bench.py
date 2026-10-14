#!/usr/bin/env python3
"""Compute benchmark of the strip note: one CGLS iteration of a spectral fit,
one conjugate-gradient iteration of the finite-volume solver, and one SIREN
training step, under several ways of using the machine, run one after
another on an otherwise quiet system.

    bench.py OUT.json [--gpu cuda:0] [--quick] [--no-wait]

Tasks (at the resolutions of the note):
    2D fit      : slot model, drift (h 0.0025, H 0.025 mm)
    3D fit      : uniform model, drift (h 0.025, H 0.05 mm)
    3D FV       : FR4 model, drift (finite volumes, h 0.05 mm)
    2D SIREN    : a training step on the slot model (128 x 4, float32)
    3D SIREN    : a training step on the uniform model

Configurations: CPU 1 thread; CPU 16 threads; CPU 16 simultaneous 1-thread
tasks; GPU 1, 2 and 4 simultaneous tasks.  Simultaneous tasks are separate
processes released together after warming up.  Before every configuration the
benchmark waits until the machine is quiet and records what it saw.

``bench.py --worker JSON`` runs one task (used internally).
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

TASKS = ["2D fit", "3D fit", "3D FV", "2D SIREN", "3D SIREN"]
CONFIGS = [
    ("CPU, 1 thread", "cpu", 1, 1),
    ("CPU, 16 threads", "cpu", 16, 1),
    ("CPU, 16 tasks x 1 thread", "cpu", 1, 16),
    ("GPU, 1 task", "gpu", 4, 1),
    ("GPU, 2 tasks", "gpu", 4, 2),
    ("GPU, 4 tasks", "gpu", 4, 4),
]


def make(task, device):
    """``(step, info)``: one iteration of the task, and facts about it."""
    import torch
    import pdvd as P
    torch.set_default_dtype(torch.float64)
    t0 = time.perf_counter()
    if task in ("2D fit", "3D fit"):
        model, (h, H) = ("slots", (0.0025, 0.025)) if task == "2D fit" else ("nofr4", (0.025, 0.05))
        st = P.build(model, "drift", h, H, device=device)
        info = dict(setup_s=time.perf_counter() - t0, unknowns=int(sum(int(m.sum()) for m in st.umask)),
                    grid=st.cell.n1 * st.cell.n2)
        def step(n=1):
            st.fit(iters=n, tol=0.0)
        return step, info
    # SIREN steps on a fresh fit (few iterations: only the step time matters)
    import solve as SV
    import train_siren as TS
    model, (h, H) = ("slots", (0.0025, 0.025)) if task == "2D SIREN" else ("nofr4", (0.025, 0.05))
    st = P.build(model, "drift", h, H, device=device)
    st.fit(iters=50, tol=0.0)
    two_d = st.cell.n2 == 1
    dt = torch.float32
    G = TS.lattice_vectors(st.cell, 2 * 3.14159265 / 1.5, two_d)
    enc = TS.Encoding(G, [L.y for L in st.layers], 5.1, 0.5 * (st.y_lo + st.y_hi), 0.5 * (st.y_hi - st.y_lo))
    corr = TS.Correction(enc, 128, 4, 30.0, 1.0, st.y_lo, st.y_hi).to(device, dt)
    E = torch.as_tensor(st.cell.E, device=device, dtype=dt)
    gen = torch.Generator(device=device)
    gen.manual_seed(1)
    nodes = torch.rand((200000, 3), device=device, dtype=dt, generator=gen)
    res = torch.zeros(200000, device=device, dtype=dt)
    def colloc(n):
        s = torch.rand(n, device=device, dtype=dt, generator=gen)
        t = torch.zeros(n, device=device, dtype=dt) if two_d else torch.rand(n, device=device, dtype=dt, generator=gen)
        y = -10 + 40 * torch.rand(n, device=device, dtype=dt, generator=gen)
        xz = s[:, None] * E[0] + t[:, None] * E[1]
        return torch.stack((xz[:, 0], y, xz[:, 1]), 1)
    def loss_fn(col, wn, rn):
        lap = corr.laplacian(col)[:, 0]
        return (lap * lap).mean() + 10 * ((corr(wn)[:, 0] + rn) ** 2).mean()
    lf = torch.compile(loss_fn)
    opt = torch.optim.Adam(corr.parameters(), lr=1e-4, fused=device.startswith("cuda"))
    def step():
        idx = torch.randint(0, 200000, (2048,), device=device, generator=gen)
        loss = lf(colloc(8192), nodes[idx], res[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return step, dict(setup_s=time.perf_counter() - t0, nparam=int(sum(p.numel() for p in corr.net.parameters())))


def fv_worker(job):
    """Per-iteration time of the finite-volume CG: a short and a long solve,
    and the difference (the setup cancels)."""
    import torch
    import fv
    dev = job["device"]
    cuda = dev.startswith("cuda")
    n0, n1 = 10, 10 + 10 * job["steps"]
    fv.solve("drift", "fr4", 0.05, device=dev, maxit=n0, tol=0.0)        # warm-up
    if job.get("ready"):
        Path(job["ready"]).touch()
        while not Path(job["go"]).exists():
            time.sleep(0.01)
    t = []
    for n in (n0, n1):
        t0 = time.perf_counter()
        fv.solve("drift", "fr4", 0.05, device=dev, maxit=n, tol=0.0)
        if cuda:
            torch.cuda.synchronize(dev)
        t.append(time.perf_counter() - t0)
    print(json.dumps(dict(step_ms=1e3 * (t[1] - t[0]) / (n1 - n0), setup_s=t[0], warmup_s=0.0,
                          mem_mib=torch.cuda.max_memory_allocated(dev) / 2**20 if cuda else None)), flush=True)


def worker(job):
    import torch
    torch.set_num_threads(job["threads"])
    dev = job["device"]
    if job["task"] == "3D FV":
        return fv_worker(job)
    step, info = make(job["task"], dev)
    cuda = dev.startswith("cuda")

    def sync():
        if cuda:
            torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    for _ in range(job["warm"]):
        step()
    sync()
    info["warmup_s"] = time.perf_counter() - t0
    if job.get("ready"):
        Path(job["ready"]).touch()
        while not Path(job["go"]).exists():
            time.sleep(0.01)
    if job["task"].endswith("fit"):
        # A call of the fit restarts it (residual, adjoint, norms) before
        # iterating, so time one long and a few one-iteration calls and take
        # the difference: the cost of one CGLS iteration alone.
        n = job["steps"]
        t0 = time.perf_counter()
        step(1 + n)
        sync()
        t_long = time.perf_counter() - t0
        t_short = []
        for _ in range(3):
            t0 = time.perf_counter()
            step(1)
            sync()
            t_short.append(time.perf_counter() - t0)
        info["step_ms"] = 1e3 * (t_long - sorted(t_short)[1]) / n
        info["restart_ms"] = 1e3 * sorted(t_short)[1]
        info["mem_mib"] = torch.cuda.max_memory_allocated(dev) / 2**20 if cuda else None
        print(json.dumps(info), flush=True)
        return
    t0 = time.perf_counter()
    for _ in range(job["steps"]):
        step()
    sync()
    info["step_ms"] = 1e3 * (time.perf_counter() - t0) / job["steps"]
    info["mem_mib"] = torch.cuda.max_memory_allocated(dev) / 2**20 if cuda else None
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

def run_tasks(task, device, threads, ntasks, steps, warm):
    with tempfile.TemporaryDirectory() as td:
        go = Path(td) / "go"
        procs = []
        for i in range(ntasks):
            job = dict(task=task, device=device, threads=threads, steps=steps, warm=warm,
                       ready=str(Path(td) / f"ready{i}") if ntasks > 1 else None, go=str(go))
            env = dict(os.environ, OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads))
            procs.append(subprocess.Popen([sys.executable, __file__, "--worker", json.dumps(job)],
                                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env))
        if ntasks > 1:
            while not all((Path(td) / f"ready{i}").exists() for i in range(ntasks)):
                if any(p.poll() not in (None, 0) for p in procs):
                    break
                time.sleep(0.05)
            go.touch()
        out = []
        for p in procs:
            o, e = p.communicate()
            lines = [l for l in o.splitlines() if l.startswith("{")]
            if p.returncode != 0 or not lines:
                err = [l for l in e.splitlines() if "Error" in l] or e.splitlines()[-1:] or ["?"]
                out.append(dict(error=err[-1][:300]))
            else:
                out.append(json.loads(lines[-1]))
    return out


STEPS = {  # timed steps (GPU, CPU 1 thread, CPU otherwise)
    "2D fit": (400, 40, 80), "3D fit": (200, 10, 20), "3D FV": (20, 2, 4),
    "2D SIREN": (300, 20, 40), "3D SIREN": (300, 10, 20),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?")
    ap.add_argument("--gpu", default="cuda:0")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--worker", default=None)
    ap.add_argument("--no-wait", action="store_true")
    a = ap.parse_args()
    if a.worker:
        worker(json.loads(a.worker))
        return
    import torch
    cpu = next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), "")
    res = dict(host=dict(cpu=cpu, ncpu=os.cpu_count(), gpu=torch.cuda.get_device_name(0),
                         torch=torch.__version__), rows=[], monitor=[])

    def log(x):
        print(json.dumps(x), flush=True)

    for task in TASKS:
        for name, dev, threads, ntasks in CONFIGS:
            if task == "3D FV" and dev == "cpu" and ntasks > 1:
                continue          # 16 copies of a 40-million-node solve do not fit in memory sensibly
            device = a.gpu if dev == "gpu" else "cpu"
            s = snapshot() if a.no_wait else wait_quiet(log)
            s["tag"] = f"{task} | {name}"
            res["monitor"].append(s)
            g, c1, c = STEPS[task]
            n = g if dev == "gpu" else (c1 if threads == 1 else c)
            if a.quick:
                n = max(2, n // 10)
            out = run_tasks(task, device, threads, ntasks, n, 3 if dev == "gpu" else 1)
            bad = [o["error"] for o in out if "error" in o]
            if bad:
                r = dict(task=task, config=name, device=dev.upper(), threads=threads, tasks=ntasks,
                         error=bad[0], load_before=s["load1"])
                res["rows"].append(r)
                log(r)
                Path(a.out).write_text(json.dumps(res, indent=1))
                continue
            step = sum(o["step_ms"] for o in out) / len(out)
            r = dict(task=task, config=name, device=dev.upper(), threads=threads, tasks=ntasks,
                     step_ms=step, throughput=1e3 * ntasks / step, warmup_s=out[0]["warmup_s"],
                     setup_s=out[0].get("setup_s"), load_before=s["load1"],
                     **{k: v for k, v in out[0].items() if k in ("unknowns", "grid", "nparam", "restart_ms", "mem_mib")})
            res["rows"].append(r)
            log(r)
            Path(a.out).write_text(json.dumps(res, indent=1))
    res["monitor_after"] = snapshot()
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
