#!/usr/bin/env python3
"""Safely replace the pending jobs of an already-running structured lane.

Linux/tmux only. Pause the queue supervisor, never the active train.py.
A detached watcher waits for the current training to finish, retires only
the old supervisor, and starts the revised pending queue with its original
interpreter, environment, arguments and GPU. No checkpoint is moved.
"""
import argparse
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from model_paths import STRUCTURED_CONFIG_STEMS, run_directory

JOBS = sorted(STRUCTURED_CONFIG_STEMS)
TMUX = ["env", "-u", "LD_LIBRARY_PATH", "tmux"]


def proc(pid):
    try:
        p = Path("/proc") / str(pid)
        fields = (p / "stat").read_text().rsplit(")", 1)[1].split()
        args = (p / "cmdline").read_bytes().split(b"\0")
        return {"pid": pid, "state": fields[0], "ppid": int(fields[1]),
                "start": fields[19], "args": [os.fsdecode(x) for x in args if x]}
    except (OSError, IndexError, ValueError):
        return None


def environment(pid):
    return dict(os.fsdecode(x).split("=", 1) for x in
                (Path("/proc") / str(pid) / "environ").read_bytes().split(b"\0")
                if b"=" in x)


def matches(pid, start):
    p = proc(pid)
    return p if p and p["start"] == start else None


def processes():
    return [p for d in Path("/proc").iterdir() if d.name.isdigit()
            if (p := proc(int(d.name))) is not None]


def lane(gpu):
    found = []
    for p in processes():
        if not any(Path(a).name == "launch_structured_training.py" for a in p["args"]):
            continue
        try:
            if (Path("/proc") / str(p["pid"]) / "cwd").resolve() != ROOT:
                continue
            env = environment(p["pid"])
        except OSError:
            continue
        if env.get("CUDA_VISIBLE_DEVICES") == str(gpu):
            found.append(p)
    if len(found) != 1:
        raise RuntimeError(f"Expected exactly one running queue supervisor for CUDA GPU {gpu}; got {len(found)}")
    return found[0]


def active_child(parent):
    found = []
    for p in processes():
        if p["ppid"] != parent["pid"] or p["state"] == "Z":
            continue
        args = p["args"]
        if any(Path(a).name == "train.py" for a in args) and "--cfg" in args:
            job = Path(args[args.index("--cfg") + 1]).stem
            if job in JOBS:
                found.append((p, job))
    if len(found) != 1:
        raise RuntimeError("Queue is between jobs or has no unique active train.py; retry after checking logs")
    return found[0]


def model_dir(job, env):
    # run_directory consults this variable; use the live launcher's root.
    key = "BIRD_HKE_TRAINED_MODELS_ROOT"
    old = os.environ.get(key)
    try:
        if env.get(key):
            os.environ[key] = env[key]
        else:
            os.environ.pop(key, None)
        return run_directory(STRUCTURED_CONFIG_STEMS[job], job.rsplit("_", 1)[1])
    finally:
        if old is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = old


def make_plan(args, parent):
    child, active = active_child(parent)
    env = environment(parent["pid"])
    cmd = parent["args"]
    if "--jobs" not in cmd:
        raise RuntimeError("Unexpected supervisor command")
    idx = cmd.index("--jobs")
    old = cmd[idx + 1:]
    if active not in old or any(j not in JOBS for j in old):
        raise RuntimeError(f"Unexpected queue: {old}")
    pending = old[old.index(active) + 1:]
    for job in args.remove:
        if job not in pending:
            raise RuntimeError(f"Cannot transfer {job}: not pending (active={active}, pending={pending})")
        directory = model_dir(job, env)
        if directory.exists() and any(directory.rglob("*.pth")):
            raise RuntimeError(f"Cannot transfer {job}: checkpoint already exists at {directory}")
    revised = [j for j in pending if j not in args.remove]
    for job in args.append:
        if job == active or job in revised:
            raise RuntimeError(f"Duplicate requested job: {job}")
        directory = model_dir(job, env)
        if directory.exists() and any(directory.rglob("*.pth")):
            raise RuntimeError(f"Cannot append {job}: checkpoint already exists at {directory}")
        revised.append(job)
    return {"gpu": args.gpu, "parent": parent, "child": child,
            "active": active, "old_pending": pending, "pending": revised,
            "final": str(model_dir(active, env) / "final_model.pth"),
            "command": cmd[:idx + 1] + revised}


def watch(path):
    plan = json.loads(Path(path).read_text())
    parent, child = plan["parent"], plan["child"]
    live = matches(parent["pid"], parent["start"])
    if not live or live["state"] not in ("T", "t"):
        raise RuntimeError("Original supervisor is not paused; refusing to run replacement")
    env = environment(parent["pid"])
    print(f"ACTIVE TRAINING UNTOUCHED: {plan['active']} PID {child['pid']}", flush=True)
    print(f"REVISED PENDING QUEUE: {plan['pending']}", flush=True)
    while True:
        live = matches(parent["pid"], parent["start"])
        if not live or live["state"] not in ("T", "t"):
            raise RuntimeError("Original supervisor changed state; refusing to launch replacement")
        worker = matches(child["pid"], child["start"])
        if not worker or worker["state"] == "Z":
            break
        time.sleep(10)
    # The worker has exited. Retire only the paused queue supervisor.
    # The original shell/tee can now close normally.
    os.kill(parent["pid"], signal.SIGKILL)
    if not Path(plan["final"]).is_file():
        raise RuntimeError(f"Training exited without final checkpoint: {plan['final']}; pending queue NOT started")
    if plan["pending"]:
        print(f"START REVISED QUEUE CUDA {plan['gpu']}: {plan['pending']}", flush=True)
        subprocess.run(plan["command"], cwd=ROOT, env=env, check=True)
    else:
        print("No pending jobs remain on this lane", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--remove", nargs="+", choices=JOBS, default=[])
    parser.add_argument("--append", nargs="+", choices=JOBS, default=[])
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--watch-plan", type=Path)
    args = parser.parse_args()
    if args.watch_plan:
        watch(args.watch_plan)
        return
    if args.gpu is None:
        parser.error("--gpu is required")
    parent = lane(args.gpu)
    plan = make_plan(args, parent)
    print(f"CUDA {args.gpu}: active={plan['active']} (PID {plan['child']['pid']})", flush=True)
    print(f"Current pending: {plan['old_pending']}", flush=True)
    print(f"Revised pending: {plan['pending']}", flush=True)
    if not args.apply:
        print("DRY RUN — no process or queue changed", flush=True)
        return
    # Reserve the watcher name before pausing anything.
    session = "birdhke-train"
    window = f"requeue-gpu{args.gpu}"
    names = subprocess.check_output(TMUX + ["list-windows", "-t", session, "-F", "#{window_name}"], text=True).splitlines()
    if window in names:
        raise RuntimeError(f"Watcher already exists: {window}")
    os.kill(parent["pid"], signal.SIGSTOP)
    launched = False
    try:
        for _ in range(100):
            live = matches(parent["pid"], parent["start"])
            if live and live["state"] in ("T", "t"):
                break
            time.sleep(.02)
        else:
            raise RuntimeError("Cannot pause original supervisor")
        frozen = make_plan(args, live)
        if frozen["active"] != plan["active"] or frozen["child"]["start"] != plan["child"]["start"]:
            raise RuntimeError("Job changed during requeue; retry")
        directory = ROOT / ".git" / "birdhke_queue_plans"
        directory.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", prefix=f"gpu{args.gpu}_", suffix=".json",
                                         dir=directory, delete=False) as handle:
            json.dump(frozen, handle, indent=2)
            path = Path(handle.name)
        command = shlex.join([sys.executable, "-u", str(Path(__file__).resolve()),
                              "--watch-plan", str(path)])
        log = ROOT / f"structured_gpu{args.gpu}.log"
        subprocess.run(TMUX + ["new-window", "-d", "-t", session + ":", "-n", window,
                               "set -o pipefail; " + command + " 2>&1 | tee -a " + shlex.quote(str(log))],
                       check=True)
        launched = True
        print(f"QUEUE CHANGED: CUDA {args.gpu}; active training continues; pending={frozen['pending']}", flush=True)
        print(f"Detached watcher: {session}:{window}; log: {log}", flush=True)
    finally:
        if not launched and matches(parent["pid"], parent["start"]):
            os.kill(parent["pid"], signal.SIGCONT)


if __name__ == "__main__":
    main()
