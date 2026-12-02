"""Run queued lab jobs one at a time, unattended. The laptop GPU (RTX 3050, 6 GB) fits one training job at a time.

State lives under the ignored audio/gpu-queue/:
  pending/<order>-<name>.json   jobs waiting, run in filename order
  running/, done/, failed/      where a job file moves as it runs
  logs/<name>.log               combined output of the job's steps
  status.json                   what is running now and what is queued (any session can read this)
  runner.pid                    the live runner; launch.ps1 starts a runner only if this one is gone

A job file: {"name": str, "why": str, "expected_minutes": int,
             "steps": [{"cmd": [str, ...], "cwd": "<repo-relative, default root>"}]}
Paths in cmd that start with "@/" are resolved against the repository root. Steps run in order; the job stops at the
first failed step. A job interrupted by a dead runner goes back to the front of the queue and resumes at its first
unfinished step (an interrupted step reruns from its start). An idle runner checks for new jobs every 30 s.
"""
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
Q = ROOT / "audio" / "gpu-queue"
DIRS = {k: Q / k for k in ("pending", "running", "done", "failed", "logs")}
# Jobs run in their own process group with no console, so a console Ctrl+C or close event cannot reach them. One
# killed run 2's first attempt on 2026-12-01 at 23:06 through the old cmd.exe wrapper. The runner ignores it too.
FLAGS = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | getattr(subprocess, "CREATE_NO_WINDOW", 0)


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def status(current=None, note=None):
    pending = sorted(p.name for p in DIRS["pending"].glob("*.json"))
    done = sorted(p.name for p in DIRS["done"].glob("*.json"))[-10:]
    failed = sorted(p.name for p in DIRS["failed"].glob("*.json"))[-10:]
    (Q / "status.json").write_text(json.dumps(dict(updated=now(), pid=os.getpid(), running=current, pending=pending,
                                                   recent_done=done, recent_failed=failed, note=note), indent=2))


def resolve(arg):
    return str(ROOT / arg[2:]) if isinstance(arg, str) and arg.startswith("@/") else arg


def run_job(path):
    job = json.loads(path.read_text(encoding="utf-8"))
    running = DIRS["running"] / path.name
    shutil.move(path, running)
    job.setdefault("history", []).append(dict(started=now()))
    first = job.setdefault("completed_steps", 0)
    current = dict(job=path.name, name=job["name"], started=now(), expected_minutes=job.get("expected_minutes"))
    ok = True
    env = dict(os.environ, PYTHONUTF8="1")
    with open(DIRS["logs"] / f"{job['name']}.log", "a", encoding="utf-8") as log:
        for i, st in enumerate(job["steps"]):
            if i < first:
                continue
            current.update(step=i + 1, of=len(job["steps"]), step_started=now())
            status(current)
            log.write(f"\n=== {now()} step {i + 1}/{len(job['steps'])}: {st['cmd']}\n")
            log.flush()
            rc = subprocess.call([resolve(a) for a in st["cmd"]], stdout=log, stderr=subprocess.STDOUT,
                                 cwd=ROOT / st.get("cwd", "."), env=env, creationflags=FLAGS)
            log.write(f"=== {now()} rc={rc}\n")
            log.flush()
            if rc != 0:
                ok = False
                break
            job["completed_steps"] = i + 1
            running.write_text(json.dumps(job, indent=2))
    job["history"][-1].update(ended=now(), ok=ok)
    target = DIRS["done" if ok else "failed"] / path.name
    target.write_text(json.dumps(job, indent=2))
    running.unlink()


def main():
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, signal.SIG_IGN)
    for d in DIRS.values():
        d.mkdir(parents=True, exist_ok=True)
    (Q / "runner.pid").write_text(str(os.getpid()))
    print(now(), "runner started pid", os.getpid(), flush=True)
    for stale in DIRS["running"].glob("*.json"):  # an interrupted job goes back to the front of the queue
        job = json.loads(stale.read_text(encoding="utf-8"))
        job.setdefault("interruptions", []).append(dict(found=now(), at_step=job.get("completed_steps", 0) + 1))
        (DIRS["pending"] / stale.name).write_text(json.dumps(job, indent=2))
        stale.unlink()
        print(now(), "requeued interrupted job", stale.name, flush=True)
    while True:
        jobs = sorted(DIRS["pending"].glob("*.json"))
        if jobs:
            run_job(jobs[0])
        else:
            status(note="idle")
            time.sleep(30)


if __name__ == "__main__":
    if "--log" in sys.argv:
        sys.stdout = sys.stderr = open(sys.argv[sys.argv.index("--log") + 1], "a", encoding="utf-8", buffering=1)
    main()
