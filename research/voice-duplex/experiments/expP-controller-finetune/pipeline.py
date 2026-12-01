"""Run the whole expP pipeline unattended: wait for or run rendering, then frozen, head, full, then the SAPI probe.

Every step writes to audio/experiments/expP/logs/<run>-<step>.log, and status.json there shows progress, so any
session can check on it. A failed step is recorded and the pipeline moves on to the next independent step.
Start it detached with launch.ps1.
"""
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402

PY = sys.executable
LOGS = C.PRIVATE / "logs"


def main():
    run = sys.argv[1] if len(sys.argv) > 1 else datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    LOGS.mkdir(parents=True, exist_ok=True)
    status = dict(run=run, started=datetime.now(timezone.utc).isoformat(), steps={})
    status_path = LOGS / "status.json"

    def save():
        status_path.write_text(json.dumps(status, indent=2))

    def step(name, cmd, minutes_hint):
        status["steps"][name] = dict(state="running", started=datetime.now(timezone.utc).isoformat(), expected_minutes=minutes_hint)
        save()
        with open(LOGS / f"{run}-{name}.log", "w", encoding="utf-8") as f:
            rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=C.ROOT)
        status["steps"][name].update(state="done" if rc == 0 else f"failed rc={rc}", ended=datetime.now(timezone.utc).isoformat())
        save()
        return rc == 0

    if not (C.PRIVATE / "tts.json").exists():
        status["steps"]["render"] = dict(state="waiting for render.py (started separately) or running it")
        save()
        for _ in range(180):  # an already running render.py finishes within about an hour
            if (C.PRIVATE / "tts.json").exists():
                break
            time.sleep(20)
        if not (C.PRIVATE / "tts.json").exists():
            step("render", [PY, "-B", str(HERE / "render.py")], 40)
    status["steps"]["render"] = dict(state="done")
    save()
    train = [PY, "-B", str(HERE / "train.py"), "--run", run]
    step("frozen", train + ["--arm", "frozen"], 3)
    step("head", train + ["--arm", "head", "--minutes", "20", "--eval-minutes", "5"], 25)
    step("full", train + ["--arm", "full", "--minutes", "75", "--eval-minutes", "10"], 85)
    # The probe runs on CPU and imports expF's VAD (faster_whisper), which only the CPU venv has.
    cpu_py = C.AUDIO / "experiments" / "expM" / "venv" / "Scripts" / "python.exe"
    step("probe", [str(cpu_py) if cpu_py.exists() else PY, "-B", str(HERE / "probe.py"), run], 25)
    status["finished"] = datetime.now(timezone.utc).isoformat()
    save()


if __name__ == "__main__":
    main()
