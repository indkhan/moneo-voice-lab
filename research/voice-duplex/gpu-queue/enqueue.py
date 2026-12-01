"""Add a job to the GPU queue. Usage: enqueue.py <job.json> [--front]

The job file format is in runner.py. The job is copied into audio/gpu-queue/pending/ with an order prefix, so jobs run
in the order they were added (--front puts it before everything still pending). Then start the runner if needed:
powershell -File research/voice-duplex/gpu-queue/launch.ps1
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PENDING = ROOT / "audio" / "gpu-queue" / "pending"


def main():
    job = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    assert job.get("name") and job.get("steps"), "job needs name and steps"
    PENDING.mkdir(parents=True, exist_ok=True)
    order = f"{0 if '--front' in sys.argv else int(time.time())}"
    path = PENDING / f"{order}-{job['name']}.json"
    path.write_text(json.dumps(job, indent=2), encoding="utf-8")
    print("queued", path.name)


if __name__ == "__main__":
    main()
