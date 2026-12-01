"""Pinned paths, atomic private receipts and reproducibility information."""
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
J = HERE.parent / "expJ-live-call"
P = HERE.parent / "expP-controller-finetune"
PRIVATE = ROOT / "audio" / "experiments" / "expQ"
RUN = PRIVATE / "q1"
DATA = PRIVATE.parent / "expP"
RIGHTNOW = PRIVATE.parent / "expM" / "hf" / "RightNowAI-duplex-v0"
NASAL = DATA / "tts-nasal.npz"
PAIRS = PRIVATE.parent / "echo" / "pairs-20261201T212540Z" / "pairs.npz"
HEAD_RUN = "20261130T202415Z"
HEAD = DATA / "runs" / HEAD_RUN / "head" / "best.pt"


def sha(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def receipt():
    import torch

    sources = [*HERE.glob("*.py"), P / "train.py", P / "common.py", J / "call.py",
               J / "overlap.py", J / "replay.py", J / "live_call.py"]
    return dict(git=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                code={str(p.relative_to(ROOT)): sha(p) for p in sources},
                python=sys.version, torch=str(torch.__version__), threads=torch.get_num_threads(),
                platform=platform.platform(), cpu=os.environ.get("PROCESSOR_IDENTIFIER"),
                logical_cpus=os.cpu_count(), command=[sys.executable, *sys.argv],
                rightnow_revision="559402811c93894cdf7f4ddcebf7f5061bc61daa")
