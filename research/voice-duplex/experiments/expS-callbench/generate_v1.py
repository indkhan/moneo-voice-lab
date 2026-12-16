"""Materialize and freeze CallBench v1 sealed held-out (`audio/experiments/expS/v1_sealed/`).

Writes `FREEZE_V1.json` with SHA-256 digests of every WAV and script before any evaluation runs.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
OUT_ROOT = REPO / "audio" / "experiments" / "expS" / "v1_sealed"
FREEZE_FILE = HERE / "FREEZE_V1.json"

sys.path.insert(0, str(HERE))
from v1_spec import V1_FREEZE_SEED, V1_VOICES, build_v1_sealed_calls  # noqa: E402


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    calls = build_v1_sealed_calls()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    jobs = []
    for ci, call in enumerate(calls):
        cdir = OUT_ROOT / "calls" / call["call_id"]
        (cdir / "turns").mkdir(parents=True, exist_ok=True)
        vmeta = V1_VOICES[call["voice"]]
        for ti, turn in enumerate(call["turns"]):
            jobs.append({
                "job_id": f"{call['call_id']}::{turn['turn_id']}",
                "voice_id": vmeta["voice_id"],
                "seed": V1_FREEZE_SEED + ci * 100 + ti,
                "segments": turn["segments"],
                "out_wav": str(cdir / turn["wav"]),
            })

    # Prefer expU's venv-tts if pocket_tts is already installed there, else uv run
    expu_py = REPO / "audio" / "experiments" / "expU" / "venv-tts" / "Scripts" / "python.exe"
    with tempfile.TemporaryDirectory(prefix="callbench-v1-") as td:
        jobs_p = Path(td) / "jobs.json"
        out_p = Path(td) / "out.json"
        jobs_p.write_text(json.dumps(jobs, indent=2), encoding="utf-8")
        if expu_py.is_file():
            cmd = [str(expu_py), str(HERE / "tts_worker.py"), "--engine", "pocket", "--jobs", str(jobs_p), "--out", str(out_p)]
        else:
            cmd = ["uv", "run", "--python", "3.11", "--with", "pocket-tts", "--with", "scipy", "--with", "numpy",
                   str(HERE / "tts_worker.py"), "--engine", "pocket", "--jobs", str(jobs_p), "--out", str(out_p)]
        subprocess.run(cmd, check=True)
        meta_map = json.loads(out_p.read_text(encoding="utf-8"))

    wav_hashes = []
    manifest_calls = []
    for call in calls:
        cdir = OUT_ROOT / "calls" / call["call_id"]
        for turn in call["turns"]:
            jid = f"{call['call_id']}::{turn['turn_id']}"
            m = meta_map[jid]
            turn["audio_sha256"] = m["sha256"]
            turn["samples"] = m["samples"]
            turn["duration_s"] = m["duration_s"]
            turn["last_voiced_s"] = m["last_voiced_s"]
            wav_hashes.append(f"{jid}:{m['sha256']}")
        script_p = cdir / "script.json"
        script_p.write_text(json.dumps(call, indent=2) + "\n", encoding="utf-8")
        manifest_calls.append({
            "call_id": call["call_id"],
            "stratum": call["stratum"],
            "family": call["family"],
            "voice": call["voice"],
            "reads_count": len(call["gold_expectations"]["final_reads"]),
            "script_sha256": _sha256_file(script_p),
        })

    manifest = {
        "benchmark": "CallBench v1",
        "split": "v1_sealed",
        "seed": V1_FREEZE_SEED,
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "voices": V1_VOICES,
        "calls": manifest_calls,
    }
    man_p = OUT_ROOT / "manifest.json"
    man_p.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    wav_set_sha = hashlib.sha256("\n".join(sorted(wav_hashes)).encode("utf-8")).hexdigest()
    freeze = {
        "benchmark": "CallBench v1",
        "frozen_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": V1_FREEZE_SEED,
        "v1_spec_sha256": _sha256_file(HERE / "v1_spec.py"),
        "manifest_sha256": _sha256_file(man_p),
        "wav_set_sha256": wav_set_sha,
        "calls_total": len(manifest_calls),
        "reads_total": sum(c["reads_count"] for c in manifest_calls),
    }
    FREEZE_FILE.write_text(json.dumps(freeze, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(freeze, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
