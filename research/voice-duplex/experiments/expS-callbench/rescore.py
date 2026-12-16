"""Score an already-captured CallBench run again, without replaying any call.

Used when a run's calls completed but scoring failed (e.g. a missing dependency in the launch
environment). Each capture's assistant waveform is checked against the SHA-256 recorded at capture
time, so the score is of exactly what the arm produced in its one run.

    python rescore.py <run_dir> --split sealed --allow-sealed-one-shot --note "why"
"""

import argparse
import hashlib
import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import runner
from scorer import TwoRefereeAuditor, score_calls_batch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run_dir", type=Path)
    p.add_argument("--split", choices=("dev", "sealed"), required=True)
    p.add_argument("--allow-sealed-one-shot", action="store_true")
    p.add_argument("--note", required=True)
    args = p.parse_args()
    if args.split == "sealed" and not args.allow_sealed_one_shot:
        raise SystemExit("Refusing to read sealed scripts without --allow-sealed-one-shot")
    split_dir = runner.AUDIO_EXPS / args.split
    captures, scripts = [], {}
    for cap_path in sorted(args.run_dir.glob("*/capture.json")):
        cap = json.loads(cap_path.read_text(encoding="utf-8"))
        wav = Path(cap["assistant_wav"])
        if hashlib.sha256(wav.read_bytes()).hexdigest() != cap["assistant_wav_sha256"]:
            raise SystemExit(f"Capture changed since the run: {wav}")
        captures.append(cap)
        scripts[cap["call_id"]] = json.loads((split_dir / "calls" / cap["call_id"] / "script.json").read_text(encoding="utf-8"))
    manifest = json.loads((split_dir / "manifest.json").read_text(encoding="utf-8"))
    if len(captures) != len(manifest["calls"]):
        raise SystemExit(f"Expected {len(manifest['calls'])} captures, found {len(captures)}")

    auditor = TwoRefereeAuditor(threads=4)
    with tempfile.TemporaryDirectory(prefix="callbench-rescore-") as td:
        call_scores = score_calls_batch(scripts, captures, auditor, Path(td))
    for sc, cap in zip(call_scores, captures):
        sc["fallback_triggers"] = cap["fallback_triggers"]
        sc["backchannel_false_stops"] = cap["backchannel_false_stops"]
        sc["missed_20ms_deadlines"] = cap["realtime_stats"]["missed_20ms_deadlines"]
    report = {
        "benchmark": "CallBench v0",
        "evidence_label": "software_replay + strong_model_reference",
        "rescored_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "rescore_note": args.note,
        "git_rev_at_rescore": runner._git_rev(),
        "split": args.split,
        "manifest_sha256": hashlib.sha256((split_dir / "manifest.json").read_bytes()).hexdigest(),
        "spec_sha256": hashlib.sha256((runner.HERE / "SPEC.md").read_bytes()).hexdigest(),
        "run_dir": str(args.run_dir),
        "realtime_health": {
            "total_missed_20ms_deadlines": sum(c["realtime_stats"]["missed_20ms_deadlines"] for c in captures),
            "worst_step_p95_ms": max((c["realtime_stats"]["step_p95_ms"] or 0.0) for c in captures),
            "worst_step_max_ms": max((c["realtime_stats"]["step_max_ms"] or 0.0) for c in captures),
            "total_fallback_triggers": sum(c["fallback_triggers"] for c in captures),
            "total_backchannel_false_stops": sum(c["backchannel_false_stops"] for c in captures),
            "peak_dedicated_gpu_mib": max((c["realtime_stats"]["gpu_peak_dedicated_mib"] or 0) for c in captures),
        },
        "summary": runner.aggregate_suite_scores(call_scores),
        "calls": call_scores,
    }
    out = args.run_dir / "report.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))
    print(json.dumps(report["realtime_health"], indent=2))


if __name__ == "__main__":
    main()
