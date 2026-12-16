"""Run IntegratedCallArm on frozen CallBench v0 via expS-callbench/runner.py.

Never opens the sealed split unless `--allow-sealed-one-shot` is explicitly passed
(Plan item 7b only).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
EXPS_DIR = HERE.parent / "expS-callbench"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(EXPS_DIR))

from callbench_adapter import IntegratedCallArm  # noqa: E402
import runner  # noqa: E402


def summarize_gpu(run_dir: Path) -> dict:
    """Aggregate per-call GpuBudgetMonitor telemetry from saved captures."""
    peaks_ded, peaks_sh, post_warm_growth, budgets, failures = [], [], [], [], []
    ollama_vram, ollama_offload = [], []
    desktop_p95 = None
    for cap_path in sorted(run_dir.glob("*/capture.json")):
        cap = json.loads(cap_path.read_text(encoding="utf-8"))
        gb = (cap.get("arm_stats") or {}).get("gpu_budget")
        if not gb:
            continue
        if desktop_p95 is None:
            desktop_p95 = gb.get("desktop_dedicated_p95_mib")
        if gb.get("session_budget_mib") is not None:
            budgets.append(gb["session_budget_mib"])
        if gb.get("peak_dedicated_mib") is not None:
            peaks_ded.append(gb["peak_dedicated_mib"])
        if gb.get("peak_shared_mib") is not None:
            peaks_sh.append(gb["peak_shared_mib"])
        if gb.get("post_warmup_shared_growth_mib") is not None:
            post_warm_growth.append(gb["post_warmup_shared_growth_mib"])
        if gb.get("ollama_vram_max_mib") is not None:
            ollama_vram.append(gb["ollama_vram_max_mib"])
        if gb.get("ollama_offloaded_max_mib") is not None:
            ollama_offload.append(gb["ollama_offloaded_max_mib"])
        if not gb.get("passed", True):
            failures.append({"call_id": cap["call_id"], "failures": gb.get("failures", [])})
    return {
        "desktop_p95_mib": desktop_p95,
        "session_budget_mib": min(budgets) if budgets else None,
        "peak_dedicated_mib": max(peaks_ded) if peaks_ded else None,
        "peak_shared_mib": max(peaks_sh) if peaks_sh else None,
        "max_post_warmup_shared_growth_mib": max(post_warm_growth) if post_warm_growth else None,
        "ollama_vram_max_mib": max(ollama_vram) if ollama_vram else None,
        "ollama_offloaded_max_mib": max(ollama_offload) if ollama_offload else None,
        "all_calls_passed_gpu_budget": len(failures) == 0,
        "gpu_budget_failures": failures,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--interpreter",
        choices=("rules", "lm", "legacy-regex", "slm-granite", "hybrid-granite", "slm-qwen3", "hybrid-qwen3", "slm-smollm2", "hybrid-smollm2"),
        default="rules",
    )
    parser.add_argument("--lm-model", default="qwen3:1.7b")
    parser.add_argument("--asr", choices=("nemotron", "whisper"), default="nemotron")
    parser.add_argument("--controller", default="student")
    parser.add_argument("--phrasing", choices=("label-first", "context-first", "figure-first"), default="label-first")
    parser.add_argument("--turn-end", choices=("smart-turn-sava", "smart-turn-v3", "sava", "energy360", "energy700"), default="smart-turn-sava")
    parser.add_argument("--cut-policy", choices=("span-safe-repair", "cut-repair", "immediate"), default="span-safe-repair")
    parser.add_argument("--tts", choices=("sapi", "phonon", "kokoro", "pocket"), default="sapi")
    parser.add_argument("--stream-tts", action="store_true")
    parser.add_argument("--confirm-asr", choices=("none", "parakeet-v3", "parakeet-ultra", "parakeet-unified", "rumble-2-flash"), default="none")
    parser.add_argument("--confirm-asr-backend", choices=("gpu", "cpu"), default="gpu")
    parser.add_argument("--no-aec", action="store_true")
    parser.add_argument("--end-frames", type=int, default=None)
    parser.add_argument("--split", choices=("dev", "sealed", "v1_sealed"), default="dev")
    parser.add_argument("--allow-sealed-one-shot", action="store_true")
    parser.add_argument("--seed", type=int, default=20261205)
    parser.add_argument("--max-calls", type=int)
    parser.add_argument("--skip-warmup", action="store_true")
    parser.add_argument("--arm-id", default=None)
    args = parser.parse_args()

    if args.split in ("sealed", "v1_sealed") and not args.allow_sealed_one_shot:
        raise SystemExit("Refusing to access sealed split without --allow-sealed-one-shot.")

    arm = IntegratedCallArm(
        interpreter=args.interpreter,
        lm_model=args.lm_model,
        asr=args.asr,
        controller=args.controller,
        phrasing=args.phrasing,
        turn_end=args.turn_end,
        cut_policy=args.cut_policy,
        tts=args.tts,
        stream_tts=args.stream_tts,
        confirm_asr=args.confirm_asr,
        confirm_asr_backend=args.confirm_asr_backend,
        use_aec=not args.no_aec,
        end_frames=args.end_frames,
        arm_id=args.arm_id,
    )
    try:
        report = runner.run_suite(
            arm,
            split=args.split,
            allow_sealed_one_shot=args.allow_sealed_one_shot,
            seed=args.seed,
            max_calls=args.max_calls,
            skip_warmup=args.skip_warmup,
        )
        # Locate run directory from most recent matching directory
        run_dirs = sorted(runner.RUNS_DIR.glob(f"*-{arm.arm_id}-{args.split}"))
        gpu_summary = summarize_gpu(run_dirs[-1]) if run_dirs else {}
        print(
            json.dumps(
                {
                    "arm_id": report["arm"]["arm_id"],
                    "run_dir": str(run_dirs[-1]) if run_dirs else None,
                    "split": report["split"],
                    "summary": report["summary"],
                    "realtime_health": report["realtime_health"],
                    "gpu_summary": gpu_summary,
                },
                indent=2,
            ),
            flush=True,
        )
    finally:
        arm.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
