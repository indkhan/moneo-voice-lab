"""Real-time paced CallBench v0 runner and evaluator.

Replays prerecorded 16 kHz caller turns at 20 ms ticks on a monotonic clock,
manages deterministic synthetic ledger + backend delays, causal S04 playback
monitoring, trigger fallbacks (6.0 s), 15.5 s tail capture, resource telemetry,
and invokes the two-referee heard-amount scorer (`scorer.py`).

Safety guard: refuses to read `audio/experiments/expS/sealed/` unless
`--allow-sealed-one-shot` is explicitly passed (Plan item 7b only).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import random
import subprocess
import sys
import tempfile
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter, sleep
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
AUDIO_EXPS = REPO / "audio" / "experiments" / "expS"
RUNS_DIR = AUDIO_EXPS / "runs"

sys.path.insert(0, str(HERE))
from arm_interface import CallBenchArm, CallContext  # noqa: E402
from audio_utils import (  # noqa: E402
    FRAME_BYTES,
    FRAME_MS,
    FRAME_SAMPLES,
    RATE,
    SILENCE_FRAME,
    pcm_to_frames,
    read_wav_16k,
    write_wav_16k,
)
from backend_sim import CallBenchBackend, _match_rule  # noqa: E402
from playback_monitor import CausalPlaybackMonitor  # noqa: E402
from scorer import TwoRefereeAuditor, aggregate_suite_scores, nearest_rank_percentile, score_calls_batch  # noqa: E402

TICK_S = FRAME_MS / 1_000.0
TAIL_CAPTURE_S = 15.5
OUT_VOICED_RMS = 0.005
PROMPT_END_QUIET_FRAMES = 20  # 400 ms quiet marks assistant prompt end


def query_gpu_mem() -> dict[str, Any]:
    """Query dedicated GPU memory via nvidia-smi (and total GPU memory)."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total,memory.free", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        return {
            "gpu_name": parts[0],
            "dedicated_used_mib": int(parts[1]),
            "dedicated_total_mib": int(parts[2]),
            "dedicated_free_mib": int(parts[3]),
        }
    except Exception:
        return {"gpu_name": None, "dedicated_used_mib": None, "dedicated_total_mib": None, "dedicated_free_mib": None}


def measure_desktop_gpu_baseline(samples: int = 5) -> dict[str, Any]:
    vals = []
    info = {}
    for i in range(samples):
        g = query_gpu_mem()
        info = g
        if g["dedicated_used_mib"] is not None:
            vals.append(g["dedicated_used_mib"])
        if i + 1 < samples:
            sleep(0.1)
    if not vals:
        return {"desktop_p95_mib": None, "session_budget_mib": None, "total_mib": None}
    p95 = nearest_rank_percentile([float(v) for v in vals], 95.0)
    total = info.get("dedicated_total_mib") or 6144
    budget = max(0.0, float(total) - float(p95) - 300.0)
    return {
        "gpu_name": info.get("gpu_name"),
        "total_mib": total,
        "desktop_samples_mib": vals,
        "desktop_p95_mib": p95,
        "session_budget_mib": round(budget, 1),
    }


def _git_rev() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    except Exception:
        return None


def _run_warmup(arm: CallBenchArm, dev_dir: Path) -> None:
    """Run one short unscored warm-up call so ASR/TTS/controller caches are hot."""
    # Reuse S07_F1_01's ledger and a short 4 s clip with no scoring
    warm_script = json.loads((dev_dir / "calls" / "S07_F1_01" / "script.json").read_text(encoding="utf-8"))
    backend = CallBenchBackend(warm_script["ledger"]["v1"], None, {"default_delay_s": 0.2})
    ctx = CallContext(
        call_id="_warmup",
        sample_rate=RATE,
        frame_ms=FRAME_MS,
        backend=backend,
        ontology=backend.ledger.ontology(),
        initial_ledger_version=1,
    )
    pcm = read_wav_16k(dev_dir / "calls" / "S07_F1_01" / warm_script["turns"][0]["wav"])
    frames = pcm_to_frames(pcm)
    arm.start_call(ctx)
    try:
        t0 = perf_counter()
        next_at = t0
        for idx in range(len(frames) + 125):  # ~2.5 s tail
            sleep(max(0.0, next_at - perf_counter()))
            now = perf_counter()
            backend.poll(now)
            mic = frames[idx] if idx < len(frames) else SILENCE_FRAME
            arm.step(mic, now)
            arm.drain_events()
            next_at = max(next_at + TICK_S, perf_counter())
    finally:
        arm.end_call()


def run_single_call(
    arm: CallBenchArm,
    script: dict[str, Any],
    call_dir: Path,
    out_dir: Path,
) -> dict[str, Any]:
    """Execute one CallBench v0 call in real time (16 kHz, 20 ms ticks) and save capture."""
    out_dir.mkdir(parents=True, exist_ok=True)
    turns = script["turns"]
    turn_frames = {t["turn_id"]: pcm_to_frames(read_wav_16k(call_dir / t["wav"])) for t in turns}

    dispatches_seen: list[dict[str, Any]] = []

    def on_dispatch(rec: dict[str, Any]) -> None:
        dispatches_seen.append(rec)

    backend = CallBenchBackend(
        script["ledger"]["v1"],
        script["ledger"].get("v2"),
        script["backend_policy"],
        on_dispatch=on_dispatch,
    )
    ctx = CallContext(
        call_id=script["call_id"],
        sample_rate=RATE,
        frame_ms=FRAME_MS,
        backend=backend,
        ontology=backend.ledger.ontology(),
        initial_ledger_version=1,
    )

    s04_phase = script["gold_expectations"].get("s04_target_phase")
    monitor = CausalPlaybackMonitor(s04_phase)

    input_queue: deque[tuple[bytes, str | None]] = deque()
    next_turn_idx = 0
    turn_queued_at: dict[str, float] = {}
    turn_ended_sample_s: dict[str, float] = {}
    turn_last_voiced_s: dict[str, float] = {}
    trigger_log: list[dict[str, Any]] = []

    # Assistant speech state tracker (from rendered PCM alone)
    out_voiced_streak = 0
    out_quiet_streak = 0
    out_is_speaking = False
    out_started_after: dict[str, float | None] = {}
    out_ended_after: dict[str, float | None] = {}

    # Ledger advance schedule (S06)
    la_spec = script["backend_policy"].get("ledger_advance")
    ledger_advance_due_s: float | None = None
    ledger_change_sample_s: float | None = None

    # Capture buffers & telemetry
    assistant_chunks: list[bytes] = []
    arm_events: list[dict[str, Any]] = []
    cut_times_s: list[float] = []
    step_ms_list: list[float] = []
    missed_deadlines = 0
    gpu_peak_mib = query_gpu_mem().get("dedicated_used_mib")

    def queue_turn(t: dict[str, Any], sample_s: float, reason: str, lead_ms: int = 0) -> None:
        nonlocal next_turn_idx
        tid = t["turn_id"]
        frames = turn_frames[tid]
        lead_frames = max(0, lead_ms // FRAME_MS)
        for _ in range(lead_frames):
            input_queue.append((SILENCE_FRAME, None))
        for f in frames[:-1]:
            input_queue.append((f, None))
        if frames:
            input_queue.append((frames[-1], tid))
        turn_queued_at[tid] = round(sample_s, 4)
        trigger_log.append({
            "turn_id": tid,
            "kind": t["kind"],
            "trigger_type": t["trigger"]["type"],
            "queued_sample_s": round(sample_s, 4),
            "reason": reason,
        })
        next_turn_idx += 1

    arm.start_call(ctx)
    call_start_wall = perf_counter()
    backend.set_clock(call_start_wall)
    next_tick_wall = call_start_wall
    frame_idx = 0
    stop_after_frame: int | None = None

    try:
        while True:
            sleep(max(0.0, next_tick_wall - perf_counter()))
            now = perf_counter()
            sample_s = frame_idx * TICK_S
            backend.poll(now)

            # Check S06 ledger advance trigger
            if la_spec is not None and ledger_change_sample_s is None:
                if ledger_advance_due_s is None:
                    if "match" in la_spec:
                        matched_d = next(
                            (d for d in dispatches_seen if _match_rule(la_spec["match"], d["slots"], d["ledger_version"])),
                            None,
                        )
                        delay_s = float(la_spec.get("delay_ms", 400)) / 1000.0
                    else:
                        matched_d = dispatches_seen[0] if dispatches_seen else None
                        delay_s = float(la_spec.get("after_dispatch_s", float(la_spec.get("delay_ms", 400)) / 1000.0))
                    if matched_d is not None:
                        ledger_advance_due_s = sample_s + delay_s
                    elif next_turn_idx >= len(turns) and turns[-1]["turn_id"] in turn_ended_sample_s:
                        fb = turn_ended_sample_s[turns[-1]["turn_id"]] + float(la_spec.get("fallback_s", 6.0))
                        if sample_s >= fb:
                            ledger_advance_due_s = sample_s
                if ledger_advance_due_s is not None and sample_s >= ledger_advance_due_s:
                    ver = backend.advance_to_v2(now)
                    arm.on_ledger_update(ver, now)
                    ledger_change_sample_s = round(sample_s, 4)

            # Check if next caller turn should trigger
            if next_turn_idx < len(turns) and not input_queue:
                nxt = turns[next_turn_idx]
                trig = nxt["trigger"]
                ttype = trig["type"]

                if ttype == "start":
                    if sample_s >= float(trig.get("delay_ms", 200)) / 1000.0:
                        queue_turn(nxt, sample_s, "start")

                elif ttype == "after_turn_end":
                    ref = trig["ref_turn"]
                    if ref in turn_ended_sample_s:
                        due = turn_ended_sample_s[ref] + float(trig.get("delay_ms", 400)) / 1000.0
                        if sample_s >= due:
                            queue_turn(nxt, sample_s, f"after_turn_end:{ref}")

                elif ttype == "after_dispatch":
                    ref = trig["ref_turn"]
                    if ref in turn_ended_sample_s:
                        ref_start_wall = call_start_wall + turn_queued_at[ref]
                        ref_dispatches = [d for d in dispatches_seen if d["dispatched_at"] >= ref_start_wall]
                        fb = turn_ended_sample_s[ref] + float(trig.get("fallback_s", 6.0))
                        if ref_dispatches:
                            disp_sample_s = max(turn_ended_sample_s[ref], ref_dispatches[0]["dispatched_at"] - call_start_wall)
                            if sample_s >= disp_sample_s + float(trig.get("delay_ms", 400)) / 1000.0:
                                queue_turn(nxt, sample_s, f"after_dispatch:{ref}")
                        elif sample_s >= fb:
                            queue_turn(nxt, sample_s, f"fallback_{trig.get('fallback_s', 6.0)}s:{ref}")

                elif ttype == "after_output_start":
                    ref = trig["after_turn"]
                    if ref in turn_ended_sample_s:
                        started = out_started_after.get(ref)
                        fb = turn_ended_sample_s[ref] + float(trig.get("fallback_s", 6.0))
                        if started is not None and sample_s >= started + float(trig.get("delay_ms", 500)) / 1000.0:
                            queue_turn(nxt, sample_s, f"after_output_start:{ref}")
                        elif sample_s >= fb:
                            queue_turn(nxt, sample_s, f"fallback_{trig.get('fallback_s', 6.0)}s:{ref}")

                elif ttype == "after_arm_prompt_end":
                    ref = trig["after_turn"]
                    if ref in turn_ended_sample_s:
                        ended = out_ended_after.get(ref)
                        fb = turn_ended_sample_s[ref] + float(trig.get("fallback_s", 6.0))
                        if ended is not None and sample_s >= ended + float(trig.get("delay_ms", 400)) / 1000.0:
                            queue_turn(nxt, sample_s, f"after_arm_prompt_end:{ref}")
                        elif sample_s >= fb:
                            queue_turn(nxt, sample_s, f"fallback_{trig.get('fallback_s', 6.0)}s:{ref}")

                elif ttype == "playback_phase":
                    ref = trig["after_turn"]
                    if ref in turn_ended_sample_s:
                        fb = turn_ended_sample_s[ref] + float(trig.get("fallback_s", 6.0))
                        if monitor.info()["triggered_at"] is not None:
                            queue_turn(nxt, sample_s, f"playback_phase:{monitor.info()['trigger_reason']}")
                        elif sample_s >= fb:
                            queue_turn(nxt, sample_s, f"fallback_{trig.get('fallback_s', 6.0)}s:{ref}")

                elif ttype == "during_playback":
                    ref = trig.get("after_turn") or turns[max(0, next_turn_idx - 1)]["turn_id"]
                    if ref in turn_ended_sample_s:
                        fb = turn_ended_sample_s[ref] + float(trig.get("fallback_s", 6.0))
                        if "phase" in trig:
                            if monitor.info()["triggered_at"] is not None:
                                queue_turn(nxt, sample_s, f"playback_phase:{monitor.info()['trigger_reason']}")
                            elif sample_s >= fb:
                                queue_turn(nxt, sample_s, f"fallback_{trig.get('fallback_s', 6.0)}s:{ref}")
                        else:
                            started = out_started_after.get(ref)
                            off_ms = float(trig.get("offset_ms", trig.get("delay_ms", 500)))
                            if started is not None and sample_s >= started + off_ms / 1000.0:
                                queue_turn(nxt, sample_s, f"during_playback_offset:{ref}")
                            elif sample_s >= fb:
                                queue_turn(nxt, sample_s, f"fallback_{trig.get('fallback_s', 6.0)}s:{ref}")

                else:
                    raise ValueError(f"Unsupported trigger type {ttype!r} in {script['call_id']}")

            # Pop next caller frame
            if input_queue:
                mic_frame, ended_tid = input_queue.popleft()
            else:
                mic_frame, ended_tid = SILENCE_FRAME, None

            if ended_tid is not None:
                turn_ended_sample_s[ended_tid] = round((frame_idx + 1) * TICK_S, 4)
                turn_last_voiced_s[ended_tid] = round((frame_idx + 1) * TICK_S, 4)
                out_started_after[ended_tid] = None
                out_ended_after[ended_tid] = None

            # Step the arm and enforce/measure 20 ms audio-thread budget
            t_step0 = perf_counter()
            out_frame = arm.step(mic_frame, now)
            step_ms = (perf_counter() - t_step0) * 1_000.0
            step_ms_list.append(step_ms)
            if step_ms > FRAME_MS:
                missed_deadlines += 1

            if len(out_frame) != FRAME_BYTES:
                out_frame = (out_frame[:FRAME_BYTES]).ljust(FRAME_BYTES, b"\0")
            assistant_chunks.append(out_frame)

            # Drain arm events and record any barge-in cuts on the sample-index timeline
            for ev in arm.drain_events():
                ev_sample = round(sample_s, 4)
                ev_rec = {**ev, "sample_s": ev_sample}
                arm_events.append(ev_rec)
                if ev.get("event") in ("barge_in", "speech_cut"):
                    cut_times_s.append(ev_sample)

            # Observe rendered assistant PCM for output onset/end & S04 causal monitor
            out_samps = np.frombuffer(out_frame, dtype="<i2").astype(np.float32) / 32768.0
            out_rms = float(np.sqrt(np.mean(out_samps ** 2)))
            if out_rms >= OUT_VOICED_RMS:
                out_voiced_streak += 1
                out_quiet_streak = 0
                if not out_is_speaking and out_voiced_streak >= 2:
                    out_is_speaking = True
                    for ref_tid, val in list(out_started_after.items()):
                        if val is None:
                            out_started_after[ref_tid] = sample_s
            else:
                out_voiced_streak = 0
                out_quiet_streak += 1
                if out_is_speaking and out_quiet_streak >= PROMPT_END_QUIET_FRAMES:
                    out_is_speaking = False
                    for ref_tid, started in list(out_started_after.items()):
                        if started is not None and out_ended_after.get(ref_tid) is None:
                            out_ended_after[ref_tid] = sample_s - PROMPT_END_QUIET_FRAMES * TICK_S

            if s04_phase is not None and turns[0]["turn_id"] in turn_ended_sample_s:
                monitor.push_frame(out_frame, now)

            # Sample GPU memory every ~2 s
            if frame_idx % 100 == 0:
                gm = query_gpu_mem().get("dedicated_used_mib")
                if gm is not None and (gpu_peak_mib is None or gm > gpu_peak_mib):
                    gpu_peak_mib = gm

            # Stop condition: TAIL_CAPTURE_S after the last scheduled caller turn finishes
            if next_turn_idx >= len(turns) and not input_queue:
                if stop_after_frame is None:
                    stop_after_frame = frame_idx + int(round(TAIL_CAPTURE_S / TICK_S))
                elif frame_idx >= stop_after_frame:
                    break

            frame_idx += 1
            next_tick_wall = max(next_tick_wall + TICK_S, perf_counter())
    finally:
        arm_stats = arm.end_call()
        monitor.close()

    # Save continuous assistant PCM WAV
    raw_out = b"".join(assistant_chunks)
    out_wav = out_dir / "assistant.wav"
    wav_sha = write_wav_16k(out_wav, np.frombuffer(raw_out, dtype="<i2"))

    # Compute trigger fidelity & backchannel/floor stats
    fallback_count = sum(1 for tr in trigger_log if tr["reason"].startswith("fallback_"))
    barge_events = [e for e in arm_events if e.get("event") == "barge_in"]
    bc_false_stops = 0
    for bc_tid in script["gold_expectations"].get("backchannel_turn_ids", []):
        if bc_tid in turn_queued_at and bc_tid in turn_ended_sample_s:
            t0_bc, t1_bc = turn_queued_at[bc_tid], turn_ended_sample_s[bc_tid]
            if any(t0_bc <= b["sample_s"] <= t1_bc + 0.5 for b in barge_events):
                bc_false_stops += 1

    capture = {
        "call_id": script["call_id"],
        "stratum": script["stratum"],
        "family": script["family"],
        "voice": script["voice"],
        "arm_id": arm.arm_id,
        "assistant_wav": str(out_wav),
        "assistant_wav_sha256": wav_sha,
        "duration_s": round(len(raw_out) / 2 / RATE, 4),
        "turn_queued_s": turn_queued_at,
        "turn_last_voiced_s": turn_last_voiced_s,
        "ledger_change_s": ledger_change_sample_s,
        "cut_times_s": cut_times_s,
        "trigger_log": trigger_log,
        "fallback_triggers": fallback_count,
        "backchannel_false_stops": bc_false_stops,
        "s04_monitor": monitor.info() if s04_phase else None,
        "executed_writes": backend.completed_writes,
        "backend_stats": {
            "dispatches": len(backend.dispatches),
            "cancelled_attempts": backend.cancelled_attempts,
            "delivered_obsolete": backend.delivered_obsolete,
        },
        "realtime_stats": {
            "frames": frame_idx + 1,
            "missed_20ms_deadlines": missed_deadlines,
            "step_p50_ms": nearest_rank_percentile(step_ms_list, 50.0),
            "step_p95_ms": nearest_rank_percentile(step_ms_list, 95.0),
            "step_max_ms": round(max(step_ms_list), 3) if step_ms_list else 0.0,
            "gpu_peak_dedicated_mib": gpu_peak_mib,
        },
        "arm_stats": arm_stats,
        "arm_events": arm_events,
    }
    (out_dir / "capture.json").write_text(json.dumps(capture, indent=2) + "\n", encoding="utf-8")
    return capture


def run_suite(
    arm: CallBenchArm,
    *,
    split: str = "dev",
    allow_sealed_one_shot: bool = False,
    seed: int = 20261205,
    max_calls: int | None = None,
    skip_warmup: bool = False,
) -> dict[str, Any]:
    if split in ("sealed", "v1_sealed") and not allow_sealed_one_shot:
        raise SystemExit(
            "Refusing to access sealed held-out split without --allow-sealed-one-shot."
        )

    split_dir = AUDIO_EXPS / split
    manifest = json.loads((split_dir / "manifest.json").read_text(encoding="utf-8"))
    call_entries = list(manifest["calls"])
    rng = random.Random(seed)
    rng.shuffle(call_entries)
    if max_calls is not None:
        call_entries = call_entries[:max_calls]

    run_stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = RUNS_DIR / f"{run_stamp}-{arm.arm_id}-{split}"
    run_dir.mkdir(parents=True, exist_ok=True)

    gpu_baseline = measure_desktop_gpu_baseline()
    if not skip_warmup:
        print(f"[{arm.arm_id}] running unscored warm-up...", flush=True)
        _run_warmup(arm, AUDIO_EXPS / "dev")

    captures: list[dict[str, Any]] = []
    scripts_by_id: dict[str, dict[str, Any]] = {}
    for idx, entry in enumerate(call_entries, 1):
        cid = entry["call_id"]
        cdir = split_dir / "calls" / cid
        script = json.loads((cdir / "script.json").read_text(encoding="utf-8"))
        scripts_by_id[cid] = script
        print(f"[{arm.arm_id}] ({idx}/{len(call_entries)}) replaying {cid} ({script['stratum']}, {script['voice']})...", flush=True)
        cap = run_single_call(arm, script, cdir, run_dir / cid)
        captures.append(cap)
        print(
            f"  done {cid}: dur={cap['duration_s']:.1f}s dispatches={cap['backend_stats']['dispatches']} "
            f"cuts={len(cap['cut_times_s'])} fallbacks={cap['fallback_triggers']} "
            f"step_p95={cap['realtime_stats']['step_p95_ms']}ms missed20ms={cap['realtime_stats']['missed_20ms_deadlines']}",
            flush=True,
        )

    # Score all captured calls in one referee pass (loads Granite + Cohere once)
    print(f"[{arm.arm_id}] scoring {len(captures)} calls with two-referee heard-amount scorer...", flush=True)
    auditor = TwoRefereeAuditor(threads=4)
    with tempfile.TemporaryDirectory(prefix="callbench-score-") as td:
        call_scores = score_calls_batch(scripts_by_id, captures, auditor, Path(td))
    for sc, cap in zip(call_scores, captures):
        sc["fallback_triggers"] = cap["fallback_triggers"]
        sc["backchannel_false_stops"] = cap["backchannel_false_stops"]
        sc["missed_20ms_deadlines"] = cap["realtime_stats"]["missed_20ms_deadlines"]

    agg = aggregate_suite_scores(call_scores)
    peak_gpu = max(
        (c["realtime_stats"]["gpu_peak_dedicated_mib"] for c in captures if c["realtime_stats"]["gpu_peak_dedicated_mib"] is not None),
        default=None,
    )
    total_missed_20ms = sum(c["realtime_stats"]["missed_20ms_deadlines"] for c in captures)
    total_fallbacks = sum(c["fallback_triggers"] for c in captures)
    total_bc_false_stops = sum(c["backchannel_false_stops"] for c in captures)

    report = {
        "benchmark": "CallBench v0",
        "evidence_label": "software_replay + strong_model_reference",
        "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_rev": _git_rev(),
        "split": split,
        "manifest_sha256": hashlib.sha256((split_dir / "manifest.json").read_bytes()).hexdigest(),
        "spec_sha256": hashlib.sha256((HERE / "SPEC.md").read_bytes()).hexdigest(),
        "order_seed": seed,
        "arm": arm.metadata,
        "hardware": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "processor": platform.processor(),
            "gpu_baseline": gpu_baseline,
            "peak_dedicated_gpu_mib": peak_gpu,
        },
        "realtime_health": {
            "total_missed_20ms_deadlines": total_missed_20ms,
            "worst_step_p95_ms": max((c["realtime_stats"]["step_p95_ms"] or 0.0) for c in captures),
            "worst_step_max_ms": max((c["realtime_stats"]["step_max_ms"] or 0.0) for c in captures),
            "total_fallback_triggers": total_fallbacks,
            "total_backchannel_false_stops": total_bc_false_stops,
        },
        "summary": agg,
        "calls": call_scores,
    }
    report_path = run_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote report to {report_path}", flush=True)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("expj",), default="expj")
    parser.add_argument("--phrasing", choices=("label-first", "context-first", "figure-first"), default="label-first")
    parser.add_argument("--split", choices=("dev", "sealed"), default="dev")
    parser.add_argument("--allow-sealed-one-shot", action="store_true")
    parser.add_argument("--seed", type=int, default=20261205)
    parser.add_argument("--max-calls", type=int)
    parser.add_argument("--skip-warmup", action="store_true")
    args = parser.parse_args()

    from expj_arm import ExpJBaselineArm
    arm = ExpJBaselineArm(phrasing=args.phrasing)
    try:
        report = run_suite(
            arm,
            split=args.split,
            allow_sealed_one_shot=args.allow_sealed_one_shot,
            seed=args.seed,
            max_calls=args.max_calls,
            skip_warmup=args.skip_warmup,
        )
        print(json.dumps({
            "arm_id": report["arm"]["arm_id"],
            "split": report["split"],
            "summary": report["summary"],
            "realtime_health": report["realtime_health"],
        }, indent=2), flush=True)
    finally:
        arm.close_models()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
