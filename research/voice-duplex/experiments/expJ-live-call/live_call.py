"""Run the local Windows live call or a reproducible paced replay."""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter, sleep

from amount_audit import audit_amounts
from audio import NemotronRecognizer, Wasapi, list_devices, recognizer, speak
from call import Call, FRAME_MS, PHRASINGS
from gpu_budget import GpuBudgetError, GpuBudgetMonitor, nvidia_smi_snapshot
from replay import OverlapReplay, Replay, measure, pace

REPO_ROOT = Path(__file__).resolve().parents[4]
NEMOTRON_NAME = "nemotron-3.5-asr-streaming-0.6b"
_REPO_NEMOTRON_PATH = REPO_ROOT / "audio" / "moneo-voice-tests" / "models" / NEMOTRON_NAME / f"{NEMOTRON_NAME}-Q8_0.gguf"
_HOME_NEMOTRON_PATH = Path.home() / "moneo-voice-tests" / "models" / NEMOTRON_NAME / f"{NEMOTRON_NAME}-Q8_0.gguf"
NEMOTRON_PATH = _REPO_NEMOTRON_PATH if _REPO_NEMOTRON_PATH.is_file() else _HOME_NEMOTRON_PATH


def gpu_mib():
    """Dedicated GPU memory in use (MiB), or None without nvidia-smi."""
    snap = nvidia_smi_snapshot()
    return {"used": int(snap["used_mib"]), "total": int(snap["total_mib"])} if snap else None


def resolve_locked_student():
    """Resolve and SHA-256-verify the promoted expQ Q3 student export (LOG 47)."""
    q3 = Path(__file__).resolve().parents[4] / "audio" / "experiments" / "expQ" / "q3"
    lock = json.loads((q3 / "lock.json").read_text(encoding="utf-8"))
    export = q3 / "fit" / lock["export"]
    actual_sha = hashlib.sha256(export.read_bytes()).hexdigest()
    if actual_sha != lock["sha"]:
        raise RuntimeError(f"Q3 student export SHA mismatch: {actual_sha[:12]} != {lock['sha'][:12]}")
    return f"student:{export}", lock["sha"]


def log(event):
    print(json.dumps(event, ensure_ascii=True), flush=True)


def pump(call, history=None):
    for event in call.drain_events():
        log(event)
        if history is not None:
            history.append(event)


def hardware(call, args, replay=None, history=None):
    def process(mic, at):
        return call.step(mic, at)[0] if replay is None else replay.step(mic, at)

    with Wasapi(
        args.input_device, args.output_device, process,
        monitor=replay is not None, synthetic_input=replay is not None and args.audit_amounts,
        resampler=args.resampler,
    ) as device:
        log({
            "event": "devices_open", "input": device.input["name"], "output": device.output["name"],
            "sample_rate": int(device.output["defaultSampleRate"]),
        })
        deadline = perf_counter() + (45 if replay else args.seconds or float("inf"))
        try:
            while perf_counter() < deadline and (replay is None or not replay.finished):
                if not device.stream.is_active():
                    raise RuntimeError("The WASAPI duplex stream stopped")
                pump(call, history)
                sleep(0.02)
        finally:
            pump(call, history)
    log({"event": "devices_closed", "duplex_callbacks": device.callbacks, "duplex_flags": device.callback_flags})
    return device


def run_overlap_replay(call, args):
    replay, history = OverlapReplay(call, args.interrupt_after_ms, args.echo_db, args.mix_mic, args.backchannel), []
    if args.hardware:
        hardware(call, args, replay, history)
    else:
        pace(replay, perf_counter() + 45, lambda: pump(call, history))
    pump(call, history)
    summary = replay.verify(history)[0]
    summary.update(backchannel=args.backchannel, controller=call.controller.stats() if call.controller else None, echo_db=args.echo_db,
                   mix_mic=args.mix_mic, hardware=args.hardware, finished=replay.finished)
    log(summary)
    if summary["failures"] or not replay.finished:
        raise RuntimeError("The overlap replay failed. See the overlap_replay_failed event.")


def run_replay(call, args):
    if args.overlap:
        return run_overlap_replay(call, args)
    replay, history = Replay(call, args.interrupt_after_ms), []
    decode = recognizer(args.audit_model, args.download_model) if args.audit_amounts else None
    device = None
    digital = None
    if args.hardware:
        device = hardware(call, args, replay, history)
    else:
        pace(replay, perf_counter() + 45, lambda: pump(call, history))
    pump(call, history)
    if not replay.finished:
        raise RuntimeError("Replay did not finish within 45 seconds")
    summary, endpoints, cut = replay.verify(history)
    log(summary)
    if args.hardware:
        digital = measure(replay, endpoints, cut, device.monitor_frames, min_score=0.8)
        log({
            "event": "hardware_measurement",
            "loopback_flags": device.monitor_flags,
            "loopback_error": device.monitor_error,
            "digital_output": digital,
            "speaker_to_microphone": None if args.audit_amounts else measure(
                replay, endpoints, cut, device.mic_frames, min_score=0.5
            ),
        })
    if decode is not None:
        audit = audit_amounts(replay, endpoints, cut, decode, device, digital)
        audit["phrasing"] = args.phrasing
        log(audit)
        if audit["failures"]:
            raise RuntimeError("The amount audit could not verify the output. See the amount_audit event.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("devices", help="list WASAPI microphones and speakers")
    live = modes.add_parser("live", help="take input from the microphone and play replies")
    replay = modes.add_parser("replay", help="exercise all speech components with synthetic speech")
    live.add_argument("--seconds", type=float, help="stop after this many seconds (default: Ctrl+C)")
    replay.add_argument("--hardware", action="store_true", help="play through WASAPI and measure playback")
    replay.add_argument("--audit-amounts", action="store_true", help="decode finance totals offline after replay")
    replay.add_argument("--audit-model", default="small.en", help="offline output recognizer name or local path")
    replay.add_argument("--interrupt-after-ms", type=int, default=500, help="grocery output before fixture interruption")
    replay.add_argument("--overlap", action="store_true", help="backchannel then floor-take over the first reply")
    replay.add_argument("--echo-db", type=float, help="--overlap: mix the call's own output into the mic at this level")
    replay.add_argument("--backchannel", default="Mm-hmm.", help="--overlap: what the fixture says over the reply")
    replay.add_argument("--mix-mic", action="store_true", help="--overlap --hardware: add the real microphone to the fixture")
    for mode in (live, replay):
        mode.add_argument("--engine", choices=("session", "legacy"),
                          help="session (live default): integrated expL call, council plan item 4; legacy (replay default): the original single-reply call")
        mode.add_argument("--interpreter", choices=("rules", "lm", "legacy-regex", "slm-granite", "hybrid-granite", "slm-qwen3", "hybrid-qwen3", "slm-smollm2", "hybrid-smollm2"), default="rules",
                          help="session engine: tagger + rules control, fine-tuned compact SLM/hybrid + verifier, Ollama LM, or legacy-regex")
        mode.add_argument("--lm-model", default="qwen3:1.7b", help="Ollama model for --interpreter lm")
        mode.add_argument("--read-only", action="store_true", help="refuse writes instead of approval-gated sandbox writes")
        mode.add_argument("--asr", choices=("whisper", "nemotron"), default="nemotron",
                          help="streaming Nemotron 3.5 (default) or endpoint Whisper")
        mode.add_argument("--resampler", choices=("fir", "linear"), default="linear",
                          help="16/48 kHz conversion: stateful FIR or the original linear/box path")
        mode.add_argument("--phrasing", choices=PHRASINGS, default=None,
                          help="order of figure and context (default: label-first in session, context-first in legacy)")
        mode.add_argument("--input-device", type=int, help="WASAPI input index")
        mode.add_argument("--output-device", type=int, help="WASAPI output index")
        mode.add_argument("--model", help="Whisper model name/path or local Nemotron GGUF path")
        mode.add_argument("--download-model", action="store_true", help="allow Whisper model downloads on startup")
        mode.add_argument("--threshold", type=float, default=0.009, help="voice RMS threshold, 0 to 1")
        mode.add_argument("--controller", default="student",
                          help="echo-aware barge-in: student (default, LOG 47), none, head-r3, full-r3, head, released, head-int8, head-gpu, expP weights, or student:<expQ export>")
        mode.add_argument("--controller-threshold", type=float, default=0.5, help="P(STOP) that cuts a playing reply")
        mode.add_argument("--controller-threads", type=int, default=2, help="CPU threads for the controller (2 for student)")
        mode.add_argument("--turn-end", choices=("smart-turn-sava", "smart-turn-v3", "sava", "energy360", "energy700"), default=None,
                          help="turn-end detector (default: smart-turn-sava in session [LOG 57], energy360 in legacy)")
        mode.add_argument("--cut-policy", choices=("span-safe-repair", "cut-repair", "immediate"), default="span-safe-repair",
                          help="session barge-in cut policy (default: span-safe-repair [Plan item 5])")
        mode.add_argument("--tts", choices=("sapi", "phonon", "pocket", "kokoro"), default="sapi",
                          help="local TTS voice (default: sapi; pocket=Kyutai Pocket TTS streaming neural [LOG 61])")
        mode.add_argument("--stream-tts", action="store_true",
                          help="stream Pocket/Kokoro TTS frames incrementally for <100 ms TTFA")
        mode.add_argument("--confirm-asr", choices=("none", "parakeet-v3", "parakeet-ultra", "parakeet-unified", "rumble-2-flash"), default="none",
                          help="selective secondary endpoint ASR rescue and write-amount cross-check")
        mode.add_argument("--confirm-asr-backend", choices=("gpu", "cpu"), default="gpu",
                          help="backend for --confirm-asr (default: gpu Vulkan RTX 3050)")
        mode.add_argument("--no-aec", action="store_true",
                          help="disable causal PBFDAF acoustic echo cancellation")
        mode.add_argument("--no-gpu-budget", action="store_true", help="disable failing on GPU budget breach/spill")
    args = parser.parse_args()
    if args.mode == "devices":
        list_devices()
        return 0
    if not 0 < args.threshold < 1:
        parser.error("--threshold must be between 0 and 1")
    if args.mode == "live" and args.seconds is not None and not args.seconds > 0:
        parser.error("--seconds must be positive")
    if args.mode == "replay" and not args.hardware and (args.input_device is not None or args.output_device is not None):
        parser.error("device indices require replay --hardware")
    if args.mode == "replay" and (args.interrupt_after_ms <= 0 or args.interrupt_after_ms % FRAME_MS):
        parser.error(f"--interrupt-after-ms must be a positive multiple of {FRAME_MS}")

    if args.engine is None:
        args.engine = "session" if args.mode == "live" else "legacy"
    if args.phrasing is None:
        args.phrasing = "label-first" if args.engine == "session" else "context-first"
    if args.turn_end is None:
        args.turn_end = "smart-turn-sava" if args.engine == "session" else "energy360"
    if args.mode == "replay" and args.engine == "session":
        parser.error("use session_replay.py (or expS-callbench) to replay the integrated session engine")

    call = None
    stream_recognize = None
    confirm_recognize = None
    turn_end_fn = None
    gpu_monitor = GpuBudgetMonitor(
        check_ollama=(args.engine == "session" and args.interpreter == "lm"),
        enforce=not args.no_gpu_budget,
    )
    gpu_report = None
    try:
        gpu_baseline = gpu_monitor.start()
        recognize = None
        if args.asr == "nemotron":
            stream_recognize = NemotronRecognizer(args.model or NEMOTRON_PATH)
        else:
            recognize = recognizer(args.model or "tiny.en", args.download_model)
        controller = None
        student_sha = None
        if args.controller in ("", "none"):
            args.controller = None
        if args.controller == "student":
            args.controller, student_sha = resolve_locked_student()
        if args.controller:
            from overlap import OverlapController
            if args.controller in ("head-int8", "head-gpu") or args.controller.startswith("student:"):
                sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "expQ-controller-distill"))
                from q_adapter import ExperimentController as OverlapController
            controller = OverlapController(args.controller, args.controller_threshold, args.controller_threads)
        if args.engine == "session":
            from audio import EndpointASRRecognizer
            from callbench_adapter import CONFIRM_ASR_MODELS
            from session_call import SessionCall, make_interpreter, make_session
            from turn_end import make_turn_end
            from tts_engines import make_tts
            end_frames, turn_end_fn = make_turn_end(args.turn_end)
            tts_fn = speak if args.tts == "sapi" else make_tts(args.tts)
            stream_tts_fn = tts_fn.stream if (args.stream_tts and hasattr(tts_fn, "stream")) else None
            if args.confirm_asr and args.confirm_asr != "none":
                cpath = CONFIRM_ASR_MODELS[args.confirm_asr]
                confirm_recognize = EndpointASRRecognizer(cpath, backend=args.confirm_asr_backend)
            interp = make_interpreter(args.interpreter, args.lm_model)
            if hasattr(interp, "warm_up"):
                interp.warm_up()
                gpu_monitor.mark_warmed()
            span_safe = args.cut_policy == "span-safe-repair"
            repair_pfx = args.cut_policy in ("span-safe-repair", "cut-repair")
            session = make_session(phrasing=args.phrasing, allow_writes=not args.read_only)
            from dataclasses import replace as dc_replace
            session.policy = dc_replace(session.policy, repair_prefix=repair_pfx)
            call = SessionCall(
                recognize, tts_fn, args.threshold, phrasing=args.phrasing,
                stream_recognize=stream_recognize, controller=controller,
                interpreter=interp, session=session,
                end_frames=end_frames, turn_end_fn=turn_end_fn,
                span_safe_cut=span_safe,
                use_aec=not args.no_aec,
                confirm_recognize=confirm_recognize,
                stream_synthesize=stream_tts_fn,
            )
        else:
            call = Call(recognize, speak, args.threshold, args.phrasing, stream_recognize=stream_recognize,
                        controller=controller)
        log({
            "event": "call_config",
            "engine": args.engine,
            "interpreter": args.interpreter if args.engine == "session" else None,
            "lm_model": args.lm_model if (args.engine == "session" and args.interpreter == "lm") else None,
            "asr": args.asr,
            "tts": args.tts,
            "phrasing": args.phrasing,
            "cut_policy": args.cut_policy if args.engine == "session" else "immediate",
            "turn_end": args.turn_end,
            "controller": args.controller,
            "student_sha": student_sha[:12] if student_sha else None,
            "gpu_baseline": gpu_baseline,
        })
        if args.mode == "live":
            hardware(call, args)
        else:
            run_replay(call, args)
        gpu_report = gpu_monitor.stop()
        log({"event": "gpu_budget", **gpu_report})
        if gpu_monitor.enforce and not gpu_report["passed"]:
            raise GpuBudgetError("; ".join(gpu_report["failures"]))
    except KeyboardInterrupt:
        return 130
    except (RuntimeError, OSError, ValueError) as error:
        print(f"expJ: {error}", file=sys.stderr)
        return 1
    finally:
        if gpu_report is None:
            gpu_report = gpu_monitor.stop()
            log({"event": "gpu_budget", **gpu_report})
        gpu_monitor.close()
        if call:
            call.close()
            if hasattr(call, "session"):
                interp_stats = (
                    call.interpreter.summary_stats()
                    if hasattr(call.interpreter, "summary_stats")
                    else getattr(call.interpreter, "stats", None)
                )
                log({
                    "event": "session_stats",
                    **call.session.stats,
                    "timing": call.timing_stats(),
                    "interpreter_stats": interp_stats,
                })
            if call.controller is not None:
                log({"event": "controller_stats", **call.controller.stats()})
                call.controller.close()
        if turn_end_fn is not None and hasattr(turn_end_fn, "close"):
            if hasattr(turn_end_fn, "stats"):
                log({"event": "turn_end_stats", **turn_end_fn.stats()})
            turn_end_fn.close()
        if stream_recognize is not None:
            stream_recognize.close()
        if confirm_recognize is not None:
            confirm_recognize.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
