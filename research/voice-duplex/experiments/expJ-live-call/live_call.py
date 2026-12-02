"""Run the local Windows live call or a reproducible paced replay."""

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter, sleep

from amount_audit import audit_amounts
from audio import NemotronRecognizer, Wasapi, list_devices, recognizer, speak
from call import Call, FRAME_MS, PHRASINGS
from replay import OverlapReplay, Replay, measure, pace

NEMOTRON_NAME = "nemotron-3.5-asr-streaming-0.6b"
NEMOTRON_PATH = Path.home() / "moneo-voice-tests" / "models" / NEMOTRON_NAME / f"{NEMOTRON_NAME}-Q8_0.gguf"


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
        mode.add_argument("--asr", choices=("whisper", "nemotron"), default="whisper",
                          help="endpoint Whisper or streaming Nemotron 3.5")
        mode.add_argument("--resampler", choices=("fir", "linear"), default="linear",
                          help="16/48 kHz conversion: stateful FIR or the original linear/box path")
        mode.add_argument("--phrasing", choices=PHRASINGS, default="context-first", help="order of figure and context")
        mode.add_argument("--input-device", type=int, help="WASAPI input index")
        mode.add_argument("--output-device", type=int, help="WASAPI output index")
        mode.add_argument("--model", help="Whisper model name/path or local Nemotron GGUF path")
        mode.add_argument("--download-model", action="store_true", help="allow Whisper model downloads on startup")
        mode.add_argument("--threshold", type=float, default=0.009, help="voice RMS threshold, 0 to 1")
        mode.add_argument("--controller", help="echo-aware barge-in: student (recommended, LOG 47), head-r3, full-r3, head, released, head-int8, head-gpu, expP weights, or student:<expQ export>")
        mode.add_argument("--controller-threshold", type=float, default=0.5, help="P(STOP) that cuts a playing reply")
        mode.add_argument("--controller-threads", type=int, default=4, help="CPU threads for the controller")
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

    call = None
    stream_recognize = None
    try:
        recognize = None
        if args.asr == "nemotron":
            stream_recognize = NemotronRecognizer(args.model or NEMOTRON_PATH)
        else:
            recognize = recognizer(args.model or "tiny.en", args.download_model)
        controller = None
        if args.controller == "student":
            # The promoted expQ student (LOG 47): the export locked in audio/experiments/expQ/q3/lock.json.
            q3 = Path(__file__).resolve().parents[4] / "audio" / "experiments" / "expQ" / "q3"
            lock = json.loads((q3 / "lock.json").read_text())
            args.controller = f"student:{q3 / 'fit' / lock['export']}"
        if args.controller:
            from overlap import OverlapController
            if args.controller in ("head-int8", "head-gpu") or args.controller.startswith("student:"):
                sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "expQ-controller-distill"))
                from q_adapter import ExperimentController as OverlapController
            controller = OverlapController(args.controller, args.controller_threshold, args.controller_threads)
        call = Call(recognize, speak, args.threshold, args.phrasing, stream_recognize=stream_recognize,
                    controller=controller)
        if args.mode == "live":
            hardware(call, args)
        else:
            run_replay(call, args)
    except KeyboardInterrupt:
        return 130
    except (RuntimeError, OSError, ValueError) as error:
        print(f"expJ: {error}", file=sys.stderr)
        return 1
    finally:
        if call:
            call.close()
            if call.controller is not None:
                log({"event": "controller_stats", **call.controller.stats()})
                call.controller.close()
        if stream_recognize is not None:
            stream_recognize.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
