"""Compare typed function proposals on the fixed synthetic finance fixture."""

import argparse
import base64
import hashlib
import io
import json
import os
import sys
import time
import wave
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

import av
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "synthetic-slots"))
import run as slots
from score_predictions import evaluate


MODEL = "gpt-realtime-2.1"
URL = "wss://api.openai.com/v1/realtime?model=" + MODEL


def session_config():
    tools = []
    for variant in slots.SCHEMA["oneOf"]:
        props = variant["properties"]
        arguments = {key: {"type": "string", **value} for key, value in props.items() if key != "op"}
        tools.append({
            "type": "function", "name": props["op"]["enum"][0],
            "parameters": {"type": "object", "properties": arguments,
                           "required": list(arguments), "additionalProperties": False},
        })
    return {
        "type": "realtime", "output_modalities": ["text"],
        "audio": {"input": {"format": {"type": "audio/pcm", "rate": 24000},
                            "turn_detection": None, "noise_reduction": None}},
        "instructions": slots.RULES + "\nCall exactly one function for the proposed operation.",
        "tools": tools, "tool_choice": "required", "parallel_tool_calls": False,
        "reasoning": {"effort": "low"}, "max_output_tokens": 256,
    }


def wire_pcm(pcm):
    frame = av.AudioFrame.from_ndarray(np.frombuffer(pcm, dtype="<i2")[None, :], format="s16", layout="mono")
    frame.sample_rate = 16000
    converter = av.AudioResampler(format="s16", layout="mono", rate=24000)
    frames = converter.resample(frame) + converter.resample(None)
    return b"".join(f.to_ndarray().astype("<i2", copy=False).tobytes() for f in frames)


def render(arm, cases):
    """Generate in memory. The WAV-set digest matches synthetic-slots/audio_fingerprint."""
    inputs = {}
    digest = hashlib.sha256()
    for case in cases:
        pcm = slots.stock_pcm(case["text"], slots.VOICES[arm])
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            wav.writeframes(pcm)
        cid = case["id"]
        digest.update(cid.encode() + b"\0" + hashlib.sha256(buf.getbuffer()).digest())
        inputs[cid] = wire_pcm(pcm)
    return inputs, digest.hexdigest()


def receive(sock, expected, deadline):
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f"Timed out waiting for {expected}")
        sock.settimeout(remaining)
        payload = sock.recv()
        if not payload:
            raise ConnectionError(f"Socket closed before {expected}")
        event = json.loads(payload)
        if event["type"] == "error":
            raise RuntimeError("Realtime error: " + str(event["error"].get("code") or "unknown"))
        if event["type"] == expected:
            return event


def prediction(response):
    if response.get("status") != "completed":
        return None
    # A completed response can include an assistant message before its function call.
    calls = [item for item in response.get("output", []) if item.get("type") == "function_call"]
    if len(calls) != 1:
        return None
    item = calls[0]
    if item.get("status", "completed") != "completed":
        return None
    try:
        args = json.loads(item["arguments"])
    except (KeyError, TypeError, ValueError):
        return None
    if not isinstance(args, dict) or "op" in args:
        return None
    action = {"op": item.get("name"), **args}
    return action if slots.valid_action(action) else None


def classify(sock, audio):
    deadline = time.monotonic() + 60
    receive(sock, "session.created", deadline)
    sock.send(json.dumps({"type": "session.update", "session": session_config()}))
    session = receive(sock, "session.updated", deadline)["session"]
    # Each short fixture fits in one append. Commit supplies the same known endpoint to each system.
    sock.send(json.dumps({"type": "input_audio_buffer.append", "audio": base64.b64encode(audio).decode("ascii")}))
    sock.send(json.dumps({"type": "input_audio_buffer.commit"}))
    receive(sock, "input_audio_buffer.committed", deadline)
    sock.send(json.dumps({"type": "response.create"}))
    response = receive(sock, "response.done", deadline)["response"]
    return {"prediction": prediction(response), "model": session.get("model"), "status": response.get("status"),
            "output": response.get("output"), "usage": response.get("usage")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--voice", choices=slots.VOICES, help="Default evaluates both stock voices")
    parser.add_argument("--live", action="store_true", help="Send the generated fixtures to the paid OpenAI Realtime API")
    args = parser.parse_args()
    if args.live:
        key = os.environ.get("OPENAI_API_KEY")
        if not key:
            parser.error("--live requires OPENAI_API_KEY")
        try:
            from websocket import WebSocketException, create_connection
        except ImportError:
            parser.error("--live requires the websocket-client package")

    cases = slots.read_cases()
    arms = [args.voice] if args.voice else list(slots.VOICES)
    summary = {"mode": "live" if args.live else "dry-run", "model": MODEL,
               "fixture_sha256": slots.fixture_fingerprint(), "cases_per_voice": len(cases),
               "session": session_config(), "arms": {}}
    inputs = {}
    for arm in arms:
        inputs[arm], digest = render(arm, cases)
        summary["arms"][arm] = {"wav_set_sha256": digest,
                                "wire_audio_seconds": round(sum(map(len, inputs[arm].values())) / 48000, 3)}
    if not args.live:
        print(json.dumps(summary, indent=2))
        return

    started = datetime.now(timezone.utc)
    folder = slots.REPO / "audio" / "synthetic" / ("realtime-" + started.strftime("%Y%m%dT%H%M%S%fZ"))
    folder.mkdir(parents=True)
    summary["started_utc"] = started.isoformat()
    print(folder.relative_to(slots.REPO), flush=True)
    rows = {arm: [] for arm in arms}
    try:
        for arm in arms:
            with (folder / f"{arm}.jsonl").open("x", encoding="utf-8") as trace:
                for cid, audio in inputs[arm].items():
                    try:
                        with closing(create_connection(URL, header={"Authorization": "Bearer " + key},
                                                       timeout=15, redirect_limit=0)) as sock:
                            row = classify(sock, audio)
                    except (WebSocketException, OSError, RuntimeError, ValueError, KeyError) as exc:
                        row = {"prediction": None, "error": type(exc).__name__}
                        if isinstance(exc, RuntimeError):
                            row["detail"] = str(exc)
                    row["id"] = cid
                    rows[arm].append(row)
                    trace.write(json.dumps(row) + "\n")
                    trace.flush()
                    if "error" in row:
                        raise SystemExit("Live trial stopped after a session error. See the trace and summary.")
    finally:
        for arm in arms:
            summary["arms"][arm]["scores"] = evaluate(cases, rows[arm])
        (folder / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
