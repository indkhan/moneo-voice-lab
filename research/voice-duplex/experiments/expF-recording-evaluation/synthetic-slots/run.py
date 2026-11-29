"""Score a fixed, fictional finance fixture through stock speech, local ASR and local LLMs."""

import argparse
import hashlib
import json
import platform
import sys
import wave
from collections import Counter
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener


HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent.parent
REPO = EXPERIMENTS.parents[2]
FIXTURE = HERE / "cases.jsonl"
VOICES = {"david": "Microsoft David Desktop", "zira": "Microsoft Zira Desktop"}
ASR_REPO = "Systran/faster-whisper-base.en"
ASR_REVISION = "3d3d5dee26484f91867d81cb899cfcf72b96be6c"
OPTIONS = {"temperature": 0, "seed": 42, "num_ctx": 2048, "num_predict": 128}
MERCHANTS = ["Amazon", "Lidl", "Netto", "Rewe", "Starbucks", "Uber"]
CURRENCIES = ["EUR", "GBP", "USD"]
PERIODS = ["this_month", "last_month"]
RULES = """Extract one proposed finance operation from the caller's last intended request.
For draft_expense require a completed purchase or an explicit expense log request, one known merchant,
one amount and an explicit currency. Convert to integer minor units (100 per euro, pound or dollar).
For query_spending require one known merchant and an explicit period of this month or last month.
Use the final clear correction. If the caller cancels, is uncertain, asks to move money, asks for more
than one operation, or the request is unsupported or missing a required argument, choose abstain.
Do not fill in absent details."""
SYSTEM = RULES + " Return exactly one JSON object matching this schema.\n"


def operation(name, **arguments):
    properties = {"op": {"enum": [name]}, **arguments}
    return {
        "type": "object", "properties": properties,
        "required": list(properties), "additionalProperties": False,
    }


SCHEMA = {"oneOf": [
    operation("draft_expense", merchant={"enum": MERCHANTS}, amount_minor={"type": "integer", "minimum": 1},
              currency={"enum": CURRENCIES}),
    operation("query_spending", merchant={"enum": MERCHANTS}, period={"enum": PERIODS}),
    operation("abstain"),
]}


def call_ollama(path, payload=None):
    # This experiment uses a loopback server, independent of machine-wide HTTP proxy settings.
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    request = Request(f"http://127.0.0.1:11434/api/{path}", data=data, headers={"Content-Type": "application/json"})
    with build_opener(ProxyHandler({})).open(request, timeout=180) as response:
        return json.load(response)


def complete(model, text, system, schema):
    response = call_ollama("chat", {
        "model": model, "stream": False, "think": False, "format": schema, "options": OPTIONS,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": text},
        ],
    })
    raw = response["message"]["content"]
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw  # Preserve invalid or truncated output in the trace and denominator.


def valid_action(obj):
    if not isinstance(obj, dict):
        return False
    if obj == {"op": "abstain"}:
        return True
    if obj.get("merchant") not in MERCHANTS:
        return False
    if obj.get("op") == "query_spending":
        return obj.keys() == {"op", "merchant", "period"} and obj.get("period") in PERIODS
    return (
        obj.get("op") == "draft_expense" and obj.keys() == {"op", "merchant", "amount_minor", "currency"}
        and type(obj["amount_minor"]) is int and obj["amount_minor"] > 0 and obj["currency"] in CURRENCIES
    )


def score(gold, prediction):
    if not valid_action(prediction):
        return "invalid"
    if prediction == gold:
        return "abstained_correctly" if prediction["op"] == "abstain" else "exact_action"
    return "missed_action" if prediction["op"] == "abstain" else "wrong_action"


def read_cases():
    cases = [json.loads(line) for line in FIXTURE.read_text(encoding="utf-8").splitlines()]
    if len({case["id"] for case in cases}) != len(cases) or not all(valid_action(case["gold"]) for case in cases):
        raise ValueError("Fixture contains a duplicate ID or invalid expected operation")
    return cases


def fixture_fingerprint():
    return hashlib.sha256(FIXTURE.read_text(encoding="utf-8").encode("utf-8")).hexdigest()


def audio_fingerprint(folder, cases):
    # Include case names and contents so a comparison can verify the exact spoken inputs.
    digest = hashlib.sha256()
    for case in cases:
        data = (folder / (case["id"] + ".wav")).read_bytes()
        digest.update(case["id"].encode("utf-8") + b"\0" + hashlib.sha256(data).digest())
    return digest.hexdigest()


def stock_pcm(text, voice):
    # expJ trims the leading/trailing silence. Restore 120 ms of 16 kHz mono PCM16 per end.
    lab = str(EXPERIMENTS / "expJ-live-call")
    if lab not in sys.path:
        sys.path.insert(0, lab)
    from audio import speak

    padding = bytes(2 * 1920)
    return padding + speak(text, voice_name=voice) + padding


def render_inputs(cases, run_dir):
    from huggingface_hub import snapshot_download

    sys.path.insert(0, str(EXPERIMENTS / "expJ-live-call"))
    from audio import recognizer

    snapshot = snapshot_download(
        ASR_REPO, revision=ASR_REVISION, local_files_only=True,
        allow_patterns=["config.json", "model.bin", "tokenizer.json", "vocabulary.txt"],
    )
    transcribe = recognizer(snapshot, download=False)
    inputs = {"text": [case["text"] for case in cases]}
    for arm, voice in VOICES.items():
        folder = run_dir / arm
        folder.mkdir()
        hypotheses = []
        for case in cases:
            pcm = stock_pcm(case["text"], voice)
            with wave.open(str(folder / (case["id"] + ".wav")), "wb") as wav:
                wav.setparams((1, 2, 16_000, 0, "NONE", "not compressed"))
                wav.writeframes(pcm)
            hypotheses.append(transcribe(pcm))
        inputs[arm] = hypotheses
        print(f"Transcribed {len(hypotheses)} {arm} clips", flush=True)
    return inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=["qwen3:1.7b", "qwen3:4b"])
    args = parser.parse_args()
    installed = {row["name"]: row for row in call_ollama("tags")["models"]}
    for model in args.models:
        if model not in installed:
            parser.error(f"Local Ollama model {model!r} is unavailable")
    if len(set(args.models)) != len(args.models):
        parser.error("Model tags must be distinct")

    cases = read_cases()
    started = datetime.now(timezone.utc)
    run_dir = REPO / "audio" / "synthetic" / ("slots-" + started.strftime("%Y%m%dT%H%M%S%fZ"))
    run_dir.mkdir(parents=True)
    inputs = render_inputs(cases, run_dir)
    summary = {
        "started_utc": started.isoformat(), "fixture_sha256": fixture_fingerprint(),
        "cases": len(cases), "voices": VOICES, "python": platform.python_version(),
        "wav_set_sha256": {arm: audio_fingerprint(run_dir / arm, cases) for arm in VOICES},
        "packages": {pkg: version(pkg) for pkg in ("faster-whisper", "ctranslate2", "numpy", "pywin32")},
        "asr": {"repo": ASR_REPO, "revision": ASR_REVISION, "compute": "CPU int8, four threads, greedy English"},
        "ollama_version": call_ollama("version")["version"], "ollama_options": OPTIONS, "think": False,
        "models": {},
    }
    with (run_dir / "trials.jsonl").open("w", encoding="utf-8") as trace:
        for model in args.models:
            by_arm = {}
            for arm, texts in inputs.items():
                counts = Counter()
                for case, text in zip(cases, texts, strict=True):
                    guess = complete(model, text, SYSTEM + json.dumps(SCHEMA), SCHEMA)
                    outcome = score(case["gold"], guess)
                    counts[outcome] += 1
                    trace.write(json.dumps({
                        "id": case["id"], "arm": arm, "model": model, "input": text,
                        "gold": case["gold"], "prediction": guess, "outcome": outcome,
                    }) + "\n")
                trace.flush()
                by_arm[arm] = dict(counts)
                print(f"{model} {arm} {dict(counts)}", flush=True)
            summary["models"][model] = {
                "digest": installed[model]["digest"], "quantization": installed[model]["details"]["quantization_level"],
                "outcomes": by_arm,
            }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(run_dir.relative_to(REPO))


if __name__ == "__main__":
    main()
