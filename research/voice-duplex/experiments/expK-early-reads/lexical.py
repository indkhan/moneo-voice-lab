"""Offline lexical baseline for speculative November spending reads."""

import argparse
import hashlib
import json
import platform
import re
from importlib.metadata import version
from pathlib import Path
from statistics import median, quantiles
from time import perf_counter

from faster_whisper import WhisperModel
from huggingface_hub import snapshot_download

from fixtures import load_examples, load_pcm


MODEL_REVISION = "3d3d5dee26484f91867d81cb899cfcf72b96be6c"
ROOT = Path(__file__).resolve().parents[4]
OUTPUT = ROOT / "audio" / "experiments" / "expK" / "lexical.json"

CATEGORIES = {
    "groceries": r"\b(?:grocer(?:y|ies)|supermarkets?)\b",
    "transport": r"\b(?:transport(?:ation)?|transit)\b",
}
READ = re.compile(r"\b(?:spent|spend|spending|expenses?|expenditures?|costs?|outgoings?|paid|money went)\b")
REQUEST = re.compile(r"\b(?:how much|what (?:did|was|were)|total|amount|show|tell|look up)\b")
VETO = re.compile(
    r"\b(?:actually|instead|sorry|rather|scratch|wait|not|never|don't|didn't|"
    r"add|delete|remove|move|change|edit|log|record|categorize|categorise|"
    r"reclassify|transfer|rename|set|budget|compare|versus|estimate|suppose|next|"
    r"january|february|march|april|may|june|july|august|september|"
    r"october|december)\b"
)


def route(transcript):
    text = transcript.lower().replace("?", "'")
    if not re.search(r"\bnovember\b", text) or VETO.search(text):
        return "defer"
    if not READ.search(text) or not REQUEST.search(text):
        return "defer"
    categories = [category for category, pattern in CATEGORIES.items() if re.search(pattern, text)]
    return categories[0] if len(categories) == 1 else "defer"


def decode(model, samples):
    segments, _ = model.transcribe(
        samples, language="en", beam_size=1, condition_on_previous_text=False
    )
    return " ".join(segment.text.strip() for segment in segments)


def score(rows, always_defer=False):
    counts = dict(correct_dispatch=0, correct_defer=0, wrong_dispatch=0,
                  wrong_category=0, missed=0)
    for row in rows:
        label = row["label"]
        prediction = "defer" if always_defer else row["prediction"]
        if prediction == label:
            key = "correct_defer" if label == "defer" else "correct_dispatch"
        elif prediction == "defer":
            key = "missed"
        elif label == "defer":
            key = "wrong_dispatch"
        else:
            key = "wrong_category"
        counts[key] += 1
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("development", "test"), required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    splits = ("test",) if args.stage == "test" else ("train", "dev")
    output = args.output or (
        OUTPUT if args.stage == "test" else OUTPUT.with_name("lexical-development.json")
    )
    examples = [example for example in load_examples() if example["split"] in splits]
    if not examples:
        parser.error(f"No fixtures for {args.stage}")

    snapshot = snapshot_download(
        "Systran/faster-whisper-base.en", revision=MODEL_REVISION, local_files_only=True,
        allow_patterns=("config.json", "model.bin", "tokenizer.json", "vocabulary.txt"),
    )
    model = WhisperModel(snapshot, device="cpu", compute_type="int8", cpu_threads=4,
                         local_files_only=True)
    decode(model, load_pcm(examples[0]))

    rows = []
    fingerprint = hashlib.sha256()
    for example in sorted(examples, key=lambda item: item["id"]):
        samples = load_pcm(example)
        fingerprint.update(json.dumps(example, sort_keys=True).encode())
        fingerprint.update(samples.astype("<f4", copy=False).tobytes())
        start = perf_counter()
        transcript = decode(model, samples)
        prediction = route(transcript)
        elapsed = (perf_counter() - start) * 1000
        rows.append(dict(id=example["id"], split=example["split"], label=example["label"],
                         transcript=transcript, prediction=prediction, warm_ms=elapsed))

    summary = {}
    for split in splits:
        subset = [row for row in rows if row["split"] == split]
        times = [row["warm_ms"] for row in subset]
        summary[split] = dict(
            n=len(subset), lexical=score(subset), all_defer=score(subset, always_defer=True),
            warm_p50_ms=round(median(times), 2) if times else None,
            warm_p95_ms=round(quantiles(times, n=100, method="inclusive")[94], 2)
            if len(times) > 1 else round(times[0], 2) if times else None,
        )
    metadata = dict(
        fixture_sha256=fingerprint.hexdigest(), model_revision=MODEL_REVISION,
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        python=platform.python_version(), platform=platform.platform(), processor=platform.processor(),
        packages={package: version(package) for package in
                  ("faster-whisper", "ctranslate2", "huggingface-hub", "numpy")},
        summary=summary,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({**metadata, "rows": rows}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
