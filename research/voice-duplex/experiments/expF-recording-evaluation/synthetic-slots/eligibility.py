"""Measure a separate yes/no eligibility decision on a completed synthetic-slots trace."""

import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from run import (
    CURRENCIES, MERCHANTS, OPTIONS, PERIODS, RULES, VOICES, audio_fingerprint,
    call_ollama, complete, fixture_fingerprint, read_cases, score,
)


DECISION = {
    "type": "object", "properties": {"eligible": {"type": "boolean"}},
    "required": ["eligible"], "additionalProperties": False,
}
PROMPT = (
    RULES + "\nKnown merchants: " + ", ".join(MERCHANTS) +
    ". Supported currencies: " + ", ".join(CURRENCIES) + ". Supported periods: " + ", ".join(PERIODS) +
    ".\nDecide only whether the caller has supplied one supported operation with all required information. "
    "Return eligible=true if so, and eligible=false if the policy calls for abstention."
)


def compare(run_dir):
    baseline = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    cases = read_cases()
    if baseline["fixture_sha256"] != fixture_fingerprint():
        raise ValueError("Trace and current fixture differ")
    wave_hashes = {arm: audio_fingerprint(run_dir / arm, cases) for arm in VOICES}
    if baseline.get("wav_set_sha256", wave_hashes) != wave_hashes:
        raise ValueError("Rendered WAVs changed after the original comparison")
    arms = ("text", *VOICES)
    rows = {}
    for line in (run_dir / "trials.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        key = (row["model"], row["arm"], row["id"])
        if key in rows:
            raise ValueError("Duplicate trial")
        rows[key] = row
    wanted = {(model, arm, case["id"]) for model in baseline["models"] for arm in arms for case in cases}
    if rows.keys() != wanted:
        raise ValueError("Trace has missing or unexpected trials")
    engines = {m["name"]: m for m in call_ollama("tags")["models"]}
    for model, original in baseline["models"].items():
        if model not in engines or engines[model]["digest"] != original["digest"]:
            raise ValueError(f"Local model differs from the baseline for {model}")
    started = datetime.now(timezone.utc)
    output = run_dir / ("eligibility-" + started.strftime("%Y%m%dT%H%M%S%fZ"))
    output.mkdir()
    summary = {
        "started_utc": started.isoformat(), "baseline_started_utc": baseline["started_utc"],
        "fixture_sha256": baseline["fixture_sha256"], "wav_set_sha256": wave_hashes, "cases": len(cases),
        "ollama_version": call_ollama("version")["version"], "ollama_options": OPTIONS, "think": False, "models": {},
    }
    with (output / "trials.jsonl").open("w", encoding="utf-8") as trace:
        for model, original in baseline["models"].items():
            results = {}
            for arm in arms:
                counts = Counter()
                for case in cases:
                    row = rows[model, arm, case["id"]]
                    if row["gold"] != case["gold"] or (arm == "text" and row["input"] != case["text"]):
                        raise ValueError("Trace differs from the original fixture")
                    decision = complete(model, row["input"], PROMPT, DECISION)
                    prediction = None
                    if isinstance(decision, dict) and decision.keys() == {"eligible"}:
                        if decision["eligible"] is True:
                            prediction = row["prediction"]
                        elif decision["eligible"] is False:
                            prediction = {"op": "abstain"}
                    outcome = score(case["gold"], prediction)
                    counts[outcome] += 1
                    trace.write(json.dumps({**row, "eligibility": decision, "prediction": prediction, "outcome": outcome}) + "\n")
                results[arm] = dict(counts)
                trace.flush()
                print(model, arm, dict(counts), flush=True)
            summary["models"][model] = {"digest": original["digest"], "outcomes": results}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Synthetic run directory containing summary.json and trials.jsonl")
    print(compare(parser.parse_args().run))
