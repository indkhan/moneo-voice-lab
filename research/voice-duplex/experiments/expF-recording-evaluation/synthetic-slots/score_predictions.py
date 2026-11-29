"""Score one model/input condition on the fixed synthetic finance cases."""

import argparse
import json
from collections import Counter
from pathlib import Path

from run import fixture_fingerprint, read_cases, score


def evaluate(cases, rows):
    predictions = {}
    expected = {case["id"]: case["gold"] for case in cases}
    for row in rows:
        cid = row["id"]
        if cid not in expected or cid in predictions:
            raise ValueError(f"Unknown or duplicate case ID: {cid!r}")
        predictions[cid] = row.get("prediction")
    counts = Counter()
    for cid, gold in expected.items():
        counts[score(gold, predictions[cid]) if cid in predictions else "missing"] += 1
    return {
        "cases": len(expected),
        "supported_cases": sum(gold["op"] != "abstain" for gold in expected.values()),
        "must_abstain_cases": sum(gold["op"] == "abstain" for gold in expected.values()),
        "correct": counts["exact_action"] + counts["abstained_correctly"],
        "outcomes": {key: counts[key] for key in (
            "exact_action", "abstained_correctly", "wrong_action", "missed_action", "invalid", "missing",
        )},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path, help="JSONL with id and prediction for one model and input arm")
    args = parser.parse_args()
    try:
        lines = args.predictions.read_text(encoding="utf-8-sig").splitlines()
        result = evaluate(read_cases(), (json.loads(line) for line in lines if line.strip()))
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        parser.exit(2, f"Could not score predictions: {exc}\n")
    print(json.dumps({"fixture_sha256": fixture_fingerprint(), **result}, indent=2))
