"""Run the frozen dependency experiment against expL's engine and speaker."""

import argparse
import hashlib
import json
import math
import platform
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
INCUMBENT = HERE.parent / "expL-session-engine"
sys.path.append(str(INCUMBENT))

from engine import Engine, Policy
from sim import Loop, Speaker

from backend import LedgerBackend, POLICIES
from tapes import DEV, EVAL, LEDGER, SPEEDS


def score(log, expected):
    heard, failures = {}, []
    for utterance in log:
        for figure in utterance["figures"]:
            if not figure["heard"]:
                continue
            meta = figure["meta"]
            label = meta["label"]
            end = figure["end"]
            if label not in expected:
                failures.append(("unexpected", label))
                continue
            revision, period, cents, endpoint = expected[label]
            if end < endpoint or meta["revision"] != revision:
                failures.append(("stale", label))
                continue
            if (meta["category"], meta["period"], meta["cents"]) != (label, period, cents):
                failures.append(("wrong", label))
                continue
            if label in heard:
                failures.append(("duplicate", label))
            else:
                heard[label] = round(end - endpoint, 3)
    failures.extend(("missed", label) for label in sorted(expected.keys() - heard.keys()))
    return heard, failures


def replay(tape, implementation, speed):
    loop = Loop()
    backend = LedgerBackend(loop, implementation, LEDGER, speed)
    speaker = Speaker(loop)
    engine = Engine(loop, backend, speaker, Policy("matched", ack="none"))
    actions, expected = tape
    for index, (at, action) in enumerate(actions):
        label = f"turn-{index}"
        if action["kind"] == "ledger":
            loop.at(at, backend.change_ledger)
        elif action["kind"] == "barge":
            end = at + action["duration"]
            loop.at(at, engine.on_user_start, label, False)
            loop.at(end, engine.on_user_end, label)
            loop.at(end + 300, engine.on_user_final, {"id": label, "kind": "stop"})
        else:
            loop.at(at, engine.on_user_final, {**action, "id": label})
    loop.run(until=20_000)
    assert not backend.active and not backend.waiting
    latencies, failures = score(speaker.log, expected)
    return {
        "latencies_ms": latencies,
        "failures": failures,
        "reads": len(backend.jobs),
        "worker_ms": round(sum(job["ended"] - job["started"] for job in backend.jobs), 3),
        "attempts": engine.stats["attempts"],
        "late_results": backend.late_results,
        "fenced_results": engine.stats["fenced_results"],
        "snapshot_resubmits": engine.stats["resubmits_ledger"],
        "barge_stops": engine.stats["barge_stops"],
        "truncated": sum(figure["truncated"] for entry in speaker.log for figure in entry["figures"]),
    }


def summarize(rows):
    latencies = sorted(ms for row in rows for ms in row["latencies_ms"].values())
    return {
        "delivered": len(latencies),
        "failures": sum(len(row["failures"]) for row in rows),
        "p50_ms": round(statistics.median(latencies), 3),
        "p95_ms": latencies[math.ceil(len(latencies) * 0.95) - 1],
        **{name: round(sum(row[name] for row in rows), 3) for name in
           ("reads", "worker_ms", "attempts", "late_results", "fenced_results", "snapshot_resubmits",
            "barge_stops", "truncated")},
    }


def run(tapes):
    cases = {}
    for name, tape in tapes.items():
        cases[name] = {}
        for speed in SPEEDS:
            rows = {policy: replay(tape, policy, speed) for policy in POLICIES}
            assert rows["flat_reuse"] == rows["graph_reuse"], (name, speed, rows)
            for policy, row in rows.items():
                assert not row["failures"], (name, speed, policy, row)
            cases[name][str(speed)] = rows
    return {
        "models": [],
        "python": platform.python_version(),
        "speeds": list(SPEEDS),
        "sha256": {f"{folder.name}/{name}": hashlib.sha256(
            (folder / name).read_text(encoding="utf-8").encode("utf-8")).hexdigest()
                   for folder, names in ((HERE, ("run.py", "backend.py", "tapes.py")),
                                         (INCUMBENT, ("engine.py", "sim.py", "protocol.py"))) for name in names},
        "summary": {policy: summarize([rows[policy] for speeds in cases.values() for rows in speeds.values()])
                    for policy in POLICIES},
        "cases": cases,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for flag in ("dev", "write", "check"):
        mode.add_argument(f"--{flag}", action="store_true")
    args = parser.parse_args()
    results = run(DEV if args.dev else EVAL)
    output = json.dumps(results, indent=2) + "\n"
    path = HERE / "results.json"
    if args.check:
        recorded = json.loads(path.read_text(encoding="utf-8"))
        del recorded["python"], results["python"]
        assert results == recorded, "Replay differs from results.json"
        print("Matched results.json")
    elif args.write:
        path.write_text(output, encoding="utf-8")
    else:
        print(output, end="")


if __name__ == "__main__":
    main()
