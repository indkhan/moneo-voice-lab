"""Run one bounded research iteration; keep failure logs, weights and lineage locally."""

import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
from uuid import uuid4

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
STORE = ROOT / "audio" / "experiments" / "expO"
RUNS = STORE / "cycles"
MODES = ("frozen", "diagonal", "ridge", "reference")
READS = {"get_balance", "sum_spending"}


def local_id(value):
    if not re.fullmatch("[a-f0-9]{32}", value):
        raise argparse.ArgumentTypeError("Expected a local run ID")
    return value


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def decide(report):
    pairs = {}
    for row in report["rows"]:
        key = (row["condition"], row["voice"], row["case"])
        group = pairs.setdefault(key, {})
        if row["mode"] in group:
            raise ValueError("Duplicate observation")
        group[row["mode"]] = row
    expected = {(c, v, i) for c in ("clean", "echo") for v in range(2) for i in range(10)}
    if set(pairs) != expected:
        raise ValueError("Incomplete challenge")
    for group in pairs.values():
        if set(group) != set(MODES) or len({tuple(r["gold"]) for r in group.values()}) != 1:
            raise ValueError("Unpaired comparison")
    feedback = {}
    for mode in MODES:
        gains = losses = new_wrong = clean_regressions = vs_reference = 0
        for (condition, _, _), group in pairs.items():
            gold = group["frozen"]["gold"]
            candidate, frozen, reference = (group[m]["prediction"] for m in (mode, "frozen", "reference"))
            if condition == "echo" and gold[0] in READS:
                gains += candidate == gold and frozen != gold
                losses += candidate != gold and frozen == gold
                vs_reference += int(candidate == gold) - int(reference == gold)
            clean_regressions += condition == "clean" and frozen == gold and candidate != gold
            new_wrong += candidate[0] in READS and candidate != gold and candidate != frozen
        feedback[mode] = dict(reads_gained=gains, reads_lost=losses,
                              echo_read_difference_vs_reference=vs_reference,
                              newly_wrong_releases=new_wrong, clean_regressions=clean_regressions,
                              qualifies_for_call_trial=(gains > losses and vs_reference >= 0
                                                        and new_wrong == 0 and clean_regressions == 0))
    return feedback


def run_stage(script, arguments, directory, seconds):
    log = directory / (script.stem + ".out")
    env = dict(os.environ, HF_HUB_OFFLINE="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="4")
    with log.open("wb") as stdout, log.with_suffix(".err").open("wb") as stderr:
        subprocess.run([sys.executable, str(script), *arguments], cwd=ROOT, env=env,
                       stdout=stdout, stderr=stderr, check=True, timeout=seconds)
    return read(log)


def source_hash(path):
    return hashlib.sha256(path.read_text(encoding="utf-8").encode()).hexdigest()


def cycle(args):
    parent = read(RUNS / args.parent / "receipt.json") if args.parent else None
    identifier = uuid4().hex
    folder = RUNS / identifier
    folder.mkdir(parents=True, exist_ok=False)
    sources = [HERE / f for f in ("adapter.py", "challenge.py", "cycle.py", "protocol.md")]
    sources += [HERE.parent / p for p in (
        "expJ-live-call/call.py", "expJ-live-call/audio.py", "expK-early-reads/encoder_probe.py",
        "expF-recording-evaluation/bench_corpus.py", "expF-recording-evaluation/prepare_corpus.py")]
    code = {p.relative_to(ROOT).as_posix(): source_hash(p) for p in sources}
    receipt = dict(id=identifier, parent=args.parent, git=subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(), source_sha256=code,
        started=datetime.now(timezone.utc).isoformat(), python=platform.python_version(),
        hardware=platform.processor(), stage_budget_seconds=args.seconds, status="started")
    path = folder / "receipt.json"

    def save():
        temp = folder / "receipt.tmp"
        temp.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
        temp.replace(path)

    save()
    print(f"Local cycle {identifier}", flush=True)
    try:
        fit = args.fit or local_id(run_stage(HERE / "adapter.py", [], folder, args.seconds)["run"])
        receipt.update(fit=fit)
        save()
        result = run_stage(HERE / "challenge.py", [fit], folder, args.seconds)
        filename = result["report"]
        if not re.fullmatch(r"challenge-[0-9a-f]{32}\.json", filename):
            raise ValueError("Unexpected report name")
        report = read(STORE / fit / filename)
        training = read(STORE / fit / "fit.json")
        receipt.update(report=filename, fixture=report["fixture_sha256"], weights=training["weights"],
                       train_data=training["train_pcm_and_mixes"], protocol=training["protocol"],
                       environment=dict(encoder_revision=training["revision"], training=training["runtime"],
                                        evaluation={p: version(p) for p in training["runtime"]},
                                        cpu_threads=4, blas_threads=1, python=platform.python_version()))
        if any(source_hash(p) != code[p.relative_to(ROOT).as_posix()] for p in sources):
            raise ValueError("Implementation changed during the cycle")
        receipt.update(feedback=decide(report), status="scored")
        if parent:
            # A changed fixture, evaluator, model data or runtime deserves its own comparison.
            fixed = [p for p in code if not p.endswith("/adapter.py")]
            receipt["paired_with_parent"] = (
                parent.get("status") == "scored" and
                all(receipt[k] == parent.get(k) for k in ("fixture", "train_data", "protocol", "environment"))
                and all(code[p] == parent.get("source_sha256", {}).get(p) for p in fixed)
            )
        print(json.dumps(receipt["feedback"], indent=2))
    except Exception as exc:
        receipt.update(status="failed", failure=repr(exc))
        raise
    finally:
        receipt["finished"] = datetime.now(timezone.utc).isoformat()
        save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", type=local_id, help="Reuse this private fit for a scorer replay")
    parser.add_argument("--parent", type=local_id, help="Record the previous cycle this challenges")
    parser.add_argument("--seconds", type=int, default=600, help="Wall-clock ceiling per stage")
    args = parser.parse_args()
    if args.seconds <= 0:
        parser.error("--seconds must be positive")
    cycle(args)
