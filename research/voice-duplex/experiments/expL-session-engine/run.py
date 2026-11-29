"""Run every policy on the focused tapes and on generated calls; write or check results.json.

python -B run.py --check            # reproduce results.json
python -B run.py --write            # regenerate
python -B run.py --trace six_concurrent --policy concurrent
"""

import argparse
import json
import sys
from pathlib import Path

from engine import POLICIES, policy
from harness import run_episode
from score import aggregate, score
from tapes import focused, generate

HERE = Path(__file__).parent
DEV = range(0, 200)
EVAL = range(1000, 1500)       # frozen before the first run; see README
PROFILES = {
    "default": {},
    "slow_backend": {"speed": 3.0, "cancel_ms": 600},
    "deep_backend": {"speed": 10.0, "cancel_ms": 1500, "sigma": 0.8},
}


def run_set(tapes, pol, backend_kw):
    runs, scores = [], []
    for k, tape in enumerate(tapes):
        run = run_episode(tape, pol, seed=hash_seed(tape["name"]), backend_kw=backend_kw)
        runs.append(run)
        scores.append(score(run))
    return runs, scores


def hash_seed(name):
    return sum((i + 1) * ord(c) for i, c in enumerate(name))


def focused_row(score_):
    keys = ("tasks", "delivered", "missed", "stale", "stale_cancelled", "wrong", "race",
            "duplicates", "truncated", "chat_missed")
    row = {k: score_[k] for k in keys}
    row["latency_ms"] = [round(x) for x in score_["latencies"]]
    row["chat_ms"] = [round(x) for x in score_["chat_latencies"]]
    return row


def build():
    out = {"policies": [p.name for p in POLICIES], "focused": {}, "generated": {}}
    tapes = focused()
    for pol in POLICIES:
        runs, scores = run_set(tapes, pol, {})
        out["focused"][pol.name] = {t["name"]: focused_row(s) for t, s in zip(tapes, scores)}
    for profile, kw in PROFILES.items():
        for split, seeds in (("dev", DEV), ("eval", EVAL)):
            gen = [generate(s) for s in seeds]
            for pol in POLICIES:
                runs, scores = run_set(gen, pol, kw)
                out["generated"].setdefault(profile, {}).setdefault(split, {})[pol.name] = aggregate(scores, runs)
    return out


def trace(name, pol_name, profile):
    tape = next((t for t in focused() if t["name"] == name), None)
    if tape is None:
        tape = generate(int(name.removeprefix("gen")))
    run = run_episode(tape, policy(pol_name), seed=hash_seed(tape["name"]), backend_kw=PROFILES[profile])
    events = [(u["start"], f"USER  {u['kind']:<11} {u.get('label') or u.get('ref') or ''} "
                           f"{u.get('changes') or u.get('slots') or ''} ({u['dur']:.0f} ms)") for u in run["user"]]
    for e in run["speaker"]:
        end = e["end"] if e["end"] is not None else e["start"]
        tag = "" if e["completed"] else f" [cut: {e['cut']}]"
        fig = "".join(" [heard]" if f["heard"] else (" [truncated]" if f["truncated"] else " [unheard]")
                      for f in e["figures"])
        events.append((e["start"], f"SAY   {e['kind']:<11} {e['text']!r} until {end:.0f}{tag}{fig}"))
    for t, v in run["ledger"]:
        events.append((t, f"LEDGER version {v}"))
    for t, line in sorted(events):
        print(f"{t:8.0f}  {line}")
    print(json.dumps(score(run), default=str))
    print(run["engine"], run["backend"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--trace")
    ap.add_argument("--policy", default="concurrent")
    ap.add_argument("--profile", default="default")
    args = ap.parse_args()
    if args.trace:
        trace(args.trace, args.policy, args.profile)
        return
    result = build()
    path = HERE / "results.json"
    if args.write:
        path.write_text(json.dumps(result, indent=1) + "\n")
        print("wrote", path)
    elif args.check:
        stored = json.loads(path.read_text())
        if stored != json.loads(json.dumps(result)):
            sys.exit("results differ from results.json")
        print("results.json reproduced")
    else:
        for profile in PROFILES:
            print(f"== {profile} / eval")
            for name, row in result["generated"][profile]["eval"].items():
                print(f"{name:26} " + " ".join(f"{k}={row[k]}" for k in (
                    "tasks", "missed", "stale", "stale_cancelled", "wrong", "duplicates", "truncated",
                    "latency_median_ms", "latency_p95_ms", "chat_median_ms", "talk_over_ms",
                    "backend_attempts", "speech_s")))


if __name__ == "__main__":
    main()
