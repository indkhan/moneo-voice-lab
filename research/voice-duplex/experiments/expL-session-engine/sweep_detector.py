"""How accurate must the barge-in classifier be? Sweeps its two error rates under `lean`.

python -B sweep_detector.py [--write]
"""

import json
import sys
from dataclasses import replace
from pathlib import Path

from engine import policy
from harness import run_episode
from run import EVAL, hash_seed
from score import aggregate, score
from tapes import generate

RATES = (0.0, 0.1, 0.25, 0.5)


def main():
    tapes = [generate(s) for s in EVAL]
    rows = []
    for name in ("lean", "concurrent"):
        base = policy(name)
        variants = [(f"bc{b}_miss{m}", replace(base, bc_false_stop=b, floor_miss=m))
                    for b in RATES for m in RATES if b == 0 or m == 0]
        variants.append(("naive", replace(base, barge="naive")))
        for label, pol in variants:
            runs = [run_episode(t, pol, seed=hash_seed(t["name"])) for t in tapes]
            agg = aggregate([score(r) for r in runs], runs)
            rows.append({"policy": name, "variant": label, **{k: agg[k] for k in (
                "missed", "tasks", "stale", "stale_cancelled", "wrong", "truncated", "latency_median_ms",
                "latency_p95_ms", "chat_median_ms", "talk_over_ms", "barge_stops")}})
            r = rows[-1]
            print(f"{name:10} {label:16} missed={r['missed']} bad={r['stale']+r['stale_cancelled']+r['wrong']} "
                  f"trunc={r['truncated']} lat50={r['latency_median_ms']} over/call={r['talk_over_ms']/len(tapes)/1000:.2f}s "
                  f"stops={r['barge_stops']}")
    if "--write" in sys.argv:
        Path(__file__).with_name("detector_sweep.json").write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
