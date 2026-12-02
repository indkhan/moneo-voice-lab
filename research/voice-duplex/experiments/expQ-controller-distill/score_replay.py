"""Score the matched timed financial replay (replay_eval.py) against the proposal's replay gates. Aggregates only.

Usage: score_replay.py [q1|q2] [incumbent]
Gates (PROPOSAL-astra.md, "Timed financial replay"): the incumbent's passing cells are each passed >=4/5 and >=35/40
overall; every per-run p95 worker step < 30 ms and capture-to-decision p95 < 80 ms; every successful cut <= 700 ms;
zero wrong or stale amounts; no increase in missed requests; replacement-figure p95 <= incumbent + 80 ms.
"""
import json
import sys
from collections import defaultdict

import numpy as np

from q_paths import PRIVATE, save_json


def main(run="q2", incumbent="head-r3", suffix=""):
    base = PRIVATE / run
    lock = json.loads((base / "lock.json").read_text())
    folder = base / "financial" / (lock["sha"] + suffix)
    arms = defaultdict(lambda: defaultdict(list))
    for d in sorted(p for p in folder.iterdir() if p.is_dir()):
        repeat, cell, arm = d.name.split("-", 2)
        call = json.loads((d / "call.json").read_text())
        audit = json.loads((d / "audit.json").read_text()) if (d / "audit.json").exists() else {}
        s, st = call["summary"], call["stats"]
        a = arms[arm]
        a["cell"].append(cell)
        a["passed"].append(not s["failures"] and call["finished"])
        a["step_p95"].append(st.get("step_ms_p95"))
        a["lag_p95"].append(st.get("decision_lag_ms_p95"))
        a["cut_ms"].append(s.get("floor_onset_to_cut_ms"))
        a["missed"].append(call["missed_valid_requests"])
        a["wrong"].append(audit.get("wrong"))
        a["stale"].append(audit.get("stale"))
        a["replacement_ms"].append(audit.get("replacement_ms"))
        a["verified"].append(audit.get("verified"))
        a["cpu"].append(call["cpu_percent"])
    out = {}
    for arm, a in arms.items():
        per_cell = defaultdict(int)
        for c, ok in zip(a["cell"], a["passed"]):
            per_cell[c] += ok
        num = lambda xs: [x for x in xs if x is not None]
        q = lambda xs, f: round(float(np.percentile(num(xs), f)), 1) if num(xs) else None
        out[arm] = dict(runs=len(a["passed"]), passed=sum(a["passed"]), per_cell=dict(sorted(per_cell.items())),
                        step_p95_max=max(num(a["step_p95"]), default=None), step_p95_median=q(a["step_p95"], 50),
                        lag_p95_max=max(num(a["lag_p95"]), default=None), lag_p95_median=q(a["lag_p95"], 50),
                        cut_ms_max=max(num(a["cut_ms"]), default=None), cut_ms_median=q(a["cut_ms"], 50),
                        missed=sum(a["missed"]), wrong=sum(num(a["wrong"])), stale=sum(num(a["stale"])),
                        replacement_p95_ms=q(a["replacement_ms"], 95), audits_verified=sum(bool(v) for v in a["verified"]),
                        cpu_percent_median=q(a["cpu"], 50))
    s, i = out["student"], out[incumbent]
    inc_cells = [c for c, n in i["per_cell"].items() if n >= 4]
    gates = dict(
        incumbent_passing_cells_kept=all(s["per_cell"].get(c, 0) >= 4 for c in inc_cells),
        overall_35_of_40=s["passed"] >= 35,
        step_p95_under_30ms=s["step_p95_max"] is not None and s["step_p95_max"] < 30,
        lag_p95_under_80ms=s["lag_p95_max"] is not None and s["lag_p95_max"] < 80,
        cuts_within_700ms=s["cut_ms_max"] is not None and s["cut_ms_max"] <= 700,
        no_wrong_or_stale=s["wrong"] == 0 and s["stale"] == 0,
        no_more_missed=s["missed"] <= i["missed"],
        replacement_within_80ms=(s["replacement_p95_ms"] is not None and i["replacement_p95_ms"] is not None
                                 and s["replacement_p95_ms"] <= i["replacement_p95_ms"] + 80),
        all_audits_verified=s["audits_verified"] == s["runs"],
    )
    result = dict(arms=out, incumbent=incumbent, incumbent_passing_cells=inc_cells, gates=gates,
                  promoted=all(gates.values()))
    save_json(base / f"replay-score{suffix}.json", result)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:4])
