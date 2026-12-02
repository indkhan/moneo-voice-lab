"""Q2/Q3 selection (README "Q2", "Q3"): fold each dev-qualified arm's threshold into its export, run the frozen SAPI probe on
it, and lock the smallest arm that passes the proposal's SAPI gates. CPU only (expM venv).

Usage: probe_q2.py probe <arm>   (one arm; the driver runs these in parallel)
       probe_q2.py lock          (after all probes finished)
"""
import json
import math
import subprocess
import sys

import torch

# No q_data import here: it loads expP's module named "common", which would shadow expM's in rightnow.
from q_paths import HERE, PRIVATE, receipt, save_json, sha

import os
Q2 = PRIVATE / os.environ.get("EXPQ_RUN", "q2")  # EXPQ_RUN=q3 for Q3
FIT = Q2 / "fit"
KEY = "rightnow_stop_thr0.5_persist1"


def fold(arm, info, stop_index):
    export = torch.load(FIT / info["export"], map_location="cpu", weights_only=True)
    t = info["threshold"]
    bias = [k for k in export["model"] if k.startswith("head.") and k.endswith("bias")][0]
    export["model"][bias] = export["model"][bias].clone()
    export["model"][bias][stop_index] += math.log((1 - t) / t)
    export["stop_threshold_folded"] = t
    out = FIT / f"{arm}-locked-candidate.pt"
    torch.save(export, out)
    return out


def gates(probe):
    r = {k: v[KEY] for k, v in probe["results"].items()}
    clean = r["no-echo|user0dB"]
    checks = dict(
        zero_echo_and_early=all(s["echo_only_false_stops"] == s["floor_stopped_before_user_spoke"] ==
                                s["backchannel_stopped_before_user_spoke"] == 0 for s in r.values()),
        backchannels_clean=clean["backchannel_talked_through"] >= 30,
        floor_clean=clean["floor_caught"] >= 44,
        floor_minus20=r["echo-20dB|user0dB"]["floor_caught"] >= 24,
    )
    return all(checks.values()), checks


def probe_one(arm):
    sys.path.insert(0, str(HERE.parent / "expM-model-candidates" / "turn-taking"))
    import rightnow
    from probe_student import StudentProbabilities

    torch.set_num_threads(2)
    info = json.loads((FIT / "receipt.json").read_text())["arms"][arm]
    path = fold(arm, info, rightnow.STOP)
    result = rightnow.overlap(StudentProbabilities(path))
    ok, checks = gates(result)
    save_json(Q2 / f"sapi-{arm}.json", dict(**receipt(), arm=arm, export=path.name, sha=sha(path),
                                            threshold=info["threshold"], passed=ok, checks=checks, probe=result))
    print(arm, "passed" if ok else "failed", checks, flush=True)


def lock():
    arms = json.loads((FIT / "receipt.json").read_text())["arms"]
    rows = []
    for arm, info in arms.items():
        f = Q2 / f"sapi-{arm}.json"
        if info.get("qualified", info.get("single_qualified")) and f.exists():
            s = json.loads(f.read_text())
            rows.append((info["parameters"], arm, s["passed"], s["sha"], s["export"]))
    passing = sorted(r for r in rows if r[2])
    winner = passing[0] if passing else None
    save_json(Q2 / "lock.json", dict(**receipt(), arm=winner[1] if winner else None, export=winner[4] if winner else None,
                                     sha=winner[3] if winner else None,
                                     probed=[dict(arm=r[1], parameters=r[0], passed=r[2]) for r in sorted(rows)]))
    print("locked", winner[1] if winner else None)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode == "probe":
        probe_one(sys.argv[2])
    elif mode == "lock":
        lock()
    else:  # driver: all dev-qualified arms in parallel, then lock
        arms = json.loads((FIT / "receipt.json").read_text())["arms"]
        procs = [subprocess.Popen([sys.executable, "-B", __file__, "probe", a]) for a, i in arms.items() if i.get("qualified", i.get("single_qualified"))]
        for p in procs:
            p.wait()
        lock()
