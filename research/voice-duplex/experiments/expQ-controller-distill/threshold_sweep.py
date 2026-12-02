"""Diagnostic (dev only): are the Q1 students under-confident on STOP, or unable to separate it?

Scores every exported Q1 student on the fixed expP dev cache at several STOP thresholds. If a lower threshold
recovers floor-take catches without early or false stops, the students rank frames well but are calibrated low
(a threshold/loss issue); if not, they lack the information (a capacity/data issue). CPU, aggregate output only.
"""
import json
import sys

import torch

from fit import evaluate  # noqa: F401  (same loading path as training)
from q_data import ep, objective, qualified
from q_model import correlations, load_export
from q_paths import RUN

THRESHOLDS = (0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5)


@torch.inference_mode()
def main(fit_dir=RUN / "fit", cache=RUN / "cache"):
    torch.set_num_threads(4)
    ready = json.loads((cache / "ready.json").read_text())
    dev = sorted(cache / k for k in ready["shards"] if k.startswith("dev-"))
    arms = {p.stem: load_export(p) for p in sorted(fit_dir.glob("*.pt")) if p.stem != "restart"}
    rows = {a: [] for a in arms}
    for path in dev:
        shard = torch.load(path, weights_only=True)
        mel = shard["mel"].float()
        corr = correlations(mel)[0]
        for a, m in arms.items():
            rows[a].extend(zip(shard["meta"], m(mel, corr).softmax(-1).numpy()))
    out = {}
    for a, r in rows.items():
        out[a] = {}
        for t in THRESHOLDS:
            s = ep.score(r, t)
            out[a][t] = dict(obj=objective(s), qualified=qualified(s), floor700=s["floor_caught_700ms"],
                             early=s["floor_stopped_before_onset"] + s["backchannel_stopped_before_onset"],
                             false=s["none_false_stops"], bc=s["backchannel_talked_through"], med=s["catch_ms_median"])
            print(f"{a:15s} thr {t:<5} " + " ".join(f"{k} {v}" for k, v in out[a][t].items()), flush=True)
    (RUN / "fit" / "threshold_sweep.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
