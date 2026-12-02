"""Q1b (README): fold a dev-chosen STOP threshold t into a Q1 export as a STOP-logit bias of ln((1-t)/t), then lock it.

P'(STOP) >= 0.5  <=>  P(STOP) * (1-t)/t >= 1 - P(STOP)  <=>  P(STOP) >= t, for any distribution over the other classes.
"""
import json
import math
import sys

import torch

from q_data import ep
from q_paths import RUN, receipt, save_json, sha


def main(arm="transformer128", t=0.4):
    src = RUN / "fit" / f"{arm}.pt"
    export = torch.load(src, map_location="cpu", weights_only=True)
    bias = [k for k in export["model"] if k.startswith("head.") and k.endswith("bias")]
    assert len(bias) == 1, bias
    export["model"][bias[0]] = export["model"][bias[0]].clone()
    export["model"][bias[0]][ep.STOP] += math.log((1 - t) / t)
    export["stop_threshold_folded"] = t
    out = RUN / "fit" / f"{arm}-t{round(100 * t)}.pt"
    torch.save(export, out)
    fit = json.loads((RUN / "fit" / "receipt.json").read_text())
    sweep = json.loads((RUN / "fit" / "threshold_sweep.json").read_text())
    save_json(RUN / "lock.json", dict(**receipt(), arm=out.stem, sha=sha(out), source=arm, source_sha=sha(src),
                                      threshold=t, amendment="Q1b", dev_at_threshold=sweep[arm][str(t)],
                                      parameters=fit["arms"][arm]["parameters"]))
    print("locked", out.name)


if __name__ == "__main__":
    main(*(sys.argv[1:2] or []), *(map(float, sys.argv[2:3])))
