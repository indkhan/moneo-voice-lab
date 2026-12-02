"""Q3 training (README "Q3"): continue the Q2 students on Q2's 128k episodes plus Q3's 64k call-shaped episodes.

Selection per arm: the (epoch, STOP threshold) with the highest call-shaped dev objective among those where the
original single-event dev set still qualifies at that threshold. CUDA only through the lab queue.
"""
import argparse
import json
import math
import time

import numpy as np
import torch

from fit import loss_for
from fit2 import THRESHOLDS, dev_rows, shards as q2_shards
from q_data import ep, objective, qualified
from q_model import Student, correlations, load_export
from q_paths import PRIVATE, receipt, save_json, sha

Q2, Q3 = PRIVATE / "q2", PRIVATE / "q3"
INIT = {"transformer64-l2": "transformer64-l2-e08.pt", "transformer64": "transformer64-e09.pt"}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    args = ap.parse_args()
    out = Q3 / "fit"
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    device = torch.device("cuda")
    train, dev, fb = q2_shards()
    ready = json.loads((Q3 / "cache" / "ready.json").read_text())
    for name, digest in ready["shards"].items():
        if sha(Q3 / "cache" / name) != digest:
            raise RuntimeError(f"Cache fingerprint mismatch: {name}")
    train += sorted(Q3 / "cache" / k for k in ready["shards"] if k.startswith("train-"))
    devcall = sorted(Q3 / "cache" / k for k in ready["shards"] if k.startswith("devcall-"))
    q2 = json.loads((Q2 / "fit" / "receipt.json").read_text())["arms"]
    models, opts = {}, {}
    for arm, export in INIT.items():
        if q2[arm]["export"] != export:
            raise RuntimeError(f"{arm}: Q2 selected {q2[arm]['export']}, expected {export}")
        models[arm] = load_export(Q2 / "fit" / export).to(device)
        opts[arm] = torch.optim.AdamW(models[arm].parameters(), lr=args.lr)
    total = args.epochs * len(train)
    step, start, history, best = 0, time.monotonic(), [], {}

    def evaluate(tag):
        single, calls = dev_rows(models, dev, device), dev_rows(models, devcall, device)
        summary = {}
        for arm in models:
            options = []
            for t in THRESHOLDS:
                s1, s3 = ep.score(single[arm], t), ep.score(calls[arm], t)
                options.append((qualified(s1), objective(s3), -abs(t - 0.5), t, s1, s3))
            ok, obj, _, t, s1, s3 = max(options)
            summary[arm] = dict(threshold=t, single_qualified=ok, call_objective=obj, single=s1, call=s3)
            key = (ok, obj)
            if arm not in best or key > best[arm]["key"]:
                best[arm] = dict(key=key, epoch=tag, threshold=t, single_qualified=ok, single=s1, call=s3)
            torch.save(dict(arm=arm, model={k: v.detach().cpu() for k, v in models[arm].state_dict().items()}),
                       out / f"{arm}-e{tag:02}.pt")
        return summary

    history.append(dict(epoch=0, arms=evaluate(0)))  # the Q2 starting point on the call-shaped dev set
    print("epoch 0", {a: (v["threshold"], v["single_qualified"], v["call_objective"]) for a, v in history[-1]["arms"].items()},
          flush=True)
    for epoch in range(args.epochs):
        rng = np.random.default_rng(4026 + epoch)
        for i in rng.permutation(len(train)):
            lr = args.lr * (0.03 + 0.97 * 0.5 * (1 + math.cos(math.pi * step / total)))
            shard = torch.load(train[i], weights_only=True)
            idx = torch.from_numpy(rng.permutation(len(shard["mel"])))
            mel, labels, teacher, nasal = [shard[k][idx].to(device) for k in ("mel", "labels", "logits", "nasal")]
            corr = correlations(mel)[0]
            for arm, model in models.items():
                for g in opts[arm].param_groups:
                    g["lr"] = lr
                opts[arm].zero_grad(set_to_none=True)
                loss = loss_for(model.train()(mel, corr), labels.long(), teacher, nasal, False)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Nonfinite loss in {arm} at step {step}")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                opts[arm].step()
            step += 1
        history.append(dict(epoch=epoch + 1, step=step, lr=lr, minutes=round((time.monotonic() - start) / 60, 1),
                            arms=evaluate(epoch + 1)))
        save_json(out / "history.json", history)
        print("epoch", epoch + 1, {a: (v["threshold"], v["single_qualified"], v["call_objective"])
                                   for a, v in history[-1]["arms"].items()}, flush=True)
    arms = {arm: dict(epoch=b["epoch"], threshold=b["threshold"], single_qualified=b["single_qualified"],
                      single=b["single"], call=b["call"], export=f"{arm}-e{b['epoch']:02}.pt",
                      sha=sha(out / f"{arm}-e{b['epoch']:02}.pt"),
                      parameters=sum(p.numel() for p in models[arm].parameters())) for arm, b in best.items()}
    save_json(out / "receipt.json", dict(**receipt(), arms=arms, steps=step, train_shards=len(train),
                                         minutes=round((time.monotonic() - start) / 60, 1),
                                         gpu=torch.cuda.get_device_name(device)))


if __name__ == "__main__":
    main()
