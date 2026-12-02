"""Q2 training (README "Q2"): 128k train episodes, cosine learning-rate decay, every epoch saved, and the
(epoch, STOP threshold) pair chosen on the fixed expP dev set. Same loss and dev scorer as Q1 (fit.py).
CUDA only through the lab queue.
"""
import argparse
import json
import math
import time

import numpy as np
import torch

from fit import loss_for
from q_data import ep, objective, qualified
from q_model import Student, correlations
from q_paths import PRIVATE, RUN, receipt, save_json, sha

Q2 = PRIVATE / "q2"
THRESHOLDS = (0.25, 0.3, 0.35, 0.4, 0.45, 0.5)


def shards():
    q1 = json.loads((RUN / "cache" / "ready.json").read_text())
    q2 = json.loads((Q2 / "cache" / "ready.json").read_text())
    for base, ready in ((RUN / "cache", q1), (Q2 / "cache", q2)):
        for name, digest in ready["shards"].items():
            if name.startswith("train-") and sha(base / name) != digest:
                raise RuntimeError(f"Cache fingerprint mismatch: {name}")
    train = sorted(RUN / "cache" / k for k in q1["shards"] if k.startswith("train-"))
    train += sorted(Q2 / "cache" / k for k in q2["shards"] if k.startswith("train-"))
    dev = sorted(RUN / "cache" / k for k in q1["shards"] if k.startswith("dev-"))
    return train, dev, torch.load(RUN / "cache" / "filterbank.pt", weights_only=True)


@torch.inference_mode()
def dev_rows(models, dev, device):
    rows = {arm: [] for arm in models}
    for path in dev:
        shard = torch.load(path, weights_only=True)
        mel = shard["mel"].to(device)
        corr = correlations(mel)[0]
        for arm, model in models.items():
            rows[arm].extend(zip(shard["meta"], model.eval()(mel, corr).softmax(-1).cpu().numpy()))
    return rows


def best_choice(rows):
    """Highest dev objective among qualifying thresholds; if none qualifies, the best objective at 0.5."""
    scored = {t: ep.score(rows, t) for t in THRESHOLDS}
    ok = [(objective(s), -abs(t - 0.5), t) for t, s in scored.items() if qualified(s)]
    t = max(ok)[2] if ok else 0.5
    return t, scored[t], bool(ok)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arms", nargs="+", default=["transformer128", "transformer96", "transformer64", "transformer64-l2"])
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args()
    out = Q2 / "fit"
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    device = torch.device("cuda")
    train, dev, fb = shards()
    models, opts = {}, {}
    for arm in args.arms:
        torch.manual_seed(2026)
        models[arm] = Student(arm, fb).to(device)
        opts[arm] = torch.optim.AdamW(models[arm].parameters(), lr=args.lr)
    total = args.epochs * len(train)
    step, start, history, best = 0, time.monotonic(), [], {}
    for epoch in range(args.epochs):
        rng = np.random.default_rng(3026 + epoch)
        for i in rng.permutation(len(train)):
            lr = args.lr * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * step / total)))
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
        rows = dev_rows(models, dev, device)
        summary = {}
        for arm, model in models.items():
            t, s, ok = best_choice(rows[arm])
            torch.save(dict(arm=arm, model={k: v.detach().cpu() for k, v in model.state_dict().items()}),
                       out / f"{arm}-e{epoch + 1:02}.pt")
            summary[arm] = dict(threshold=t, qualified=ok, objective=objective(s), dev=s)
            key = (ok, objective(s))
            if arm not in best or key > best[arm]["key"]:
                best[arm] = dict(key=key, epoch=epoch + 1, threshold=t, qualified=ok, dev=s)
        history.append(dict(epoch=epoch + 1, step=step, lr=lr, minutes=round((time.monotonic() - start) / 60, 1),
                            arms=summary))
        save_json(out / "history.json", history)
        print("epoch", epoch + 1, {a: (v["threshold"], v["qualified"], v["objective"]) for a, v in summary.items()},
              flush=True)
    arms = {}
    for arm, b in best.items():
        arms[arm] = dict(epoch=b["epoch"], threshold=b["threshold"], qualified=b["qualified"], dev=b["dev"],
                         export=f"{arm}-e{b['epoch']:02}.pt", sha=sha(out / f"{arm}-e{b['epoch']:02}.pt"),
                         parameters=sum(p.numel() for p in models[arm].parameters()))
    save_json(out / "receipt.json", dict(**receipt(), arms=arms, steps=step, train_shards=len(train),
                                         minutes=round((time.monotonic() - start) / 60, 1),
                                         gpu=torch.cuda.get_device_name(device),
                                         peak_gpu_bytes=torch.cuda.max_memory_allocated(device)))


if __name__ == "__main__":
    main()
