"""Fit every arm on identical crops, then export its earliest best dev checkpoint."""
import argparse
import json
import time

import numpy as np
import torch
from torch.nn import functional as F

from q_data import ep, objective, qualified
from q_model import ARMS, Student, correlations
from q_paths import PRIVATE, RUN, receipt, save_json, sha


def loss_for(logits, labels, teacher, nasal, hard_only):
    hard = F.cross_entropy(logits.flatten(0, 1), labels.flatten(), reduction="none").reshape_as(labels)
    valid = labels != -100
    weights = torch.where(labels == ep.WAIT, 0.5, 1.) * valid
    # Match the weighted-mean CE normalization. On nasal-labelled frames use a full
    # hard term and exactly zero KL. START receives no positive hard labels.
    if hard_only:
        return (hard * weights).sum() / weights.sum()
    kl = 4 * F.kl_div(F.log_softmax(logits / 2, dim=-1), F.softmax(teacher / 2, dim=-1),
                      reduction="none").sum(-1)
    return ((hard * weights * torch.where(nasal, 1., .5)).sum() / weights.sum()
            + .5 * (kl * (valid & ~nasal)).sum() / valid.sum())


@torch.inference_mode()
def evaluate(models, shards, device):
    rows = {arm: [] for arm in models}
    for path in shards:
        shard = torch.load(path, weights_only=True)
        mel = shard["mel"].to(device)
        corr = correlations(mel)[0]
        for arm, model in models.items():
            p = model.eval()(mel, corr).softmax(-1).cpu().numpy()
            rows[arm].extend(zip(shard["meta"], p))
    return {arm: ep.score(row, .5) for arm, row in rows.items()}


def atomic_save(path, obj):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    base = PRIVATE / "smoke" if args.smoke else RUN
    cache, out = base / "cache", base / "fit"
    out.mkdir(parents=True, exist_ok=True)
    ready = json.loads((cache / "ready.json").read_text())
    cache_id = sha(cache / "ready.json")
    for name, digest in {**ready["shards"], "filterbank.pt": ready["filterbank"]}.items():
        if sha(cache / name) != digest:
            raise RuntimeError(f"Cache fingerprint mismatch: {name}")
    complete = out / "receipt.json"
    if complete.exists() and json.loads(complete.read_text())["cache_id"] == cache_id:
        return
    torch.set_num_threads(2)
    torch.manual_seed(2026)
    device = torch.device("cpu" if args.smoke else "cuda")
    dev = sorted(cache / k for k in ready["shards"] if k.startswith("dev-"))
    train = sorted(cache / k for k in ready["shards"] if k.startswith("train-"))
    fb = torch.load(cache / "filterbank.pt", weights_only=True)
    models, opts, best = {}, {}, {}
    for arm in ARMS:
        torch.manual_seed(2026)
        model = Student(arm, fb).to(device)
        models[arm] = model
        opts[arm] = torch.optim.AdamW(model.parameters(), lr=.001)
    restart = out / "restart.pt"
    epoch0, step, spent = 0, 0, 0.
    if restart.exists():
        state = torch.load(restart, map_location="cpu", weights_only=True)
        if state["cache_id"] != cache_id:
            raise RuntimeError("Cache changed since the saved training epoch")
        epoch0, step, spent, best = state["epoch"], state["step"], state["seconds"], state["best"]
        for arm, model in models.items():
            model.load_state_dict(state["models"][arm])
            opts[arm].load_state_dict(state["opts"][arm])
        del state
    start = time.monotonic() - spent
    nepoch = 1 if args.smoke else 32
    for epoch in range(epoch0, nepoch):
        if time.monotonic() - start >= 12 * 3600:
            break
        rng = np.random.default_rng(2026 + epoch)
        for i in rng.permutation(len(train)):
            shard = torch.load(train[i], weights_only=True)
            indices = torch.from_numpy(rng.permutation(len(shard["mel"])))
            mel, labels, teacher, nasal = [shard[key][indices].to(device) for key in ("mel", "labels", "logits", "nasal")]
            corr = correlations(mel)[0]
            for arm, model in models.items():
                opt = opts[arm]
                opt.zero_grad(set_to_none=True)
                pred = model.train()(mel, corr)
                loss = loss_for(pred, labels.long(), teacher, nasal, arm == "gru64-hard")
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Nonfinite loss in {arm} at step {step}")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                opt.step()
            step += 1
            if time.monotonic() - start >= 12 * 3600:
                break
        scores = evaluate(models, dev, device)
        for arm, score in scores.items():
            if arm not in best or objective(score) > objective(best[arm]["dev"]):
                best[arm] = dict(epoch=epoch + 1, step=step, dev=score,
                                 model={k: v.detach().cpu().clone() for k, v in models[arm].state_dict().items()})
        atomic_save(restart, dict(cache_id=cache_id, epoch=epoch + 1, step=step, seconds=time.monotonic() - start,
                                  models={k: m.state_dict() for k, m in models.items()},
                                  opts={k: o.state_dict() for k, o in opts.items()}, best=best))
        save_json(out / f"epoch-{epoch + 1:02}.json", dict(step=step, scores=scores))
        print("epoch", epoch + 1, "step", step, {k: objective(v) for k, v in scores.items()}, flush=True)
    arms = {}
    for arm, stats in best.items():
        path = out / f"{arm}.pt"
        atomic_save(path, dict(arm=arm, model=stats["model"]))
        arms[arm] = dict(step=stats["step"], epoch=stats["epoch"], dev=stats["dev"],
                         qualified=qualified(stats["dev"]), sha=sha(path),
                         parameters=sum(p.numel() for p in models[arm].parameters()))
    save_json(complete, dict(**receipt(), cache_id=cache_id, arms=arms, step=step, seconds=time.monotonic() - start,
                             gpu=None if args.smoke else torch.cuda.get_device_name(device),
                             peak_gpu_bytes=None if args.smoke else torch.cuda.max_memory_allocated(device)))


if __name__ == "__main__":
    main()
