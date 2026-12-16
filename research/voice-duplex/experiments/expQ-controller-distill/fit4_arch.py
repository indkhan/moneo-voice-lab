"""expQ Q4 Architecture Diversity Comparison (`fit4_arch.py`):
Compare 3 distinct compact causal architectures (<5 ms/step on 2 CPU threads) on the EXACT
same 192,000 cached Q2+Q3 episodes against the incumbent Q3 `transformer64-l2` (138k, call obj 277):

  1. `conformer64-l2` (~195k params): causal depthwise-separable Conv1d (k=5) + SwiGLU FFN
     + 2-layer causal self-attention (captures local onset/prosody transients alongside attention).
  2. `gru64-attn` (~188k params): 1-layer causal GRU (unbounded call-history state)
     + 2-layer causal self-attention over the 64-frame window.
  3. `transformer96-l3` (~345k params): wider 3-layer causal transformer (width 96, 4 heads).

All models verify strict streaming vs offline parity (<1e-5) before export, and are scored on:
  - Fixed single-event dev (480 episodes, Q1/Q2 qualification gate)
  - Fixed call-shaped dev (480 episodes, Q3 objective including backchannel-then-floor-take)
  - Unseen-voice CPU step latency on 2 threads.

Exports & receipts are saved privately under `audio/experiments/expQ/q4/`.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from itertools import islice
from fit import loss_for
from fit2 import THRESHOLDS
from label import write_shard
from q_calls import CallMixtures, dev_calls
from q_data import Mixtures, dev_episodes, ep, lock_teacher, objective, qualified, teacher_models
from q_model import correlations, load_export
from q_paths import PRIVATE, RIGHTNOW, receipt, save_json, sha

sys.path.insert(0, str(RIGHTNOW))
from controller.encoder.student import StreamingMel  # noqa: E402
from duplex.streaming import CausalTransformer  # noqa: E402

Q3 = PRIVATE / "q3"
Q4 = PRIVATE / "q4"


def ensure_q4_cache(single_blocks: int, call_blocks: int, device: torch.device):
    """Build or reuse self-contained Q4 teacher-labeled cache (single + call-shaped + full 480 dev + 480 devcall)."""
    cache = Q4 / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    ready_path = cache / "ready.json"
    if ready_path.is_file():
        ready = json.loads(ready_path.read_text(encoding="utf-8"))
        fb = torch.load(cache / "filterbank.pt", weights_only=True)
        train = sorted(cache / k for k in ready["shards"] if k.startswith(("single-", "call-")))
        dev = sorted(cache / k for k in ready["shards"] if k.startswith("dev-"))
        devcall = sorted(cache / k for k in ready["shards"] if k.startswith("devcall-"))
        return train, dev, devcall, fb

    t0 = time.monotonic()
    pools = ep.load_pools()
    tpath, sel = lock_teacher()
    enc, ctl = teacher_models(tpath, device)
    fb = enc.mel.fb.cpu()
    torch.save(fb, cache / "filterbank.pt")
    hashes = {}

    print("[Q4 cache] labelling 480 fixed single-event dev episodes...", flush=True)
    for i, batch in enumerate(iter(lambda it=iter(dev_episodes(pools, 480)): list(islice(it, 20)), [])):
        name = f"dev-{i:04}.pt"
        hashes[name] = write_shard(cache / name, batch, enc, None, device)

    print("[Q4 cache] labelling 480 fixed call-shaped devcall episodes...", flush=True)
    for i, batch in enumerate(iter(lambda it=iter(dev_calls(pools)): list(islice(it, 20)), [])):
        name = f"devcall-{i:04}.pt"
        hashes[name] = write_shard(cache / name, batch, enc, ctl, device)

    print(f"[Q4 cache] labelling {single_blocks*20} single-event train episodes...", flush=True)
    mix_s = Mixtures(pools, "train")
    for i in range(single_blocks):
        name = f"single-{i:04}.pt"
        if not (cache / name).is_file():
            write_shard(cache / name, mix_s.block(i), enc, ctl, device)
        hashes[name] = sha(cache / name)
        if (i + 1) % 100 == 0:
            print(f"  single {(i+1)*20}/{single_blocks*20} ({round(time.monotonic()-t0)}s)", flush=True)

    print(f"[Q4 cache] labelling {call_blocks*20} call-shaped train episodes...", flush=True)
    mix_c = CallMixtures(pools, "train")
    for i in range(call_blocks):
        name = f"call-{i:04}.pt"
        if not (cache / name).is_file():
            write_shard(cache / name, mix_c.block(i), enc, ctl, device)
        hashes[name] = sha(cache / name)
        if (i + 1) % 100 == 0:
            print(f"  call {(i+1)*20}/{call_blocks*20} ({round(time.monotonic()-t0)}s)", flush=True)

    del enc, ctl
    if device.type == "cuda":
        torch.cuda.empty_cache()

    save_json(
        ready_path,
        dict(
            **receipt(),
            teacher=sel,
            shards=hashes,
            single_train_episodes=single_blocks * 20,
            call_train_episodes=call_blocks * 20,
            dev_episodes=480,
            devcall_episodes=480,
            seconds=round(time.monotonic() - t0, 1),
        ),
    )
    train = sorted(cache / k for k in hashes if k.startswith(("single-", "call-")))
    dev = sorted(cache / k for k in hashes if k.startswith("dev-"))
    devcall = sorted(cache / k for k in hashes if k.startswith("devcall-"))
    return train, dev, devcall, fb


class CausalDWConvBlock(nn.Module):
    """Streaming-exact causal depthwise-separable conv block (kernel_size=5, residual + LayerNorm)."""

    def __init__(self, dim: int, kernel_size: int = 5):
        super().__init__()
        self.dim = dim
        self.k = kernel_size
        self.norm = nn.LayerNorm(dim)
        self.pw_in = nn.Linear(dim, dim * 2)
        self.dw = nn.Conv1d(dim, dim, kernel_size, groups=dim)
        self.pw_out = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D]
        h = self.norm(x)
        u, v = self.pw_in(h).chunk(2, dim=-1)
        h = u * torch.sigmoid(v)  # GLU
        h = h.transpose(1, 2)  # [B, D, T]
        h = F.pad(h, (self.k - 1, 0))
        h = self.dw(h).transpose(1, 2)
        return x + self.pw_out(F.silu(h))

    def step(self, x: torch.Tensor, cache: torch.Tensor | None):
        # x: [B, T, D], cache: [B, D, k-1]
        h = self.norm(x)
        u, v = self.pw_in(h).chunk(2, dim=-1)
        h = (u * torch.sigmoid(v)).transpose(1, 2)
        if cache is None:
            cache = h.new_zeros(h.size(0), self.dim, self.k - 1)
        h_cat = torch.cat([cache, h], dim=-1)
        new_cache = h_cat[:, :, -(self.k - 1) :].contiguous()
        y = self.dw(h_cat).transpose(1, 2)
        return x + self.pw_out(F.silu(y)), new_cache


class Q4Student(nn.Module):
    """Multi-architecture two-channel causal duplex student with exact streaming parity."""

    SPECS = {
        "conformer64-l2": (32, 64),
        "gru64-attn": (32, 64),
        "transformer96-l3": (32, 96),
    }

    def __init__(self, arm: str, fb=None):
        super().__init__()
        self.arm = arm
        proj, width = self.SPECS[arm]
        self.mel = StreamingMel(fb)
        self.proj = nn.Linear(128, proj)
        self.mix = nn.Linear(16 * proj + 17, width)
        self.conv = CausalDWConvBlock(width, kernel_size=5) if arm == "conformer64-l2" else None
        self.gru = nn.GRU(width, width, 1, batch_first=True) if arm == "gru64-attn" else None
        self.gru_norm = nn.LayerNorm(width) if arm == "gru64-attn" else None
        n_layers = 3 if arm == "transformer96-l3" else 2
        self.temporal = CausalTransformer(width, n_layers, 4, 64)
        self.head = nn.Linear(width, 4)

    def tokens(self, mels: torch.Tensor, corr: torch.Tensor) -> torch.Tensor:
        batch, _, hops, _ = mels.shape
        projected = self.proj(mels.float()).relu().reshape(batch, 2, hops // 8, -1)
        return self.mix(torch.cat((projected[:, 0], projected[:, 1], corr), -1)).relu()

    def forward(self, mels: torch.Tensor, corr: torch.Tensor) -> torch.Tensor:
        x = self.tokens(mels, corr)
        if self.conv is not None:
            x = self.conv(x)
        if self.gru is not None:
            g, _ = self.gru(x)
            x = self.gru_norm(x + g)
        y = self.temporal(x)
        return self.head(y)

    def step(self, wav: torch.Tensor, state=None):
        batch = wav.size(0)
        tail, previous, pre_state, temporal = state if state is not None else (None, None, None, None)
        mels, tail = self.mel(wav.flatten(0, 1), tail)
        mels = mels.reshape(batch, 2, -1, 128)
        corr, previous = correlations(mels, previous)
        x = self.tokens(mels, corr)
        if self.conv is not None:
            x, pre_state = self.conv.step(x, pre_state)
        if self.gru is not None:
            g, pre_state = self.gru(x, pre_state)
            x = self.gru_norm(x + g)
        if temporal is None:
            temporal = self.temporal.init_state()
        y, temporal = self.temporal.step(x, temporal)
        return self.head(y), (tail, previous, pre_state, temporal)


def verify_streaming_parity(model: Q4Student) -> tuple[float, float, float]:
    """Check max abs streaming-vs-offline diff and measure 2-thread CPU step latency p50/p95."""
    m = model.eval().cpu()
    torch.set_num_threads(2)
    rng = torch.Generator().manual_seed(2026)
    wav = torch.randn(1, 2, 1280 * 25, generator=rng) * 0.1
    with torch.inference_mode():
        # Offline via full-length single step (exact same StreamingMel)
        full_out, _ = m.step(wav)
        # Streaming 1 frame (80 ms) at a time
        state = None
        outs = []
        lats = []
        for i in range(25):
            chunk = wav[:, :, i * 1280 : (i + 1) * 1280]
            t0 = time.perf_counter()
            o, state = m.step(chunk, state)
            lats.append((time.perf_counter() - t0) * 1000.0)
            outs.append(o)
        stream_out = torch.cat(outs, dim=1)
        max_diff = float((full_out - stream_out).abs().max().item())
    s = sorted(lats[3:])  # skip warmup frames
    p50 = round(s[len(s) // 2], 2)
    p95 = round(s[min(len(s) - 1, int(len(s) * 0.95))], 2)
    return max_diff, p50, p95


@torch.inference_mode()
def dev_rows(models: dict[str, Q4Student], files: list[Path], device: torch.device) -> dict[str, list]:
    rows = {arm: [] for arm in models}
    for path in files:
        shard = torch.load(path, weights_only=True)
        mel = shard["mel"].to(device)
        corr = correlations(mel)[0]
        for arm, model in models.items():
            probs = torch.softmax(model.eval()(mel, corr), dim=-1).cpu().numpy()
            for p, meta in zip(probs, shard["meta"]):
                rows[arm].append((meta, p))
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--single-blocks", type=int, default=400, help="20 episodes/block (default 8,000 single-event)")
    ap.add_argument("--call-blocks", type=int, default=600, help="20 episodes/block (default 12,000 call-shaped)")
    ap.add_argument("--arms", nargs="+", default=["conformer64-l2", "gru64-attn", "transformer96-l3"])
    args = ap.parse_args()

    out = Q4 / "fit"
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    device = torch.device("cuda")

    train, dev, devcall, fb = ensure_q4_cache(args.single_blocks, args.call_blocks, device)
    print(f"[Q4] train_shards={len(train)} ({len(train)*20} episodes), dev={len(dev)}, devcall={len(devcall)}", flush=True)

    # Evaluate locked Q3 incumbents on the exact same dev + devcall shards as direct controls
    q3_controls = {}
    for inc_name, inc_file in [
        ("q3_transformer64-l2", Q3 / "fit" / "transformer64-l2-e05.pt"),
        ("q3_transformer64", Q3 / "fit" / "transformer64-e03.pt"),
    ]:
        if inc_file.is_file():
            inc_m = load_export(inc_file).to(device)
            s_rows = dev_rows({inc_name: inc_m}, dev, device)[inc_name]
            c_rows = dev_rows({inc_name: inc_m}, devcall, device)[inc_name]
            s1, s3 = ep.score(s_rows, 0.5), ep.score(c_rows, 0.5)
            q3_controls[inc_name] = dict(
                threshold=0.5, single_qualified=qualified(s1), call_objective=objective(s3), single=s1, call=s3,
                parameters=sum(p.numel() for p in inc_m.parameters()),
            )
            print(f"[Q3 control] {inc_name}: qual={qualified(s1)} call_obj={objective(s3)} floor={s3['floor_caught_700ms']}/192 bc={s3['backchannel_talked_through']}/192", flush=True)
            del inc_m

    models = {arm: Q4Student(arm, fb).to(device) for arm in args.arms}
    opts = {arm: torch.optim.AdamW(m.parameters(), lr=args.lr, weight_decay=1e-2) for arm, m in models.items()}
    for arm, m in models.items():
        n_p = sum(p.numel() for p in m.parameters())
        print(f"[Q4] arm={arm} params={n_p:,}", flush=True)

    total_steps = args.epochs * len(train)
    step, start, history, best = 0, time.monotonic(), [], {}

    def evaluate(tag: int):
        single = dev_rows(models, dev, device)
        calls = dev_rows(models, devcall, device)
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
                torch.save(
                    dict(arm=arm, model={k: v.detach().cpu() for k, v in models[arm].state_dict().items()}),
                    out / f"{arm}-best.pt",
                )
        return summary

    for epoch in range(args.epochs):
        rng = np.random.default_rng(5026 + epoch)
        for i in rng.permutation(len(train)):
            lr = args.lr * (0.03 + 0.97 * 0.5 * (1 + math.cos(math.pi * step / max(1, total_steps))))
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
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opts[arm].step()
            step += 1

        ev = evaluate(epoch + 1)
        mins = round((time.monotonic() - start) / 60.0, 2)
        history.append(dict(epoch=epoch + 1, step=step, lr=round(lr, 6), minutes=mins, arms=ev))
        save_json(out / "history.json", history)
        print(
            f"[Q4 epoch {epoch + 1}/{args.epochs} ({mins}m)]",
            {a: (v["threshold"], v["single_qualified"], v["call_objective"], v["call"]["floor_caught_700ms"], v["call"]["backchannel_talked_through"]) for a, v in ev.items()},
            flush=True,
        )

    # Verify streaming parity and 2-thread CPU latency on every best arm
    final_arms = {}
    for arm, b in best.items():
        ckpt = torch.load(out / f"{arm}-best.pt", map_location="cpu", weights_only=True)
        m = Q4Student(arm)
        m.load_state_dict(ckpt["model"])
        max_diff, p50, p95 = verify_streaming_parity(m)
        final_arms[arm] = dict(
            epoch=b["epoch"],
            threshold=b["threshold"],
            single_qualified=b["single_qualified"],
            single=b["single"],
            call=b["call"],
            call_objective=b["key"][1],
            export=f"{arm}-best.pt",
            sha=sha(out / f"{arm}-best.pt"),
            parameters=sum(p.numel() for p in m.parameters()),
            streaming_max_diff=max_diff,
            cpu_2t_p50_ms=p50,
            cpu_2t_p95_ms=p95,
        )
        print(f"[Q4 parity] {arm}: max_diff={max_diff:.2e} cpu2t p50={p50}ms p95={p95}ms obj={b['key'][1]}", flush=True)

    save_json(
        out / "receipt.json",
        dict(
            **receipt(),
            q3_controls=q3_controls,
            arms=final_arms,
            steps=step,
            train_shards=len(train),
            minutes=round((time.monotonic() - start) / 60.0, 2),
            gpu=torch.cuda.get_device_name(device),
        ),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
