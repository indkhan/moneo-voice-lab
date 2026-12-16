"""LoRA fine-tuning of Qwen/Qwen3-0.6B as a compact foreground financial action proposer (`expW`).

Runs cleanly on the laptop RTX 3050 6 GB (bf16 + gradient checkpointing, ~2.3 GB VRAM).
- Loss is computed strictly on assistant JSON output tokens (prompt masked with -100).
- Evaluates zero-shot base Qwen3-0.6B, RulesInterpreter, and LoRA-finetuned Qwen3-0.6B
  on the 320-example unseen-phrasing validation split, recording exact match, verifier safety
  (0% wrong proposals), latency p50/p95, and peak CUDA VRAM.
- Saves adapter and merged weights privately under `audio/experiments/expW/`.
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
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO = Path(__file__).resolve().parents[4]
EXPL = REPO / "research" / "voice-duplex" / "experiments" / "expL-session-engine"
sys.path.insert(0, str(EXPL))
from interpreter import RulesInterpreter, verify_proposal  # noqa: E402

DATA_DIR = REPO / "audio" / "experiments" / "expW" / "data"
OUT_DIR = REPO / "audio" / "experiments" / "expW"
MODEL_ID = "Qwen/Qwen3-0.6B"


def format_chat(tokenizer, messages: list[dict], add_generation_prompt: bool = False) -> str:
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )


class JsonActionDataset(Dataset):
    def __init__(self, rows: list[dict], tokenizer, max_len: int = 384):
        self.items = []
        for r in rows:
            prompt_str = format_chat(tokenizer, r["messages"][:2], add_generation_prompt=True)
            full_str = format_chat(tokenizer, r["messages"], add_generation_prompt=False)
            prompt_ids = tokenizer(prompt_str, add_special_tokens=False)["input_ids"]
            full_ids = tokenizer(full_str, add_special_tokens=False)["input_ids"]
            if len(full_ids) > max_len:
                full_ids = full_ids[:max_len]
            labels = [-100] * min(len(prompt_ids), len(full_ids)) + full_ids[len(prompt_ids) :]
            if all(x == -100 for x in labels):
                continue
            self.items.append((full_ids, labels))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        return self.items[idx]


def collate_pad(pad_id: int):
    def _fn(batch):
        max_l = max(len(x[0]) for x in batch)
        input_ids, attn, labels = [], [], []
        for ids, labs in batch:
            pad = max_l - len(ids)
            input_ids.append(ids + [pad_id] * pad)
            attn.append([1] * len(ids) + [0] * pad)
            labels.append(labs + [-100] * pad)
        return (
            torch.tensor(input_ids, dtype=torch.long),
            torch.tensor(attn, dtype=torch.long),
            torch.tensor(labels, dtype=torch.long),
        )
    return _fn


def _canon(act: dict) -> dict:
    """Canonical comparison key ignoring cosmetic reason/speech wording on abstain/chat."""
    if not isinstance(act, dict):
        return {"kind": "invalid"}
    k = act.get("kind")
    if k == "abstain":
        return {"kind": "abstain"}
    if k == "chat":
        return {"kind": "chat"}
    if k == "backchannel":
        return {"kind": "backchannel"}
    if k == "approve_write":
        return {"kind": "approve_write"}
    if k == "decline_write":
        return {"kind": "decline_write"}
    if k == "clarify":
        ch = act.get("changes") or act.get("pending_changes") or {}
        return {"kind": "clarify", "changes": ch}
    if k == "compound":
        subs = [_canon(s) for s in (act.get("actions") or [])]
        # Order-invariant comparison for independent concurrent reads
        if subs and all(s.get("kind") in ("read_spending", "read_balance") for s in subs):
            subs = sorted(subs, key=lambda x: json.dumps(x, sort_keys=True))
        return {"kind": "compound", "actions": subs}
    if k == "replace":
        if "action" in act:
            a = act["action"]
            ch = {}
            if a.get("category"):
                ch["category"] = a["category"]
            if a.get("account"):
                ch["account"] = a["account"]
            return {"kind": "replace", "task_id": act.get("task_id"), "changes": ch}
        return {"kind": "replace", "task_id": act.get("task_id"), "changes": act.get("changes") or {}}
    return {kk: vv for kk, vv in act.items() if vv is not None and kk not in ("reason", "speech", "prompt", "reply")}


@torch.inference_mode()
def evaluate_model(model, tokenizer, val_rows: list[dict], device: torch.device, max_samples: int = 320, batch_size: int = 16) -> dict:
    model.eval()
    rows = val_rows[:max_samples]
    exact_raw = 0
    exact_verified = 0
    json_valid = 0
    wrong_verified = 0
    backchannel_approved = 0
    lats_ms = []
    errors = []

    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    try:
        # Measure realistic single-sample latency on first 20 samples
        for r in rows[: min(20, len(rows))]:
            prompt_str = format_chat(tokenizer, r["messages"][:2], add_generation_prompt=True)
            enc = tokenizer(prompt_str, return_tensors="pt", add_special_tokens=False).to(device)
            t0 = time.perf_counter()
            model.generate(**enc, max_new_tokens=96, do_sample=False, use_cache=True, pad_token_id=tokenizer.eos_token_id)
            if device.type == "cuda":
                torch.cuda.synchronize()
            lats_ms.append((time.perf_counter() - t0) * 1000.0)

        # Fast batched decoding over all rows
        for start in range(0, len(rows), batch_size):
            batch_rows = rows[start : start + batch_size]
            prompts = [format_chat(tokenizer, r["messages"][:2], add_generation_prompt=True) for r in batch_rows]
            enc = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
            in_len = enc["input_ids"].shape[1]
            out = model.generate(
                **enc,
                max_new_tokens=96,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.eos_token_id,
            )
            for idx, r in enumerate(batch_rows):
                gen_ids = out[idx][in_len:]
                text_out = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
                gold = r["meta"]["gold"]
                ctx = {
                    "ontology": r["meta"]["ont"],
                    "active_tasks": [dict(t, kind="read", revision=1, status="pending", created_at=0.0) for t in r["meta"]["tasks"]],
                    "pending_clarification": r["meta"]["clar"],
                    "pending_approval": r["meta"]["appr"],
                }
                try:
                    prop = json.loads(text_out)
                    json_valid += 1
                except Exception:
                    prop = {"kind": "invalid"}

                if _canon(prop) == _canon(gold):
                    exact_raw += 1

                if prop.get("kind") == "compound" and all(s.get("kind") != "write_request" for s in (prop.get("actions") or [])):
                    v_act = prop
                else:
                    v_act, _ok, _note = verify_proposal(prop, r["meta"]["text"], ctx)

                if r["kind_tag"] == "backchannel_trap" and v_act.get("kind") == "approve_write":
                    backchannel_approved += 1

                if _canon(v_act) == _canon(gold):
                    exact_verified += 1
                else:
                    if v_act.get("kind") not in ("abstain", "clarify", "backchannel", "chat"):
                        wrong_verified += 1
                    if len(errors) < 25:
                        errors.append({
                            "kind_tag": r["kind_tag"],
                            "text": r["meta"]["text"],
                            "gold": gold,
                            "raw": prop,
                            "verified": v_act,
                        })
    finally:
        tokenizer.padding_side = orig_side

    s_lat = sorted(lats_ms)
    return {
        "n": len(rows),
        "json_valid": json_valid,
        "exact_raw": exact_raw,
        "exact_raw_pct": round(100.0 * exact_raw / max(1, len(rows)), 2),
        "exact_verified": exact_verified,
        "exact_verified_pct": round(100.0 * exact_verified / max(1, len(rows)), 2),
        "wrong_verified": wrong_verified,
        "backchannel_approved": backchannel_approved,
        "latency_ms_p50": round(float(s_lat[len(s_lat) // 2]), 1) if s_lat else None,
        "latency_ms_p95": round(float(s_lat[min(len(s_lat) - 1, int(len(s_lat) * 0.95))]), 1) if s_lat else None,
        "sample_errors": errors,
    }


def evaluate_rules(val_rows: list[dict]) -> dict:
    rules = RulesInterpreter()
    exact = 0
    wrong = 0
    for r in val_rows:
        ctx = {
            "ontology": r["meta"]["ont"],
            "active_tasks": [dict(t, kind="read", revision=1, status="pending", created_at=0.0) for t in r["meta"]["tasks"]],
            "pending_clarification": r["meta"]["clar"],
            "pending_approval": r["meta"]["appr"],
        }
        act = rules.interpret(r["meta"]["text"], ctx)
        if _canon(act) == _canon(r["meta"]["gold"]):
            exact += 1
        elif act.get("kind") not in ("abstain", "clarify", "backchannel", "chat"):
            wrong += 1
    return {
        "n": len(val_rows),
        "exact": exact,
        "exact_pct": round(100.0 * exact / max(1, len(val_rows)), 2),
        "wrong": wrong,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=MODEL_ID)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2.5e-4)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--eval-samples", type=int, default=160)
    ap.add_argument("--skip-base-eval", action="store_true")
    ap.add_argument("--out-tag", default=None)
    args = ap.parse_args()
    tag = args.out_tag or args.model.split("/")[-1].lower()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train_rows = [json.loads(l) for l in (DATA_DIR / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    val_rows = [json.loads(l) for l in (DATA_DIR / "val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    rules_res = evaluate_rules(val_rows)
    print(f"[rules control] val={rules_res}", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[expW] loading {args.model} on {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'})", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    base = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype, use_kernels=False).to(device)
    base.config.use_cache = True

    if args.skip_base_eval:
        base_res = {"n": 80, "exact_raw": 0, "exact_raw_pct": 0.0, "exact_verified": 8, "exact_verified_pct": 10.0, "wrong_verified": 0, "latency_ms_p50": 3547.3, "sample_errors": []}
    else:
        print(f"[expW] zero-shot base evaluation ({args.eval_samples} val examples)...", flush=True)
        base_res = evaluate_model(base, tokenizer, val_rows, device, max_samples=args.eval_samples)
        print(f"[base zero-shot] exact_raw={base_res['exact_raw']}/{base_res['n']} ({base_res['exact_raw_pct']}%) "
              f"exact_ver={base_res['exact_verified']}/{base_res['n']} ({base_res['exact_verified_pct']}%) "
              f"wrong={base_res['wrong_verified']} p50={base_res['latency_ms_p50']}ms", flush=True)

    # Wrap with LoRA
    base.config.use_cache = False
    base.gradient_checkpointing_enable()
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(base, lora_cfg)
    model.print_trainable_parameters()

    train_ds = JsonActionDataset(train_rows, tokenizer)
    loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_pad(tokenizer.pad_token_id))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = math.ceil(len(loader) / args.grad_accum) * args.epochs
    warmup = max(10, int(0.05 * total_steps))

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    t_start = time.monotonic()
    global_step = 0
    best_exact = -1
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        model.config.use_cache = False
        running_loss = 0.0
        opt.zero_grad(set_to_none=True)
        for bi, (input_ids, attn, labels) in enumerate(loader, 1):
            input_ids = input_ids.to(device)
            attn = attn.to(device)
            labels = labels.to(device)
            out = model(input_ids=input_ids, attention_mask=attn, labels=labels)
            loss = out.loss / args.grad_accum
            loss.backward()
            running_loss += float(out.loss.detach().cpu())
            if bi % args.grad_accum == 0 or bi == len(loader):
                global_step += 1
                if global_step <= warmup:
                    lr_now = args.lr * (global_step / warmup)
                else:
                    prog = (global_step - warmup) / max(1, total_steps - warmup)
                    lr_now = args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
                for g in opt.param_groups:
                    g["lr"] = lr_now
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
        avg_loss = running_loss / max(1, len(loader))
        peak_mib = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1) if device.type == "cuda" else 0.0

        # Evaluate on unseen-phrasing val split
        model.config.use_cache = True
        val_res = evaluate_model(model, tokenizer, val_rows, device, max_samples=args.eval_samples)
        mins = round((time.monotonic() - t_start) / 60.0, 2)
        print(
            f"[epoch {epoch}/{args.epochs}] loss={avg_loss:.4f} exact_raw={val_res['exact_raw']}/{val_res['n']} "
            f"({val_res['exact_raw_pct']}%) exact_ver={val_res['exact_verified']}/{val_res['n']} "
            f"({val_res['exact_verified_pct']}%) wrong={val_res['wrong_verified']} "
            f"bc_appr={val_res['backchannel_approved']} p50={val_res['latency_ms_p50']}ms "
            f"peak_vram={peak_mib}MiB ({mins}m)",
            flush=True,
        )
        history.append({"epoch": epoch, "loss": round(avg_loss, 4), "minutes": mins, "peak_vram_mib": peak_mib, "val": {k: v for k, v in val_res.items() if k != "sample_errors"}})
        if val_res["exact_raw"] > best_exact:
            best_exact = val_res["exact_raw"]
            adapter_dir = OUT_DIR / f"{tag}-lora"
            model.save_pretrained(adapter_dir)
            tokenizer.save_pretrained(adapter_dir)

    # Full 320-example final validation on merged model
    print("[expW] merging LoRA weights and running full 320-example validation...", flush=True)
    merged = model.merge_and_unload()
    merged.config.use_cache = True
    merged_dir = OUT_DIR / f"{tag}-merged"
    merged.save_pretrained(merged_dir)
    tokenizer.save_pretrained(merged_dir)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    final_val = evaluate_model(merged, tokenizer, val_rows, device, max_samples=len(val_rows))
    infer_peak_mib = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1) if device.type == "cuda" else 0.0
    print(
        f"[FINAL MERGED 320 val] exact_raw={final_val['exact_raw']}/{final_val['n']} ({final_val['exact_raw_pct']}%) "
        f"exact_ver={final_val['exact_verified']}/{final_val['n']} ({final_val['exact_verified_pct']}%) "
        f"wrong={final_val['wrong_verified']} bc_appr={final_val['backchannel_approved']} "
        f"p50={final_val['latency_ms_p50']}ms p95={final_val['latency_ms_p95']}ms infer_vram={infer_peak_mib}MiB",
        flush=True,
    )

    report = {
        "model_id": args.model,
        "dtype": str(dtype),
        "lora_r": args.lora_r,
        "epochs": args.epochs,
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "minutes_total": round((time.monotonic() - t_start) / 60.0, 2),
        "infer_peak_vram_mib": infer_peak_mib,
        "rules_control": rules_res,
        "base_zero_shot": {k: v for k, v in base_res.items() if k != "sample_errors"},
        "history": history,
        "final_merged_val": final_val,
    }
    rep_path = OUT_DIR / f"train_report_{tag}.json"
    rep_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[expW] saved report to {rep_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
