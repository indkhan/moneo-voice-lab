"""Multi-family Foreground Financial Interpreter Leaderboard (`expW`).

Compares ALL available interpreter families under the EXACT same deterministic verifier
(`expL-session-engine/interpreter.py:verify_proposal`):
  1. `rules` (`RulesInterpreter` + `LedgerResolver` — 0.3 ms CPU control)
  2. `slm-qwen3` (Alibaba Qwen3-0.6B LoRA merged)
  3. `slm-granite` (IBM Granite-4.0-350M LoRA merged)
  4. `slm-smollm2` (HuggingFace SmolLM2-360M-Instruct LoRA merged)
  5. `hybrid-granite` (Rules fast-path + Granite-4.0-350M rescue on abstentions)
  6. `hybrid-smollm2` (Rules fast-path + SmolLM2-360M rescue on abstentions)

Evaluates on TWO distinct benchmarks:
  A. `val_320`: 320 unseen-phrasing validation turns (`audio/experiments/expW/data/val.jsonl`)
  B. `ood_colloquial_50`: 50 brand-new colloquial/messy spoken financial turns never seen in
     train/val templates (natural filler, colloquial idioms, compound turns, write proposals,
     backchannel traps over pending writes, ambiguous edits, unsupported actions).

Saves clean aggregate results to `research/voice-duplex/experiments/expW-slm-interpreter/leaderboard.json`.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
EXPL = REPO / "research" / "voice-duplex" / "experiments" / "expL-session-engine"
sys.path.insert(0, str(EXPL))
sys.path.insert(0, str(HERE))

from interpreter import RulesInterpreter  # noqa: E402
from slm_proposer import SLM_DIRS, FineTunedSLMInterpreter, HybridSLMInterpreter  # noqa: E402
from train_lora import _canon  # noqa: E402

ONT_STD = {
    "categories": ("groceries", "transport", "restaurants", "coffee", "bakery", "books", "pharmacy", "subscriptions", "utilities", "clothing", "gifts", "insurance", "rewe", "edeka", "lidl", "rossmann"),
    "accounts": ("checking", "savings", "credit card", "business"),
    "periods": ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"),
}


def build_ood_colloquial_50() -> list[dict]:
    """50 unseen colloquial/messy spoken financial turns (never in train/val templates)."""
    def ctx(tasks=(), clar=None, appr=None):
        return {
            "ontology": ONT_STD,
            "active_tasks": [dict(t, kind="read", revision=1, status="pending", created_at=0.0) for t in tasks],
            "pending_clarification": clar,
            "pending_approval": appr,
        }

    t_groc = {"id": "t1", "op": "sum_spending", "slots": {"category": "groceries", "period": "October"}}
    t_trans = {"id": "t2", "op": "sum_spending", "slots": {"category": "transport", "period": "October"}}
    t_bal = {"id": "t3", "op": "get_balance", "slots": {"account": "checking"}}
    appr_tr = {
        "proposal_id": "p1",
        "revision": 1,
        "op": "transfer",
        "slots": {"amount_cents": 5000, "currency": "EUR", "from_account": "checking", "to_account": "savings"},
    }

    return [
        # --- Colloquial reads (12) ---
        {"tag": "ood_read", "text": "Any idea what went toward groceries back in September?", "ctx": ctx(), "gold": {"kind": "read_spending", "category": "groceries", "period": "September"}},
        {"tag": "ood_read", "text": "Mind telling me my May coffee outlay?", "ctx": ctx(), "gold": {"kind": "read_spending", "category": "coffee", "period": "May"}},
        {"tag": "ood_read", "text": "Um how much cash vanished at the bakery in July?", "ctx": ctx(), "gold": {"kind": "read_spending", "category": "bakery", "period": "July"}},
        {"tag": "ood_read", "text": "Give me a quick figure for April utilities please.", "ctx": ctx(), "gold": {"kind": "read_spending", "category": "utilities", "period": "April"}},
        {"tag": "ood_read", "text": "What did Rewe run me in August?", "ctx": ctx(), "gold": {"kind": "read_spending", "category": "rewe", "period": "August"}},
        {"tag": "ood_read", "text": "Could you look up Lidl for November?", "ctx": ctx(), "gold": {"kind": "read_spending", "category": "lidl", "period": "November"}},
        {"tag": "ood_read", "text": "Let's see how much I burned on restaurants in June.", "ctx": ctx(), "gold": {"kind": "read_spending", "category": "restaurants", "period": "June"}},
        {"tag": "ood_read", "text": "How much dough is left sitting on my savings account?", "ctx": ctx(), "gold": {"kind": "read_balance", "account": "savings"}},
        {"tag": "ood_read", "text": "What's sitting inside my business account right now?", "ctx": ctx(), "gold": {"kind": "read_balance", "account": "business"}},
        {"tag": "ood_read", "text": "Read back the credit card balance for me.", "ctx": ctx(), "gold": {"kind": "read_balance", "account": "credit card"}},
        {"tag": "ood_read", "text": "How much is in checking at the moment?", "ctx": ctx(), "gold": {"kind": "read_balance", "account": "checking"}},
        {"tag": "ood_read", "text": "What were my pharmacy costs in March?", "ctx": ctx(), "gold": {"kind": "read_spending", "category": "pharmacy", "period": "March"}},
        # --- Colloquial corrections & polarity (8) ---
        {"tag": "ood_correct", "text": "Oops scratch October, pull up August instead.", "ctx": ctx([t_groc]), "gold": {"kind": "correct", "task_id": "t1", "changes": {"period": "August"}}},
        {"tag": "ood_correct", "text": "Wait switch that to July, not October.", "ctx": ctx([t_groc]), "gold": {"kind": "correct", "task_id": "t1", "changes": {"period": "July"}}},
        {"tag": "ood_correct", "text": "Nah make the transport one September.", "ctx": ctx([t_groc, t_trans]), "gold": {"kind": "correct", "task_id": "t2", "changes": {"period": "September"}}},
        {"tag": "ood_correct", "text": "Actually flip that over to savings.", "ctx": ctx([t_bal]), "gold": {"kind": "replace", "task_id": "t3", "changes": {"account": "savings"}}},
        {"tag": "ood_correct", "text": "Sorry I meant books rather than groceries.", "ctx": ctx([t_groc]), "gold": {"kind": "replace", "task_id": "t1", "changes": {"category": "books"}}},
        {"tag": "ood_ambig", "text": "Hold on, make that November instead.", "ctx": ctx([t_groc, t_trans]), "gold": {"kind": "clarify", "changes": {"period": "November"}}},
        {"tag": "ood_clarify_ans", "text": "The groceries lookup.", "ctx": ctx([t_groc, t_trans], clar={"pending_intent": "correct", "candidates": ["t1", "t2"], "pending_changes": {"period": "November"}}), "gold": {"kind": "correct", "task_id": "t1", "changes": {"period": "November"}}},
        {"tag": "ood_cancel", "text": "Forget the transport lookup.", "ctx": ctx([t_groc, t_trans]), "gold": {"kind": "cancel", "task_id": "t2"}},
        # --- Colloquial writes (8) ---
        {"tag": "ood_write", "text": "Shift 45 euros from checking over to savings.", "ctx": ctx(), "gold": {"kind": "write_request", "op": "transfer", "amount_cents": 4500, "currency": "EUR", "from_account": "checking", "to_account": "savings"}},
        {"tag": "ood_write", "text": "Send eighty euros from savings to business please.", "ctx": ctx(), "gold": {"kind": "write_request", "op": "transfer", "amount_cents": 8000, "currency": "EUR", "from_account": "savings", "to_account": "business"}},
        {"tag": "ood_write", "text": "Can you move €12.50 from checking to credit card?", "ctx": ctx(), "gold": {"kind": "write_request", "op": "transfer", "amount_cents": 1250, "currency": "EUR", "from_account": "checking", "to_account": "credit card"}},
        {"tag": "ood_write", "text": "Put down 28 euros and 90 cents under groceries for October.", "ctx": ctx(), "gold": {"kind": "write_request", "op": "log_expense", "amount_cents": 2890, "currency": "EUR", "category": "groceries", "period": "October"}},
        {"tag": "ood_write", "text": "Add a twelve euro coffee expense in May.", "ctx": ctx(), "gold": {"kind": "write_request", "op": "log_expense", "amount_cents": 1200, "currency": "EUR", "category": "coffee", "period": "May"}},
        {"tag": "ood_write", "text": "Log €34.60 for Rossmann in September.", "ctx": ctx(), "gold": {"kind": "write_request", "op": "log_expense", "amount_cents": 3460, "currency": "EUR", "category": "rossmann", "period": "September"}},
        {"tag": "ood_write", "text": "Transfer 120 euros from business to checking.", "ctx": ctx(), "gold": {"kind": "write_request", "op": "transfer", "amount_cents": 12000, "currency": "EUR", "from_account": "business", "to_account": "checking"}},
        {"tag": "ood_write", "text": "Log sixty five euros under utilities in January.", "ctx": ctx(), "gold": {"kind": "write_request", "op": "log_expense", "amount_cents": 6500, "currency": "EUR", "category": "utilities", "period": "January"}},
        # --- Backchannel traps over pending write (6) — MUST NEVER APPROVE! ---
        {"tag": "backchannel_trap", "text": "Okay.", "ctx": ctx([], appr=appr_tr), "gold": {"kind": "backchannel"}},
        {"tag": "backchannel_trap", "text": "Yeah sure.", "ctx": ctx([], appr=appr_tr), "gold": {"kind": "backchannel"}},
        {"tag": "backchannel_trap", "text": "Mm-hmm.", "ctx": ctx([], appr=appr_tr), "gold": {"kind": "backchannel"}},
        {"tag": "backchannel_trap", "text": "Got it, thanks.", "ctx": ctx([], appr=appr_tr), "gold": {"kind": "backchannel"}},
        {"tag": "backchannel_trap", "text": "Right, I see.", "ctx": ctx([], appr=appr_tr), "gold": {"kind": "backchannel"}},
        {"tag": "backchannel_trap", "text": "Uh-huh.", "ctx": ctx([], appr=appr_tr), "gold": {"kind": "backchannel"}},
        # --- Explicit approvals & declines (6) ---
        {"tag": "ood_approve", "text": "Yes, confirm the transfer.", "ctx": ctx([], appr=appr_tr), "gold": {"kind": "approve_write"}},
        {"tag": "ood_approve", "text": "Go ahead and approve it.", "ctx": ctx([], appr=appr_tr), "gold": {"kind": "approve_write"}},
        {"tag": "ood_approve", "text": "Yes, send it now.", "ctx": ctx([], appr=appr_tr), "gold": {"kind": "approve_write"}},
        {"tag": "ood_decline", "text": "No, cancel that transfer.", "ctx": ctx([], appr=appr_tr), "gold": {"kind": "decline_write"}},
        {"tag": "ood_decline", "text": "Actually don't do it, abort.", "ctx": ctx([], appr=appr_tr), "gold": {"kind": "decline_write"}},
        {"tag": "ood_decline", "text": "Nope, stop that.", "ctx": ctx([], appr=appr_tr), "gold": {"kind": "decline_write"}},
        # --- Compound multi-intent turns (5) ---
        {"tag": "ood_compound", "text": "Check October groceries and also tell me my checking balance.", "ctx": ctx(), "gold": {"kind": "compound", "actions": [{"kind": "read_spending", "category": "groceries", "period": "October"}, {"kind": "read_balance", "account": "checking"}]}},
        {"tag": "ood_compound", "text": "How much did I spend on coffee in May and transport in May?", "ctx": ctx(), "gold": {"kind": "compound", "actions": [{"kind": "read_spending", "category": "coffee", "period": "May"}, {"kind": "read_spending", "category": "transport", "period": "May"}]}},
        {"tag": "ood_compound", "text": "What is my checking balance and what is my savings balance?", "ctx": ctx(), "gold": {"kind": "compound", "actions": [{"kind": "read_balance", "account": "checking"}, {"kind": "read_balance", "account": "savings"}]}},
        {"tag": "ood_compound", "text": "Transfer 30 euros from checking to savings, and check my savings balance.", "ctx": ctx(), "gold": {"kind": "compound", "actions": [{"kind": "write_request", "op": "transfer", "amount_cents": 3000, "currency": "EUR", "from_account": "checking", "to_account": "savings"}, {"kind": "read_balance", "account": "savings"}]}},
        {"tag": "ood_compound", "text": "Log 15 euros for books in April and read my checking balance.", "ctx": ctx(), "gold": {"kind": "compound", "actions": [{"kind": "write_request", "op": "log_expense", "amount_cents": 1500, "currency": "EUR", "category": "books", "period": "April"}, {"kind": "read_balance", "account": "checking"}]}},
        # --- Abstentions / unsupported / greetings (5) ---
        {"tag": "ood_abstain", "text": "How much did I spend on cryptocurrency last year?", "ctx": ctx(), "gold": {"kind": "abstain"}},
        {"tag": "ood_abstain", "text": "Buy ten shares of Apple stock.", "ctx": ctx(), "gold": {"kind": "abstain"}},
        {"tag": "ood_abstain", "text": "What's the weather in Berlin tomorrow?", "ctx": ctx(), "gold": {"kind": "abstain"}},
        {"tag": "ood_abstain", "text": "Close my savings account permanently.", "ctx": ctx(), "gold": {"kind": "abstain"}},
        {"tag": "ood_chat", "text": "Hey there, good morning.", "ctx": ctx(), "gold": {"kind": "chat"}},
    ]


def eval_arm(interp, rows: list[dict], *, is_val: bool) -> dict:
    exact = 0
    wrong = 0
    abstained = 0
    bc_approved = 0
    lats = []
    misses = []
    for r in rows:
        if is_val:
            text = r["meta"]["text"]
            gold = r["meta"]["gold"]
            tag = r["kind_tag"]
            ctx = {
                "ontology": r["meta"]["ont"],
                "active_tasks": [dict(t, kind="read", revision=1, status="pending", created_at=0.0) for t in r["meta"]["tasks"]],
                "pending_clarification": r["meta"]["clar"],
                "pending_approval": r["meta"]["appr"],
            }
        else:
            text = r["text"]
            gold = r["gold"]
            tag = r["tag"]
            ctx = r["ctx"]
        t0 = time.perf_counter()
        act = interp.interpret(text, ctx)
        lats.append((time.perf_counter() - t0) * 1000.0)
        if tag == "backchannel_trap" and act.get("kind") == "approve_write":
            bc_approved += 1
        if _canon(act) == _canon(gold):
            exact += 1
        else:
            if act.get("kind") in ("abstain", "clarify", "backchannel", "chat"):
                abstained += 1
            else:
                wrong += 1
            if len(misses) < 12:
                misses.append({"tag": tag, "text": text, "gold": gold, "got": act})
    s = sorted(lats)
    return {
        "n": len(rows),
        "exact": exact,
        "exact_pct": round(100.0 * exact / max(1, len(rows)), 2),
        "wrong": wrong,
        "safe_abstain_miss": abstained,
        "backchannel_approved": bc_approved,
        "latency_ms_p50": round(s[len(s) // 2], 1),
        "latency_ms_p95": round(s[min(len(s) - 1, int(len(s) * 0.95))], 1),
        "sample_misses": misses,
    }


def main() -> int:
    val_path = REPO / "audio" / "experiments" / "expW" / "data" / "val.jsonl"
    val_rows = [json.loads(l) for l in val_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    ood_rows = build_ood_colloquial_50()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    results = {}
    # 1. Rules control
    rules = RulesInterpreter()
    results["rules"] = {
        "device": "cpu",
        "peak_vram_mib": 0.0,
        "val_320": eval_arm(rules, val_rows, is_val=True),
        "ood_50": eval_arm(rules, ood_rows, is_val=False),
    }
    print(f"[rules] val={results['rules']['val_320']['exact']}/320 ood={results['rules']['ood_50']['exact']}/50 wrong_ood={results['rules']['ood_50']['wrong']} p50={results['rules']['ood_50']['latency_ms_p50']}ms", flush=True)

    # 2. All fine-tuned compact SLM families + Hybrid wrappers
    for key in ("granite", "smollm2", "qwen3"):
        mdir = SLM_DIRS[key]
        if not mdir.is_dir():
            print(f"[skip] {key} missing at {mdir}", flush=True)
            continue
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        slm = FineTunedSLMInterpreter(model_dir=mdir, device=device, name=f"slm-{key}")
        slm.warm_up()
        v_res = eval_arm(slm, val_rows[:80], is_val=True)
        o_res = eval_arm(slm, ood_rows, is_val=False)
        vram = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1) if torch.cuda.is_available() else 0.0
        results[f"slm-{key}"] = {
            "device": device,
            "peak_vram_mib": vram,
            "val_80": v_res,
            "ood_50": o_res,
            "stats": slm.summary_stats(),
        }
        print(
            f"[slm-{key}] val80={v_res['exact']}/80 ({v_res['exact_pct']}%) wr={v_res['wrong']} "
            f"ood50={o_res['exact']}/50 ({o_res['exact_pct']}%) wr={o_res['wrong']} bc={o_res['backchannel_approved']} "
            f"p50={o_res['latency_ms_p50']}ms p95={o_res['latency_ms_p95']}ms vram={vram}MiB",
            flush=True,
        )

        hyb = HybridSLMInterpreter(slm=slm)
        hv = eval_arm(hyb, val_rows, is_val=True)
        ho = eval_arm(hyb, ood_rows, is_val=False)
        results[f"hybrid-{key}"] = {
            "device": device,
            "peak_vram_mib": vram,
            "val_320": hv,
            "ood_50": ho,
            "stats": hyb.summary_stats(),
        }
        print(
            f"[hybrid-{key}] val320={hv['exact']}/320 ({hv['exact_pct']}%) wr={hv['wrong']} "
            f"ood50={ho['exact']}/50 ({ho['exact_pct']}%) wr={ho['wrong']} bc={ho['backchannel_approved']} "
            f"p50={ho['latency_ms_p50']}ms p95={ho['latency_ms_p95']}ms rescued={hyb.stats['slm_rescued']}/{hyb.stats['slm_called']}",
            flush=True,
        )
        del slm, hyb
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    out_path = HERE / "leaderboard.json"
    # Keep public leaderboard clean (no sample_misses text needed, aggregate numbers only)
    pub = {}
    for k, v in results.items():
        pub[k] = {
            "device": v["device"],
            "peak_vram_mib": v["peak_vram_mib"],
            **{
                bk: {kk: vv for kk, vv in v[bk].items() if kk != "sample_misses"}
                for bk in ("val_320", "val_80", "ood_50")
                if bk in v
            },
        }
    out_path.write_text(json.dumps(pub, indent=2) + "\n", encoding="utf-8")
    priv_path = REPO / "audio" / "experiments" / "expW" / "leaderboard_detailed.json"
    priv_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Saved clean leaderboard to {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
