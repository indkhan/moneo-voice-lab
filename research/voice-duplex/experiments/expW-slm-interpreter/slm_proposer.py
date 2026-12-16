"""Drop-in FineTunedSLMInterpreter and HybridSLMInterpreter for expL / SessionCall (`expW`).

Both arms sit strictly behind `expL-session-engine/interpreter.py`'s deterministic verifier
(`verify_proposal`), guaranteeing:
- 0 invented categories, accounts, periods, or amounts
- 0 unauthorized writes (backchannels NEVER approve writes)
- Mandatory clarification on ambiguous multi-task edits

`HybridSLMInterpreter` runs `RulesInterpreter` on the 0.3 ms CPU fast-path and invokes the
fine-tuned Qwen3-0.6B LoRA-merged proposer ONLY on rules abstentions (`not_understood`,
`mixed_read_write`, `transfer_*`, `unknown_category`) so ordinary requests stay <1 ms while
unseen messy phrasings get neural coverage.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from time import perf_counter

REPO = Path(__file__).resolve().parents[4]
EXPL = REPO / "research" / "voice-duplex" / "experiments" / "expL-session-engine"
if str(EXPL) not in sys.path:
    sys.path.insert(0, str(EXPL))

from interpreter import RulesInterpreter, verify_proposal  # noqa: E402

DEFAULT_MERGED_DIR = REPO / "audio" / "experiments" / "expW" / "granite-4.0-350m-merged"

SLM_DIRS = {
    "granite": REPO / "audio" / "experiments" / "expW" / "granite-4.0-350m-merged",
    "qwen3": REPO / "audio" / "experiments" / "expW" / "qwen3-0.6b-merged",
    "smollm2": REPO / "audio" / "experiments" / "expW" / "smollm2-360m-merged",
}

SYSTEM_PROMPT = (
    "You are the foreground financial action parser for a full-duplex voice assistant. "
    "Given State JSON (ontology, active tasks, pending clarification, pending approval) and the Caller transcript, "
    "output ONE compact JSON action object. Never invent entities, periods, or amounts. "
    "amount_cents is always integer minor units. Backchannels ('okay','sure','mm-hmm','yeah') NEVER approve writes."
)


def _compact_state(context: dict) -> str:
    ont = context["ontology"]
    state = {
        "categories": list(ont.get("categories", ())),
        "accounts": list(ont.get("accounts", ())),
        "periods": list(ont.get("periods", ())),
        "tasks": [
            {"id": t["id"], "op": t["op"], "slots": t["slots"]}
            for t in context.get("active_tasks", ())
            if t.get("status") not in ("cancelled", "failed")
        ],
        "clarify": context.get("pending_clarification"),
        "approval": context.get("pending_approval"),
    }
    return json.dumps(state, separators=(",", ":"))


class FineTunedSLMInterpreter:
    """In-process fine-tuned compact SLM structured proposer behind `verify_proposal()`."""

    name = "slm-granite-4.0-350m"

    def __init__(self, model_dir: str | Path = DEFAULT_MERGED_DIR, device: str = "auto", name: str | None = None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_dir = Path(model_dir)
        if not self.model_dir.is_dir():
            raise RuntimeError(f"Fine-tuned SLM directory not found: {self.model_dir}")
        self.name = name or f"slm-{self.model_dir.name.removesuffix('-merged')}"
        self.torch = torch
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        dtype = (
            torch.bfloat16
            if (self.device.type == "cuda" and torch.cuda.is_bf16_supported())
            else (torch.float16 if self.device.type == "cuda" else torch.float32)
        )
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir))
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        self.model = AutoModelForCausalLM.from_pretrained(
            str(self.model_dir), dtype=dtype, use_kernels=False
        ).to(self.device).eval()
        self.model.config.use_cache = True
        self._eos_ids = [self.tokenizer.eos_token_id]
        for tok in ("<|end_of_text|>", "<|im_end|>", "<|eot_id|>"):
            tid = self.tokenizer.convert_tokens_to_ids(tok)
            if isinstance(tid, int) and tid >= 0 and tid not in self._eos_ids:
                self._eos_ids.append(tid)
        self.stats = {
            "model_dir": str(self.model_dir),
            "device": str(self.device),
            "proposed": 0,
            "accepted": 0,
            "rejected": 0,
            "errors": 0,
            "latency_ms": [],
        }

    def warm_up(self) -> float:
        t0 = perf_counter()
        dummy_ctx = {
            "ontology": {"categories": ("groceries",), "accounts": ("checking",), "periods": ("November",)},
            "active_tasks": [],
            "pending_clarification": None,
            "pending_approval": None,
        }
        self.propose("Hi.", dummy_ctx)
        return round((perf_counter() - t0) * 1000.0, 1)

    def _format_prompt(self, text: str, context: dict) -> str:
        msgs = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"State: {_compact_state(context)}\nCaller: {text}"},
        ]
        try:
            return self.tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            return self.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def propose(self, text: str, context: dict) -> dict:
        prompt = self._format_prompt(text, context)
        enc = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(self.device)
        with self.torch.inference_mode():
            out = self.model.generate(
                **enc,
                max_new_tokens=72,
                do_sample=False,
                use_cache=True,
                eos_token_id=self._eos_ids,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        gen = out[0][enc["input_ids"].shape[1] :]
        raw = self.tokenizer.decode(gen, skip_special_tokens=True).strip()
        # Trim any accidental trailing text after first balanced JSON object
        if raw.startswith("{"):
            depth = 0
            for idx, ch in enumerate(raw):
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        raw = raw[: idx + 1]
                        break
        return json.loads(raw)

    def _verify_any(self, proposal: dict, text: str, context: dict) -> tuple[dict, bool, str | None]:
        # Support verified compound multi-read or correction+read in addition to write+read
        if isinstance(proposal, dict) and proposal.get("kind") == "compound":
            raw_actions = proposal.get("actions")
            if isinstance(raw_actions, list) and len(raw_actions) == 2:
                if any(isinstance(s, dict) and s.get("kind") == "write_request" for s in raw_actions):
                    return verify_proposal(proposal, text, context)
                # Verify each read/correct sub-action independently against the transcript & ontology
                verified = []
                shadow = {
                    **context,
                    "active_tasks": [dict(t, slots=dict(t["slots"])) for t in context.get("active_tasks", ())],
                }
                for sub in raw_actions:
                    if not isinstance(sub, dict) or sub.get("kind") not in ("read_spending", "read_balance", "correct", "replace", "clarify"):
                        return {"kind": "abstain", "reason": "verifier_bad_compound_sub"}, False, "bad_compound_sub"
                    # Ground slots strictly in transcript ontology
                    v_sub, ok, note = verify_proposal(sub, text, shadow, _allow_mixed=True)
                    if not ok:
                        return {"kind": "abstain", "reason": f"verifier_compound_{note}"}, False, f"compound_{note}"
                    verified.append(v_sub)
                return {"kind": "compound", "actions": verified}, True, None
        return verify_proposal(proposal, text, context)

    def interpret(self, text: str, context: dict) -> dict:
        t0 = perf_counter()
        try:
            proposal = self.propose(text, context)
            dt_ms = round((perf_counter() - t0) * 1000.0, 1)
            self.stats["proposed"] += 1
            self.stats["latency_ms"].append(dt_ms)
        except Exception:
            self.stats["errors"] += 1
            return {"kind": "abstain", "reason": "slm_error"}

        action, accepted, _note = self._verify_any(proposal, text, context)
        if accepted:
            self.stats["accepted"] += 1
        else:
            self.stats["rejected"] += 1
        return action

    def summary_stats(self) -> dict:
        s = sorted(self.stats["latency_ms"])
        return {
            **{k: v for k, v in self.stats.items() if k != "latency_ms"},
            "latency_ms_p50": s[len(s) // 2] if s else None,
            "latency_ms_p95": s[min(len(s) - 1, int(len(s) * 0.95))] if s else None,
        }


class HybridSLMInterpreter:
    """Rules fast-path (0.3 ms CPU) + Fine-tuned Qwen3-0.6B fallback behind `verify_proposal()`."""

    name = "hybrid-rules-slm"
    FALLBACK_REASONS = frozenset({
        "not_understood",
        "mixed_read_write",
        "unknown_category",
        "transfer_destination_unclear",
        "transfer_source_unclear",
        "correction_without_target",
    })

    def __init__(self, slm: FineTunedSLMInterpreter | None = None, model_dir: str | Path = DEFAULT_MERGED_DIR, device: str = "auto"):
        self.rules = RulesInterpreter()
        self.slm = slm or FineTunedSLMInterpreter(model_dir=model_dir, device=device)
        self.stats = {"total": 0, "rules_fast": 0, "slm_called": 0, "slm_rescued": 0}

    def warm_up(self) -> float:
        return self.slm.warm_up()

    def interpret(self, text: str, context: dict) -> dict:
        self.stats["total"] += 1
        act = self.rules.interpret(text, context)
        if act.get("kind") == "abstain" and act.get("reason") in self.FALLBACK_REASONS:
            self.stats["slm_called"] += 1
            slm_act = self.slm.interpret(text, context)
            if slm_act.get("kind") != "abstain":
                self.stats["slm_rescued"] += 1
                return slm_act
        else:
            self.stats["rules_fast"] += 1
        return act

    def summary_stats(self) -> dict:
        return {**self.stats, "slm": self.slm.summary_stats()}
