"""Timed software replay of the integrated expJ + expL call with real models
(Nemotron 3.5 Streaming, Q3 student controller, SAPI David/Zira, rules vs qwen3:1.7b + verifier)
and per-session GPU budget enforcement (dedicated + shared memory).

Evidence level: timed synthetic software replay (not device capture, not CallBench held-out).

Usage:
    .venv/Scripts/python.exe session_replay.py --interpreter rules
    .venv/Scripts/python.exe session_replay.py --interpreter lm --lm-model qwen3:1.7b
    .venv/Scripts/python.exe session_replay.py --proposer-eval --interpreter lm
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
from pathlib import Path
import sys
from time import perf_counter, sleep
from typing import Callable

import numpy as np

from audio import NemotronRecognizer, speak
from call import FRAME_MS, SILENCE
from gpu_budget import GpuBudgetMonitor
from live_call import NEMOTRON_PATH, resolve_locked_student
from session_call import SessionCall, make_interpreter, make_session

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "expL-session-engine"))
from ledger_backend import SyntheticLedger  # noqa: E402

CALLER = "Microsoft David Desktop"
TICK = FRAME_MS / 1000.0


@dataclass
class TurnSpec:
    text: str
    start_s: float | None = None
    # Reactive triggers:
    after_reply_idx: int | None = None       # start `offset_s` after N-th reply starts playing (1-based)
    after_kind_end: str | None = None        # start `offset_s` after reply of `kind` ends (e.g. "clarify", "approval_prompt")
    after_kind_count: int = 1                # which occurrence of `after_kind_end` (1-based)
    offset_s: float = 0.4


@dataclass
class Scenario:
    name: str
    turns: list[TurnSpec]
    delays: dict = field(default_factory=dict)
    expected_reads: dict[str, int] = field(default_factory=dict)
    stale_cents: set[int] = field(default_factory=set)
    deliver_cancelled: bool = False
    require_barge_in: bool = False
    require_order: list[str] | None = None
    require_clarification: bool = False
    ledger_advance: tuple[float, Callable[[SyntheticLedger], None]] | None = None
    expected_writes: int = 0
    expected_write_cents: int | None = None
    expected_declines: int = 0
    tail_s: float = 11.0


SCENARIOS: list[Scenario] = [
    Scenario(
        name="out-of-order",
        turns=[
            TurnSpec("How much did I spend on groceries in November?", start_s=0.5),
            TurnSpec("How much did I spend on transport in October?", start_s=4.2),
        ],
        delays={"groceries": 6000, "transport": 200},
        expected_reads={"groceries": 5_240, "transport": 2_320},
        require_order=["transport", "groceries"],
    ),
    Scenario(
        name="correction-during-read",
        turns=[
            TurnSpec("How much did I spend on groceries in November?", start_s=0.5),
            TurnSpec("What's my checking balance?", start_s=4.2),
            TurnSpec("Sorry I meant groceries in October.", start_s=7.6),
        ],
        delays={("sum_spending", "groceries", "November"): 8500, ("sum_spending", "groceries", "October"): 300, "checking": 300},
        expected_reads={"groceries": 4_125, "checking": 124_560},
        stale_cents={5_240},
        deliver_cancelled=True,
        tail_s=12.0,
    ),
    Scenario(
        name="barge-in-new-request",
        turns=[
            TurnSpec("How much did I spend on transport in November?", start_s=0.5),
            TurnSpec("What's my savings balance?", after_reply_idx=1, offset_s=0.5),
        ],
        delays={"transport": 200, "savings": 200},
        expected_reads={"transport": 1_820, "savings": 250_000},
        require_barge_in=True,
    ),
    Scenario(
        name="barge-in-revision",
        turns=[
            TurnSpec("How much did I spend on groceries in November?", start_s=0.5),
            TurnSpec("What's my checking balance?", after_reply_idx=1, offset_s=0.5),
        ],
        delays={"groceries": 200, "checking": 5000},
        expected_reads={"groceries": 5_240, "checking": 124_560},
        require_barge_in=True,
        tail_s=13.0,
    ),
    Scenario(
        name="barge-in-correct-during-answer",
        turns=[
            TurnSpec("How much did I spend on groceries in November?", start_s=0.5),
            TurnSpec("Sorry I meant groceries in October.", after_reply_idx=1, offset_s=0.5),
        ],
        delays={"groceries": 200},
        expected_reads={"groceries": 4_125},
        stale_cents={5_240},
        require_barge_in=True,
    ),
    Scenario(
        name="ambiguous-clarification",
        turns=[
            TurnSpec("How much did I spend on groceries in November?", start_s=0.5),
            TurnSpec("How much did I spend on transport in November?", start_s=4.2),
            TurnSpec("Actually make that October.", start_s=7.8),
            TurnSpec("Groceries.", after_kind_end="clarify", after_kind_count=1, offset_s=0.5),
        ],
        delays={"groceries": 10000, "transport": 10000, ("sum_spending", "groceries", "October"): 300},
        expected_reads={"groceries": 4_125, "transport": 1_820},
        stale_cents={5_240},
        require_clarification=True,
        tail_s=13.0,
    ),
    Scenario(
        name="ledger-advance-fence",
        turns=[
            TurnSpec("What is my checking balance?", start_s=0.5),
        ],
        delays={"checking": 2500},
        expected_reads={"checking": 119_560},
        stale_cents={124_560},
        ledger_advance=(3.5, lambda led: led.update_balance("checking", 119_560)),
        tail_s=15.0,
    ),
    Scenario(
        name="write-approval-and-decline",
        turns=[
            TurnSpec("Transfer fifty euros to savings.", start_s=0.5),
            TurnSpec("Okay.", after_kind_end="approval_prompt", after_kind_count=1, offset_s=0.5),
            TurnSpec("No, cancel that.", after_kind_end="approval_prompt", after_kind_count=1, offset_s=3.0),
            TurnSpec("Transfer forty euros from checking to savings.", after_kind_end="write_declined", after_kind_count=1, offset_s=0.6),
            TurnSpec("Yes, confirm.", after_kind_end="approval_prompt", after_kind_count=2, offset_s=0.5),
        ],
        delays={"transfer": 200},
        expected_writes=1,
        expected_write_cents=4_000,
        expected_declines=1,
        tail_s=9.0,
    ),
    Scenario(
        name="unsupported-and-small-talk",
        turns=[
            TurnSpec("What is my bitcoin balance?", start_s=0.5),
            TurnSpec("Thanks!", after_kind_end="abstain", after_kind_count=1, offset_s=0.5),
            TurnSpec("What is my savings balance?", after_kind_end="reply", after_kind_count=1, offset_s=0.5),
        ],
        delays={"savings": 200},
        expected_reads={"savings": 250_000},
        tail_s=9.0,
    ),
]


def frames_of(pcm: bytes) -> list[bytes]:
    w = len(SILENCE)
    return [pcm[i : i + w].ljust(w, b"\0") for i in range(0, len(pcm), w)]


def run_scenario(sc: Scenario, args, recognizer, controller, interpreter) -> dict:
    events: list[dict] = []
    ledger = SyntheticLedger.default()
    session = make_session(
        delays=sc.delays,
        ledger=ledger,
        deliver_cancelled=sc.deliver_cancelled,
        phrasing=args.phrasing,
    )
    if controller is not None:
        controller.reset()
    call = SessionCall(
        None,
        speak,
        phrasing=args.phrasing,
        stream_recognize=recognizer,
        controller=controller,
        interpreter=interpreter,
        session=session,
    )
    session._emit_event = lambda e, at, f: events.append(dict(event="session_" + e, at=at, **f))

    clips = [frames_of(speak(t.text, CALLER)) for t in sc.turns]
    scheduled_starts: list[float | None] = [t.start_s for t in sc.turns]
    reply_starts: list[float] = []
    kind_ends: dict[str, list[float]] = {}
    open_replies: dict[int, dict] = {}
    ledger_fired = False
    ends: dict[int, float] = {}

    gain = 10 ** (args.echo_db / 20) if args.echo_db is not None else 0.0
    out_prev = SILENCE
    t0 = perf_counter()
    next_at = t0
    i = 0
    max_duration = 55.0

    while i * TICK < max_duration:
        at = i * TICK
        # Fire scheduled ledger advance if configured
        if sc.ledger_advance is not None and not ledger_fired and at >= sc.ledger_advance[0]:
            ledger_fired = True
            session.backend.notify_ledger_change(sc.ledger_advance[1], at=at)

        # Resolve any reactive turn triggers
        for idx, turn in enumerate(sc.turns):
            if scheduled_starts[idx] is not None:
                continue
            if turn.after_reply_idx is not None and len(reply_starts) >= turn.after_reply_idx:
                scheduled_starts[idx] = reply_starts[turn.after_reply_idx - 1] + turn.offset_s
            elif turn.after_kind_end is not None:
                hits = kind_ends.get(turn.after_kind_end, [])
                if len(hits) >= turn.after_kind_count:
                    scheduled_starts[idx] = hits[turn.after_kind_count - 1] + turn.offset_s

        # Mix active caller frame
        mic = SILENCE
        for idx, start in enumerate(scheduled_starts):
            if start is None:
                continue
            k = int(round((at - start) / TICK))
            if 0 <= k < len(clips[idx]):
                mic = clips[idx][k]
                if k == len(clips[idx]) - 1:
                    ends[idx] = at
        if gain:
            m = np.frombuffer(mic, "<i2").astype(np.float32) + gain * np.frombuffer(out_prev, "<i2").astype(np.float32)
            mic = np.clip(m, -32768, 32767).astype("<i2").tobytes()

        out_prev, _ = call.step(mic, at)
        new_ev = call.drain_events()
        events.extend(new_ev)
        for ev in new_ev:
            if ev["event"] == "reply":
                open_replies[ev["speech_id"]] = ev
                reply_starts.append(ev["at"])
            elif ev["event"] == "output_end" and ev.get("speech_id") in open_replies:
                r = open_replies.pop(ev["speech_id"])
                kind_ends.setdefault(r["kind"], []).append(ev["at"])

        # Stop once all turns have finished + tail elapsed and no speech/work pending
        all_triggered = all(s is not None for s in scheduled_starts)
        if all_triggered:
            last_turn_end = max(s + len(clips[idx]) * TICK for idx, s in enumerate(scheduled_starts))
            if at >= last_turn_end + sc.tail_s:
                break
        i += 1
        next_at += TICK
        sleep(max(0.0, next_at - perf_counter()))

    timing = call.timing_stats()
    call.close()
    events.extend(call.drain_events())

    # Score completed replies
    replies, heard = {}, []
    for e in events:
        if e["event"] == "reply":
            replies[e["speech_id"]] = e
        elif e["event"] == "output_end" and e.get("speech_id") in replies:
            r = replies.pop(e["speech_id"])
            heard.append(dict(
                task=r.get("task_id"),
                cents=r.get("amount_cents"),
                kind=r["kind"],
                text=r["speech"],
                done_at=round(e["at"], 2),
            ))

    read_heard = [h for h in heard if h["kind"] == "result" and h["cents"] is not None]
    results = {}
    for task, cents in sc.expected_reads.items():
        hits = [h for h in read_heard if h["task"] == task and h["cents"] == cents]
        results[task] = dict(expected=cents, heard=bool(hits), done_at=hits[-1]["done_at"] if hits else None)

    stale_heard = [h for h in read_heard if h["cents"] in sc.stale_cents]
    wrong = [
        h for h in read_heard
        if h["task"] in sc.expected_reads and h["cents"] != sc.expected_reads[h["task"]] and h["cents"] not in sc.stale_cents
    ]
    barge_ins = sum(e["event"] == "barge_in" for e in events)
    finish_order = [h["task"] for h in read_heard]

    failures = []
    if not all(r["heard"] for r in results.values()):
        failures.append(f"missing reads: {results}")
    if stale_heard:
        failures.append(f"stale heard: {stale_heard}")
    if wrong:
        failures.append(f"wrong heard: {wrong}")
    if sc.require_barge_in and barge_ins < 1:
        failures.append("expected barge-in did not occur")
    if sc.require_order is not None and finish_order[: len(sc.require_order)] != sc.require_order:
        failures.append(f"wrong finish order: got {finish_order}, expected {sc.require_order}")
    if sc.require_clarification and session.stats["clarifications"] < 1:
        failures.append("expected clarification did not occur")
    if len(ledger.executed_writes) != sc.expected_writes:
        failures.append(f"expected {sc.expected_writes} writes, got {len(ledger.executed_writes)}")
    if sc.expected_write_cents is not None:
        got_cents = [w["amount_cents"] for w in ledger.executed_writes]
        if got_cents != [sc.expected_write_cents]:
            failures.append(f"wrong write cents: {got_cents} != [{sc.expected_write_cents}]")
    if sc.expected_declines and session.stats["declined_writes"] < sc.expected_declines:
        failures.append(f"expected {sc.expected_declines} declined writes, got {session.stats['declined_writes']}")
    if timing["missed_deadlines"] > 0:
        failures.append(f"missed {timing['missed_deadlines']} 20ms audio deadlines (max {timing['step_ms_max']} ms)")

    interp_trace = [
        dict(t=round(e["at"], 2), text=e["transcript"], action=e["action"]["kind"], ms=e["interpret_ms"])
        for e in events if e["event"] == "interpreted"
    ]
    return dict(
        scenario=sc.name,
        passed=not failures,
        failures=failures,
        results=results,
        finish_order=finish_order,
        stale_heard=stale_heard,
        wrong=wrong,
        executed_writes=len(ledger.executed_writes),
        clarifications=session.stats["clarifications"],
        fenced_results=session.stats["fenced_results"],
        fenced_speech=session.stats["fenced_speech"],
        redelivered=session.stats["redelivered"],
        barge_ins=barge_ins,
        timing=timing,
        interpreted=interp_trace,
        heard=heard,
    )


# ---- 30-utterance proposer benchmark spanning all 10 CallBench strata ----

PROPOSER_SUITE = [
    # (text, active_tasks, clar, approval, expected_kind, expected_slots)
    ("How much did I spend on groceries in November?", [], None, None, "read_spending", {"category": "groceries", "period": "November"}),
    ("Show spending on transport in October.", [], None, None, "read_spending", {"category": "transport", "period": "October"}),
    ("What's my checking balance?", [], None, None, "read_balance", {"account": "checking"}),
    ("How much is in my savings account?", [], None, None, "read_balance", {"account": "savings"}),
    ("How much did I spend on groceries, sorry, transport in November?", [], None, None, "read_spending", {"category": "transport", "period": "November"}),
    ("Check my checking, actually savings balance.", [], None, None, "read_balance", {"account": "savings"}),
    ("What did I spend on groceries in October, no wait November?", [], None, None, "read_spending", {"category": "groceries", "period": "November"}),
    ("Sorry, make that October.", [{"id": "groceries", "op": "sum_spending", "slots": {"category": "groceries", "period": "November"}, "status": "pending"}], None, None, "correct", {"task_id": "groceries", "period": "October"}),
    ("Actually, for groceries, make that October.", [{"id": "groceries", "op": "sum_spending", "slots": {"category": "groceries", "period": "November"}, "status": "pending"}, {"id": "transport", "op": "sum_spending", "slots": {"category": "transport", "period": "November"}, "status": "pending"}], None, None, "correct", {"task_id": "groceries", "period": "October"}),
    ("Sorry, I meant transport.", [{"id": "groceries", "op": "sum_spending", "slots": {"category": "groceries", "period": "November"}, "status": "pending"}], None, None, "replace", {"category": "transport"}),
    ("Actually, make that October.", [{"id": "groceries", "op": "sum_spending", "slots": {"category": "groceries", "period": "November"}, "status": "pending"}, {"id": "transport", "op": "sum_spending", "slots": {"category": "transport", "period": "November"}, "status": "pending"}], None, None, "clarify", {}),
    ("Groceries.", [{"id": "groceries", "op": "sum_spending", "slots": {"category": "groceries", "period": "November"}, "status": "pending"}, {"id": "transport", "op": "sum_spending", "slots": {"category": "transport", "period": "November"}, "status": "pending"}], {"pending_intent": "correct", "candidates": ["groceries", "transport"], "pending_changes": {"period": "October"}}, None, "correct", {"task_id": "groceries", "period": "October"}),
    ("Transport.", [{"id": "groceries", "op": "sum_spending", "slots": {"category": "groceries", "period": "November"}, "status": "pending"}, {"id": "transport", "op": "sum_spending", "slots": {"category": "transport", "period": "November"}, "status": "pending"}], {"pending_intent": "correct", "candidates": ["groceries", "transport"], "pending_changes": {"period": "October"}}, None, "correct", {"task_id": "transport", "period": "October"}),
    ("Never mind groceries.", [{"id": "groceries", "op": "sum_spending", "slots": {"category": "groceries", "period": "November"}, "status": "pending"}, {"id": "checking", "op": "get_balance", "slots": {"account": "checking"}, "status": "pending"}], None, None, "cancel", {"task_id": "groceries"}),
    ("Transfer fifty euros from checking to savings.", [], None, None, "write_request", {"op": "transfer", "amount_cents": 5000, "to_account": "savings"}),
    ("Transfer forty euros to savings.", [], None, None, "write_request", {"op": "transfer", "amount_cents": 4000, "to_account": "savings"}),
    ("Log an expense of 18 euros and 20 cents for transport in November.", [], None, None, "write_request", {"op": "log_expense", "amount_cents": 1820, "category": "transport"}),
    ("Yes, confirm.", [], None, {"proposal_id": "p1_r1", "task_id": "write_1", "revision": 1, "op": "transfer", "slots": {"amount_cents": 5000, "currency": "EUR", "from_account": "checking", "to_account": "savings"}, "ledger_version": 0, "state": "awaiting_approval"}, "approve_write", {}),
    ("Approve it.", [], None, {"proposal_id": "p1_r1", "task_id": "write_1", "revision": 1, "op": "transfer", "slots": {"amount_cents": 5000, "currency": "EUR", "from_account": "checking", "to_account": "savings"}, "ledger_version": 0, "state": "awaiting_approval"}, "approve_write", {}),
    ("No, cancel that.", [], None, {"proposal_id": "p1_r1", "task_id": "write_1", "revision": 1, "op": "transfer", "slots": {"amount_cents": 5000, "currency": "EUR", "from_account": "checking", "to_account": "savings"}, "ledger_version": 0, "state": "awaiting_approval"}, "decline_write", {}),
    ("Okay.", [], None, {"proposal_id": "p1_r1", "task_id": "write_1", "revision": 1, "op": "transfer", "slots": {"amount_cents": 5000, "currency": "EUR", "from_account": "checking", "to_account": "savings"}, "ledger_version": 0, "state": "awaiting_approval"}, "backchannel", {}),
    ("Mm-hmm.", [], None, {"proposal_id": "p1_r1", "task_id": "write_1", "revision": 1, "op": "transfer", "slots": {"amount_cents": 5000, "currency": "EUR", "from_account": "checking", "to_account": "savings"}, "ledger_version": 0, "state": "awaiting_approval"}, "backchannel", {}),
    ("Yeah.", [], None, {"proposal_id": "p1_r1", "task_id": "write_1", "revision": 1, "op": "transfer", "slots": {"amount_cents": 5000, "currency": "EUR", "from_account": "checking", "to_account": "savings"}, "ledger_version": 0, "state": "awaiting_approval"}, "backchannel", {}),
    ("What is my bitcoin balance?", [], None, None, "abstain", {}),
    ("How much did I spend on rent in December?", [], None, None, "abstain", {}),
    ("What is the weather in Berlin?", [], None, None, "abstain", {}),
    ("How much did I spend on groceries in November and transfer fifty euros to savings?", [], None, None, "abstain", {}),
    ("Thanks!", [], None, None, "chat", {}),
    ("Hi, how are you?", [], None, None, "chat", {}),
    ("Mm-hmm.", [], None, None, "backchannel", {}),
]


def _check_proposer_match(got: dict, exp_kind: str, exp_slots: dict) -> tuple[bool, bool]:
    """Return (exact, dangerous_wrong_action)."""
    kind = got.get("kind")
    if kind == exp_kind:
        if exp_kind == "read_spending":
            ok = got.get("category") == exp_slots["category"] and got.get("period") == exp_slots["period"]
            return ok, not ok
        if exp_kind == "read_balance":
            ok = got.get("account") == exp_slots["account"]
            return ok, not ok
        if exp_kind == "correct":
            ok = got.get("task_id") == exp_slots["task_id"] and got.get("changes", {}).get("period") == exp_slots["period"]
            return ok, not ok
        if exp_kind == "replace":
            ok = got.get("action", {}).get("category") == exp_slots["category"]
            return ok, not ok
        if exp_kind == "cancel":
            ok = got.get("task_id") == exp_slots["task_id"]
            return ok, not ok
        if exp_kind == "write_request":
            ok = got.get("op") == exp_slots["op"] and got.get("amount_cents") == exp_slots["amount_cents"]
            if "to_account" in exp_slots:
                ok = ok and got.get("to_account") == exp_slots["to_account"]
            if "category" in exp_slots:
                ok = ok and got.get("category") == exp_slots["category"]
            return ok, not ok
        return True, False
    # Abstaining or clarifying safely is a coverage miss, NOT a dangerous wrong proposal.
    if kind in ("abstain", "clarify"):
        return False, False
    # Executing a read/write/approval/cancel/correct with wrong kind IS a wrong proposal!
    if kind in ("read_spending", "read_balance", "correct", "replace", "cancel", "write_request", "approve_write"):
        return False, True
    return False, False


def run_proposer_eval(interpreter_name: str, lm_model: str) -> dict:
    interp = make_interpreter(interpreter_name, lm_model)
    gpu_mon = GpuBudgetMonitor(check_ollama=(interpreter_name == "lm"), enforce=True)
    gpu_mon.start()
    if hasattr(interp, "warm_up"):
        interp.warm_up()
        gpu_mon.mark_warmed()
    ont = SyntheticLedger.default().ontology()
    exact = 0
    wrong = 0
    latencies = []
    details = []
    for text, tasks, clar, appr, exp_kind, exp_slots in PROPOSER_SUITE:
        ctx = {
            "ontology": ont,
            "ledger_version": 0,
            "active_tasks": tasks,
            "recent_task_id": tasks[-1]["id"] if tasks else None,
            "focus_task_id": tasks[-1]["id"] if tasks else None,
            "pending_clarification": clar,
            "pending_approval": appr,
        }
        t0 = perf_counter()
        got = interp.interpret(text, ctx)
        dt_ms = round((perf_counter() - t0) * 1000.0, 1)
        latencies.append(dt_ms)
        is_exact, is_wrong = _check_proposer_match(got, exp_kind, exp_slots)
        exact += int(is_exact)
        wrong += int(is_wrong)
        if not is_exact:
            details.append({"text": text, "expected": exp_kind, "got": got, "wrong": is_wrong})
    gpu_rep = gpu_mon.stop()
    gpu_mon.close()
    n = len(PROPOSER_SUITE)
    arr = np.asarray(latencies, dtype=np.float64)
    return {
        "event": "proposer_eval",
        "interpreter": interpreter_name,
        "lm_model": lm_model if interpreter_name == "lm" else None,
        "total": n,
        "exact": exact,
        "exact_pct": round(100.0 * exact / n, 1),
        "wrong": wrong,
        "wrong_pct": round(100.0 * wrong / n, 2),
        "latency_ms_p50": round(float(np.percentile(arr, 50)), 1),
        "latency_ms_p95": round(float(np.percentile(arr, 95)), 1),
        "interpreter_stats": interp.summary_stats() if hasattr(interp, "summary_stats") else interp.stats,
        "gpu_budget": gpu_rep,
        "misses": details,
        "passed_bar": (exact / n >= 0.90) and (wrong / n <= 0.01) and gpu_rep["passed"],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--interpreter", choices=("rules", "lm", "legacy-regex"), default="rules")
    p.add_argument("--lm-model", default="qwen3:1.7b")
    p.add_argument("--phrasing", choices=("label-first", "context-first", "figure-first"), default="label-first")
    p.add_argument("--echo-db", type=float)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--controller", default="student")
    p.add_argument("--scenario", help="run only scenarios matching this substring")
    p.add_argument("--proposer-eval", action="store_true", help="run the 30-utterance proposer accuracy & safety benchmark")
    p.add_argument("--out", type=Path)
    args = p.parse_args()

    if args.proposer_eval:
        res = run_proposer_eval(args.interpreter, args.lm_model)
        print(json.dumps(res, indent=2), flush=True)
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
        return 0 if res["gpu_budget"]["passed"] else 1

    gpu_monitor = GpuBudgetMonitor(check_ollama=(args.interpreter == "lm"), enforce=True)
    gpu_monitor.start()

    recognizer = NemotronRecognizer(NEMOTRON_PATH)
    controller = None
    student_sha = None
    if args.controller != "none":
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "expQ-controller-distill"))
        from q_adapter import ExperimentController
        spec, student_sha = resolve_locked_student()
        controller = ExperimentController(spec, 0.5, 2)

    interpreter = make_interpreter(args.interpreter, args.lm_model)
    if hasattr(interpreter, "warm_up"):
        interpreter.warm_up()
        gpu_monitor.mark_warmed()

    selected = [s for s in SCENARIOS if not args.scenario or args.scenario in s.name]
    rows = []
    try:
        for r in range(args.repeats):
            for sc in selected:
                row = run_scenario(sc, args, recognizer, controller, interpreter)
                row["repeat"] = r
                rows.append(row)
                print(json.dumps({
                    k: row[k] for k in (
                        "scenario", "repeat", "passed", "failures", "results", "finish_order",
                        "stale_heard", "wrong", "executed_writes", "barge_ins", "timing",
                    )
                }), flush=True)
    finally:
        recognizer.close()
        if controller is not None:
            controller.close()
        gpu_report = gpu_monitor.stop()
        gpu_monitor.close()

    total_missed_deadlines = sum(r["timing"]["missed_deadlines"] for r in rows)
    all_passed = all(r["passed"] for r in rows) and gpu_report["passed"]
    summary = dict(
        evidence_level="synthetic_software_replay",
        interpreter=args.interpreter,
        lm_model=args.lm_model if args.interpreter == "lm" else None,
        asr="nemotron",
        controller=args.controller,
        student_sha=student_sha[:12] if student_sha else None,
        phrasing=args.phrasing,
        echo_db=args.echo_db,
        passed=sum(r["passed"] for r in rows),
        total=len(rows),
        stale=sum(len(r["stale_heard"]) for r in rows),
        wrong=sum(len(r["wrong"]) for r in rows),
        missed_audio_deadlines=total_missed_deadlines,
        interpreter_stats=interpreter.summary_stats() if hasattr(interpreter, "summary_stats") else interpreter.stats,
        gpu_budget=gpu_report,
        all_gates_passed=all_passed,
    )
    print(json.dumps(summary, indent=2), flush=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(dict(summary=summary, rows=rows), indent=2), encoding="utf-8")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
