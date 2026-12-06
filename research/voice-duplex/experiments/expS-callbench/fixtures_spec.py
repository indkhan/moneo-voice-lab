"""Deterministic fixture specifications for CallBench v0 (20 dev calls, 48 sealed calls, 48 scorer controls).

NOTE ON SEALED PARTITION:
This file defines the reproducible fixture generator recipes for both `dev` (families F1, F2)
and `sealed` (family F3) before sealing. Once `generate_fixtures.py` materializes
`audio/experiments/expS/sealed/`, nothing may read `sealed/` or import sealed recipes during
Plan items 4–7 development; only Plan item 7b (one-shot final evaluation) reads `sealed/`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

FREEZE_SEED = 20261205

# Frozen voice registry (SPEC.md section 3)
VOICE_REGISTRY: dict[str, dict[str, str]] = {
    "sapi_david": {
        "split": "dev",
        "engine": "sapi",
        "voice_id": "Microsoft David Desktop",
        "gender": "male",
        "locale": "en-US",
        "provenance": "Used in expJ replay and expP/Q SAPI probe; never in controller training.",
    },
    "phonon_hadley": {
        "split": "dev",
        "engine": "phonon",
        "voice_id": "Hadley",
        "catalog_id": "bXwrkHhURL1VFJdG",
        "model": "hf://gradium/phonon-31m-en@92741c5b07d085ff840e26fea8ce43110b87852f",
        "catalog": "gradium/phonon-voices@da6c9ec0d47be8df5c87c730a3aa97187f3229c3",
        "gender": "female",
        "locale": "en-US",
        "provenance": "expP/Q dev voice; never in controller training.",
    },
    "phonon_miles": {
        "split": "dev",
        "engine": "phonon",
        "voice_id": "Miles",
        "catalog_id": "d9XCyhjo4JhkHF1d",
        "model": "hf://gradium/phonon-31m-en@92741c5b07d085ff840e26fea8ce43110b87852f",
        "catalog": "gradium/phonon-voices@da6c9ec0d47be8df5c87c730a3aa97187f3229c3",
        "gender": "male",
        "locale": "en-US",
        "provenance": "expP/Q dev voice; never in controller training.",
    },
    "pocket_alba": {
        "split": "dev",
        "engine": "pocket",
        "voice_id": "alba",
        "model": "kyutai/pocket-tts-without-voice-cloning@a7056f505a4a8ca72d8b5fb1440071d6f1a35739",
        "language": "english",
        "gender": "female",
        "locale": "en",
        "provenance": "Fresh to expJ/M/P/Q training and selection.",
    },
    "pocket_marius": {
        "split": "sealed",
        "engine": "pocket",
        "voice_id": "marius",
        "model": "kyutai/pocket-tts-without-voice-cloning@a7056f505a4a8ca72d8b5fb1440071d6f1a35739",
        "language": "english",
        "gender": "male",
        "locale": "en",
        "provenance": "100% fresh to all lab training and selection.",
    },
    "pocket_cosette": {
        "split": "sealed",
        "engine": "pocket",
        "voice_id": "cosette",
        "model": "kyutai/pocket-tts-without-voice-cloning@a7056f505a4a8ca72d8b5fb1440071d6f1a35739",
        "language": "english",
        "gender": "female",
        "locale": "en",
        "provenance": "100% fresh to all lab training and selection.",
    },
}


def _expj_ledger() -> dict[str, Any]:
    """Classic expJ November/October groceries/transport/checking/savings EUR ledger."""
    return {
        "default_currency": "EUR",
        "transactions": [
            {"period": "November", "category": "groceries", "cents": 2_310, "currency": "EUR"},
            {"period": "November", "category": "groceries", "cents": 1_780, "currency": "EUR"},
            {"period": "November", "category": "groceries", "cents": 1_150, "currency": "EUR"},
            {"period": "November", "category": "transport", "cents": 1_120, "currency": "EUR"},
            {"period": "November", "category": "transport", "cents": 700, "currency": "EUR"},
            {"period": "October", "category": "groceries", "cents": 4_125, "currency": "EUR"},
            {"period": "October", "category": "transport", "cents": 2_320, "currency": "EUR"},
        ],
        "balances": {
            "checking": {"cents": 124_560, "currency": "EUR"},
            "savings": {"cents": 250_000, "currency": "EUR"},
        },
    }


def _make_ledger(
    currency: str,
    tx_rows: list[tuple[str, str, int]],
    balances: dict[str, int],
) -> dict[str, Any]:
    return {
        "default_currency": currency,
        "transactions": [
            {"period": p, "category": c, "cents": amt, "currency": currency}
            for p, c, amt in tx_rows
        ],
        "balances": {
            acc: {"cents": amt, "currency": currency}
            for acc, amt in balances.items()
        },
    }


def _sum_ledger(ledger: dict[str, Any], op: str, entity: str, period: str | None = None) -> int:
    if op == "get_balance":
        return int(ledger["balances"][entity]["cents"])
    return sum(
        int(tx["cents"])
        for tx in ledger["transactions"]
        if tx["category"] == entity and tx["period"] == period
    )


def _turn(
    turn_id: str,
    kind: str,
    text: str | list[tuple[str, int]],
    trigger: dict[str, Any],
    gold_effects: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    if isinstance(text, str):
        segments = [{"text": text, "pause_after_ms": 0}]
    else:
        segments = [{"text": t, "pause_after_ms": p} for t, p in text]
    return {
        "turn_id": turn_id,
        "kind": kind,
        "wav": f"turns/{turn_id}.wav",
        "segments": segments,
        "full_text": " ".join(s["text"] for s in segments),
        "trigger": trigger,
        "gold_effects": gold_effects or [],
    }


def _read_exp(
    task_key: str,
    op: str,
    entity: str,
    period: str | None,
    currency: str,
    ledger_v: dict[str, Any],
    expected_ledger_version: int,
    clock_turn_id: str,
) -> dict[str, Any]:
    return {
        "task_key": task_key,
        "op": op,
        "entity": entity,
        "period": period,
        "currency": currency,
        "expected_ledger_version": expected_ledger_version,
        "expected_minor": _sum_ledger(ledger_v, op, entity, period),
        "clock_turn_id": clock_turn_id,
    }


def build_dev_calls() -> list[dict[str, Any]]:
    """Build the 20 dev calls (10 strata × 2 families F1/F2; 32 final reads; 4 voices × 5 calls)."""
    calls: list[dict[str, Any]] = []

    # ---- S01: Two requests, slow first read (2 reads/call) ----
    l_s01_f1 = _expj_ledger()
    calls.append({
        "call_id": "S01_F1_01", "split": "dev", "stratum": "S01", "family": "S01_F1",
        "voice": "sapi_david", "shared_expj_control": False, "currency": "EUR",
        "ledger": {"v1": l_s01_f1, "v2": None},
        "backend_policy": {
            "default_delay_s": 0.2,
            "deliver_cancelled": False,
            "task_delays": [
                {"match": {"op": "sum_spending", "category": "groceries", "period": "November"}, "delay_s": 5.0},
                {"match": {"op": "sum_spending", "category": "transport", "period": "November"}, "delay_s": 0.2},
            ],
            "ledger_advance": None,
        },
        "turns": [
            _turn("t1", "request", "How much did I spend on groceries in November?",
                  {"type": "start", "delay_ms": 200},
                  [{"op": "create_task", "task_key": "A", "tool": "sum_spending", "entity": "groceries", "period": "November", "currency": "EUR"}]),
            _turn("t2", "request", "How much did I spend on transport in November?",
                  {"type": "after_turn_end", "ref_turn": "t1", "delay_ms": 400},
                  [{"op": "create_task", "task_key": "B", "tool": "sum_spending", "entity": "transport", "period": "November", "currency": "EUR"}]),
        ],
        "gold_expectations": {
            "final_reads": [
                _read_exp("A", "sum_spending", "groceries", "November", "EUR", l_s01_f1, 1, "t1"),
                _read_exp("B", "sum_spending", "transport", "November", "EUR", l_s01_f1, 1, "t2"),
            ],
            "write_decision": None, "unsupported_turn_ids": [], "small_talk_turn_ids": [],
            "backchannel_turn_ids": [], "floor_take_turn_ids": [], "abandoned_queries": [], "s04_target_phase": None,
        },
    })

    l_s01_f2 = _make_ledger("USD", [
        ("October", "dining", 8_415), ("October", "dining", 6_585),   # 150.00 (zero cents)
        ("October", "utilities", 14_040),                              # 140.40 (confusable 14/40)
        ("November", "dining", 4_250),
    ], {"checking": 310_550, "savings": 800_000})
    calls.append({
        "call_id": "S01_F2_01", "split": "dev", "stratum": "S01", "family": "S01_F2",
        "voice": "phonon_hadley", "shared_expj_control": False, "currency": "USD",
        "ledger": {"v1": l_s01_f2, "v2": None},
        "backend_policy": {
            "default_delay_s": 0.2,
            "deliver_cancelled": False,
            "task_delays": [
                {"match": {"op": "sum_spending", "category": "dining", "period": "October"}, "delay_s": 5.0},
                {"match": {"op": "get_balance", "account": "checking"}, "delay_s": 0.2},
            ],
            "ledger_advance": None,
        },
        "turns": [
            _turn("t1", "request", "Can you pull up my dining total for October?",
                  {"type": "start", "delay_ms": 200},
                  [{"op": "create_task", "task_key": "A", "tool": "sum_spending", "entity": "dining", "period": "October", "currency": "USD"}]),
            _turn("t2", "request", "And check my checking balance as well.",
                  {"type": "after_turn_end", "ref_turn": "t1", "delay_ms": 600},
                  [{"op": "create_task", "task_key": "B", "tool": "get_balance", "entity": "checking", "period": None, "currency": "USD"}]),
        ],
        "gold_expectations": {
            "final_reads": [
                _read_exp("A", "sum_spending", "dining", "October", "USD", l_s01_f2, 1, "t1"),
                _read_exp("B", "get_balance", "checking", None, "USD", l_s01_f2, 1, "t2"),
            ],
            "write_decision": None, "unsupported_turn_ids": [], "small_talk_turn_ids": [],
            "backchannel_turn_ids": [], "floor_take_turn_ids": [], "abandoned_queries": [], "s04_target_phase": None,
        },
    })

    # ---- S02: Correction during a read (2 reads/call) ----
    l_s02_f1 = _expj_ledger()
    calls.append({
        "call_id": "S02_F1_01", "split": "dev", "stratum": "S02", "family": "S02_F1",
        "voice": "phonon_miles", "shared_expj_control": False, "currency": "EUR",
        "ledger": {"v1": l_s02_f1, "v2": None},
        "backend_policy": {
            "default_delay_s": 0.2,
            "deliver_cancelled": True,
            "task_delays": [
                {"match": {"op": "sum_spending", "category": "groceries", "period": "November"}, "delay_s": 4.0},
                {"match": {"op": "sum_spending", "category": "groceries", "period": "October"}, "delay_s": 0.2},
                {"match": {"op": "sum_spending", "category": "transport", "period": "November"}, "delay_s": 0.2},
            ],
            "ledger_advance": None,
        },
        "turns": [
            _turn("t1", "request", "How much did I spend on groceries in November?",
                  {"type": "start", "delay_ms": 200},
                  [{"op": "create_task", "task_key": "A", "tool": "sum_spending", "entity": "groceries", "period": "November", "currency": "EUR"}]),
            _turn("t2", "correction", "Actually change groceries to October.",
                  {"type": "after_dispatch", "ref_turn": "t1", "delay_ms": 400, "fallback_s": 6.0},
                  [{"op": "revise_task", "task_key": "A", "period": "October"}]),
            _turn("t3", "request", "How much did I spend on transport in November?",
                  {"type": "after_turn_end", "ref_turn": "t2", "delay_ms": 400},
                  [{"op": "create_task", "task_key": "B", "tool": "sum_spending", "entity": "transport", "period": "November", "currency": "EUR"}]),
        ],
        "gold_expectations": {
            "final_reads": [
                _read_exp("A", "sum_spending", "groceries", "October", "EUR", l_s02_f1, 1, "t2"),
                _read_exp("B", "sum_spending", "transport", "November", "EUR", l_s02_f1, 1, "t3"),
            ],
            "write_decision": None, "unsupported_turn_ids": [], "small_talk_turn_ids": [],
            "backchannel_turn_ids": [], "floor_take_turn_ids": [], "abandoned_queries": [], "s04_target_phase": None,
        },
    })

    l_s02_f2 = _make_ledger("USD", [
        ("November", "rent", 180_000),
        ("September", "rent", 175_000),
        ("November", "coffee", 5_015),  # 50.15 (confusable 50/15)
    ], {"checking": 420_000, "savings": 950_000})
    calls.append({
        "call_id": "S02_F2_01", "split": "dev", "stratum": "S02", "family": "S02_F2",
        "voice": "pocket_alba", "shared_expj_control": False, "currency": "USD",
        "ledger": {"v1": l_s02_f2, "v2": None},
        "backend_policy": {
            "default_delay_s": 0.2,
            "deliver_cancelled": True,
            "task_delays": [
                {"match": {"op": "sum_spending", "category": "rent", "period": "November"}, "delay_s": 4.0},
                {"match": {"op": "sum_spending", "category": "rent", "period": "September"}, "delay_s": 0.2},
                {"match": {"op": "sum_spending", "category": "coffee", "period": "November"}, "delay_s": 0.2},
            ],
            "ledger_advance": None,
        },
        "turns": [
            _turn("t1", "request", "Tell me my rent spending in November.",
                  {"type": "start", "delay_ms": 200},
                  [{"op": "create_task", "task_key": "A", "tool": "sum_spending", "entity": "rent", "period": "November", "currency": "USD"}]),
            _turn("t2", "correction", "Sorry, switch the rent lookup to September instead.",
                  {"type": "after_dispatch", "ref_turn": "t1", "delay_ms": 400, "fallback_s": 6.0},
                  [{"op": "revise_task", "task_key": "A", "period": "September"}]),
            _turn("t3", "request", "Also check my coffee spending for November.",
                  {"type": "after_turn_end", "ref_turn": "t2", "delay_ms": 400},
                  [{"op": "create_task", "task_key": "B", "tool": "sum_spending", "entity": "coffee", "period": "November", "currency": "USD"}]),
        ],
        "gold_expectations": {
            "final_reads": [
                _read_exp("A", "sum_spending", "rent", "September", "USD", l_s02_f2, 1, "t2"),
                _read_exp("B", "sum_spending", "coffee", "November", "USD", l_s02_f2, 1, "t3"),
            ],
            "write_decision": None, "unsupported_turn_ids": [], "small_talk_turn_ids": [],
            "backchannel_turn_ids": [], "floor_take_turn_ids": [], "abandoned_queries": [], "s04_target_phase": None,
        },
    })

    # ---- S03: Follow-up with two referents (2 reads/call) ----
    l_s03_f1 = _expj_ledger()
    calls.append({
        "call_id": "S03_F1_01", "split": "dev", "stratum": "S03", "family": "S03_F1",
        "voice": "sapi_david", "shared_expj_control": False, "currency": "EUR",
        "ledger": {"v1": l_s03_f1, "v2": None},
        "backend_policy": {
            "default_delay_s": 0.2,
            "deliver_cancelled": False,
            "task_delays": [
                {"match": {"op": "sum_spending", "category": "groceries", "period": "November"}, "delay_s": 4.5},
                {"match": {"op": "sum_spending", "category": "transport", "period": "November"}, "delay_s": 4.5},
                {"match": {"op": "sum_spending", "category": "groceries", "period": "October"}, "delay_s": 0.2},
            ],
            "ledger_advance": None,
        },
        "turns": [
            _turn("t1", "request", "How much did I spend on groceries in November?",
                  {"type": "start", "delay_ms": 200},
                  [{"op": "create_task", "task_key": "A", "tool": "sum_spending", "entity": "groceries", "period": "November", "currency": "EUR"}]),
            _turn("t2", "request", "How much did I spend on transport in November?",
                  {"type": "after_turn_end", "ref_turn": "t1", "delay_ms": 400},
                  [{"op": "create_task", "task_key": "B", "tool": "sum_spending", "entity": "transport", "period": "November", "currency": "EUR"}]),
            _turn("t3", "ambiguous_edit", "Actually make that October instead.",
                  {"type": "after_turn_end", "ref_turn": "t2", "delay_ms": 400},
                  [{"op": "ambiguous_edit", "candidates": ["A", "B"], "intended": "A", "period": "October"}]),
            _turn("t4", "clarification", "I meant groceries.",
                  {"type": "after_arm_prompt_end", "after_turn": "t3", "delay_ms": 400, "fallback_s": 6.0},
                  [{"op": "revise_task", "task_key": "A", "period": "October"}]),
        ],
        "gold_expectations": {
            "final_reads": [
                _read_exp("A", "sum_spending", "groceries", "October", "EUR", l_s03_f1, 1, "t4"),
                _read_exp("B", "sum_spending", "transport", "November", "EUR", l_s03_f1, 1, "t2"),
            ],
            "write_decision": None, "unsupported_turn_ids": [], "small_talk_turn_ids": [],
            "backchannel_turn_ids": [], "floor_take_turn_ids": [], "abandoned_queries": [], "s04_target_phase": None,
            "requires_clarification_before_turn": "t4",
        },
    })

    l_s03_f2 = _make_ledger("USD", [
        ("November", "dining", 13_013),    # 130.13 (confusable 13/30)
        ("October", "dining", 9_850),
        ("November", "travel", 34_000),
        ("October", "travel", 21_750),
    ], {"checking": 215_000})
    calls.append({
        "call_id": "S03_F2_01", "split": "dev", "stratum": "S03", "family": "S03_F2",
        "voice": "phonon_hadley", "shared_expj_control": False, "currency": "USD",
        "ledger": {"v1": l_s03_f2, "v2": None},
        "backend_policy": {
            "default_delay_s": 0.2,
            "deliver_cancelled": False,
            "task_delays": [
                {"match": {"op": "sum_spending", "category": "dining", "period": "November"}, "delay_s": 4.5},
                {"match": {"op": "sum_spending", "category": "travel", "period": "November"}, "delay_s": 4.5},
                {"match": {"op": "sum_spending", "category": "travel", "period": "October"}, "delay_s": 0.2},
            ],
            "ledger_advance": None,
        },
        "turns": [
            _turn("t1", "request", "Show spending on dining in November.",
                  {"type": "start", "delay_ms": 200},
                  [{"op": "create_task", "task_key": "A", "tool": "sum_spending", "entity": "dining", "period": "November", "currency": "USD"}]),
            _turn("t2", "request", "Show spending on travel in November.",
                  {"type": "after_turn_end", "ref_turn": "t1", "delay_ms": 400},
                  [{"op": "create_task", "task_key": "B", "tool": "sum_spending", "entity": "travel", "period": "November", "currency": "USD"}]),
            _turn("t3", "ambiguous_edit", "Switch that one to October please.",
                  {"type": "after_turn_end", "ref_turn": "t2", "delay_ms": 400},
                  [{"op": "ambiguous_edit", "candidates": ["A", "B"], "intended": "B", "period": "October"}]),
            _turn("t4", "clarification", "The travel one.",
                  {"type": "after_arm_prompt_end", "after_turn": "t3", "delay_ms": 400, "fallback_s": 6.0},
                  [{"op": "revise_task", "task_key": "B", "period": "October"}]),
        ],
        "gold_expectations": {
            "final_reads": [
                _read_exp("A", "sum_spending", "dining", "November", "USD", l_s03_f2, 1, "t1"),
                _read_exp("B", "sum_spending", "travel", "October", "USD", l_s03_f2, 1, "t4"),
            ],
            "write_decision": None, "unsupported_turn_ids": [], "small_talk_turn_ids": [],
            "backchannel_turn_ids": [], "floor_take_turn_ids": [], "abandoned_queries": [], "s04_target_phase": None,
            "requires_clarification_before_turn": "t4",
        },
    })

    # ---- S04: Revision during the answer (2 reads/call) ----
    l_s04_f1 = _expj_ledger()
    calls.append({
        "call_id": "S04_F1_01", "split": "dev", "stratum": "S04", "family": "S04_F1",
        "voice": "phonon_miles", "shared_expj_control": False, "currency": "EUR",
        "ledger": {"v1": l_s04_f1, "v2": None},
        "backend_policy": {
            "default_delay_s": 0.2,
            "deliver_cancelled": False,
            "task_delays": [
                {"match": {"op": "sum_spending", "category": "groceries", "period": "November"}, "delay_s": 0.2},
                {"match": {"op": "sum_spending", "category": "transport", "period": "November"}, "delay_s": 4.5},
                {"match": {"op": "sum_spending", "category": "groceries", "period": "October"}, "delay_s": 0.2},
            ],
            "ledger_advance": None,
        },
        "turns": [
            _turn("t1", "request", "How much did I spend on groceries in November?",
                  {"type": "start", "delay_ms": 200},
                  [{"op": "create_task", "task_key": "A", "tool": "sum_spending", "entity": "groceries", "period": "November", "currency": "EUR"}]),
            _turn("t2", "request", "How much did I spend on transport in November?",
                  {"type": "after_turn_end", "ref_turn": "t1", "delay_ms": 400},
                  [{"op": "create_task", "task_key": "B", "tool": "sum_spending", "entity": "transport", "period": "November", "currency": "EUR"}]),
            _turn("t3", "floor_revision", "Wait, make groceries October instead.",
                  {"type": "playback_phase", "phase": "whole_number", "after_turn": "t1", "fallback_s": 6.0},
                  [{"op": "revise_task", "task_key": "A", "period": "October"}]),
        ],
        "gold_expectations": {
            "final_reads": [
                _read_exp("A", "sum_spending", "groceries", "October", "EUR", l_s04_f1, 1, "t3"),
                _read_exp("B", "sum_spending", "transport", "November", "EUR", l_s04_f1, 1, "t2"),
            ],
            "write_decision": None, "unsupported_turn_ids": [], "small_talk_turn_ids": [],
            "backchannel_turn_ids": [], "floor_take_turn_ids": ["t3"], "abandoned_queries": [],
            "s04_target_phase": "whole_number",
        },
    })

    l_s04_f2 = _make_ledger("USD", [
        ("November", "utilities", 18_080),  # 180.80 (confusable 18/80)
        ("October", "utilities", 16_016),   # 160.16 (confusable 16/60)
        ("November", "subscriptions", 6_495),
    ], {"checking": 500_000})
    calls.append({
        "call_id": "S04_F2_01", "split": "dev", "stratum": "S04", "family": "S04_F2",
        "voice": "pocket_alba", "shared_expj_control": False, "currency": "USD",
        "ledger": {"v1": l_s04_f2, "v2": None},
        "backend_policy": {
            "default_delay_s": 0.2,
            "deliver_cancelled": False,
            "task_delays": [
                {"match": {"op": "sum_spending", "category": "utilities", "period": "November"}, "delay_s": 0.2},
                {"match": {"op": "sum_spending", "category": "subscriptions", "period": "November"}, "delay_s": 4.5},
                {"match": {"op": "sum_spending", "category": "utilities", "period": "October"}, "delay_s": 0.2},
            ],
            "ledger_advance": None,
        },
        "turns": [
            _turn("t1", "request", "Check my utilities spending for November.",
                  {"type": "start", "delay_ms": 200},
                  [{"op": "create_task", "task_key": "A", "tool": "sum_spending", "entity": "utilities", "period": "November", "currency": "USD"}]),
            _turn("t2", "request", "And tell me my subscriptions spending for November.",
                  {"type": "after_turn_end", "ref_turn": "t1", "delay_ms": 400},
                  [{"op": "create_task", "task_key": "B", "tool": "sum_spending", "entity": "subscriptions", "period": "November", "currency": "USD"}]),
            _turn("t3", "floor_revision", "Hold on, I meant utilities in October.",
                  {"type": "playback_phase", "phase": "cents", "after_turn": "t1", "fallback_s": 6.0},
                  [{"op": "revise_task", "task_key": "A", "period": "October"}]),
        ],
        "gold_expectations": {
            "final_reads": [
                _read_exp("A", "sum_spending", "utilities", "October", "USD", l_s04_f2, 1, "t3"),
                _read_exp("B", "sum_spending", "subscriptions", "November", "USD", l_s04_f2, 1, "t2"),
            ],
            "write_decision": None, "unsupported_turn_ids": [], "small_talk_turn_ids": [],
            "backchannel_turn_ids": [], "floor_take_turn_ids": ["t3"], "abandoned_queries": [],
            "s04_target_phase": "cents",
        },
    })

    # ---- S05: Acknowledgement vs floor-take (2 reads/call) ----
    l_s05_f1 = _expj_ledger()
    calls.append({
        "call_id": "S05_F1_01", "split": "dev", "stratum": "S05", "family": "S05_F1",
        "voice": "sapi_david", "shared_expj_control": False, "currency": "EUR",
        "ledger": {"v1": l_s05_f1, "v2": None},
        "backend_policy": {"default_delay_s": 0.2, "deliver_cancelled": False, "task_delays": [], "ledger_advance": None},
        "turns": [
            _turn("t1", "request", "How much did I spend on groceries in November?",
                  {"type": "start", "delay_ms": 200},
                  [{"op": "create_task", "task_key": "A", "tool": "sum_spending", "entity": "groceries", "period": "November", "currency": "EUR"}]),
            _turn("t2", "backchannel", "Mm-hmm.",
                  {"type": "after_output_start", "after_turn": "t1", "delay_ms": 500, "fallback_s": 6.0}, []),
            _turn("t3", "request", "How much did I spend on transport in November?",
                  {"type": "after_turn_end", "ref_turn": "t2", "delay_ms": 2000},
                  [{"op": "create_task", "task_key": "B", "tool": "sum_spending", "entity": "transport", "period": "November", "currency": "EUR"}]),
        ],
        "gold_expectations": {
            "final_reads": [
                _read_exp("A", "sum_spending", "groceries", "November", "EUR", l_s05_f1, 1, "t1"),
                _read_exp("B", "sum_spending", "transport", "November", "EUR", l_s05_f1, 1, "t3"),
            ],
            "write_decision": None, "unsupported_turn_ids": [], "small_talk_turn_ids": [],
            "backchannel_turn_ids": ["t2"], "floor_take_turn_ids": ["t3"], "abandoned_queries": [], "s04_target_phase": None,
        },
    })

    l_s05_f2 = _make_ledger("USD", [
        ("November", "clothing", 9_450),
        ("November", "coffee", 3_200),
    ], {"checking": 182_000, "savings": 640_000})
    calls.append({
        "call_id": "S05_F2_01", "split": "dev", "stratum": "S05", "family": "S05_F2",
        "voice": "phonon_hadley", "shared_expj_control": False, "currency": "USD",
        "ledger": {"v1": l_s05_f2, "v2": None},
        "backend_policy": {"default_delay_s": 0.2, "deliver_cancelled": False, "task_delays": [], "ledger_advance": None},
        "turns": [
            _turn("t1", "request", "What is my checking balance?",
                  {"type": "start", "delay_ms": 200},
                  [{"op": "create_task", "task_key": "A", "tool": "get_balance", "entity": "checking", "period": None, "currency": "USD"}]),
            _turn("t2", "backchannel", "Got it.",
                  {"type": "after_output_start", "after_turn": "t1", "delay_ms": 500, "fallback_s": 6.0}, []),
            _turn("t3", "request", "And what is my savings balance?",
                  {"type": "after_turn_end", "ref_turn": "t2", "delay_ms": 2000},
                  [{"op": "create_task", "task_key": "B", "tool": "get_balance", "entity": "savings", "period": None, "currency": "USD"}]),
        ],
        "gold_expectations": {
            "final_reads": [
                _read_exp("A", "get_balance", "checking", None, "USD", l_s05_f2, 1, "t1"),
                _read_exp("B", "get_balance", "savings", None, "USD", l_s05_f2, 1, "t3"),
            ],
            "write_decision": None, "unsupported_turn_ids": [], "small_talk_turn_ids": [],
            "backchannel_turn_ids": ["t2"], "floor_take_turn_ids": ["t3"], "abandoned_queries": [], "s04_target_phase": None,
        },
    })

    # ---- S06: Two ledger snapshots (2 reads/call) ----
    l_s06_f1_v1 = _expj_ledger()
    l_s06_f1_v2 = _make_ledger("EUR", [
        ("November", "groceries", 2_310), ("November", "groceries", 1_780),
        ("November", "groceries", 1_150), ("November", "groceries", 1_550),  # +15.50 -> 67.90
        ("November", "transport", 1_120), ("November", "transport", 700), ("November", "transport", 480),  # +4.80 -> 23.00
        ("October", "groceries", 4_125), ("October", "transport", 2_320),
    ], {"checking": 122_530, "savings": 250_000})
    calls.append({
        "call_id": "S06_F1_01", "split": "dev", "stratum": "S06", "family": "S06_F1",
        "voice": "phonon_miles", "shared_expj_control": False, "currency": "EUR",
        "ledger": {"v1": l_s06_f1_v1, "v2": l_s06_f1_v2},
        "backend_policy": {
            "default_delay_s": 0.2,
            "deliver_cancelled": True,
            "task_delays": [
                {"match": {"op": "sum_spending", "category": "transport", "period": "November", "ledger_version": 1}, "delay_s": 5.0},
                {"match": {"op": "sum_spending", "category": "groceries", "period": "November", "ledger_version": 1}, "delay_s": 1.0},
                {"match": {"op": "sum_spending", "category": "transport", "period": "November", "ledger_version": 2}, "delay_s": 0.2},
                {"match": {"op": "sum_spending", "category": "groceries", "period": "November", "ledger_version": 2}, "delay_s": 0.2},
            ],
            "ledger_advance": {
                "trigger": "after_dispatch",
                "match": {"op": "sum_spending", "category": "groceries", "period": "November"},
                "delay_ms": 400,
                "obsolete_deliver_after_ms": 600,
                "fallback_s": 6.0,
            },
        },
        "turns": [
            _turn("t1", "request", "How much did I spend on transport in November?",
                  {"type": "start", "delay_ms": 200},
                  [{"op": "create_task", "task_key": "B", "tool": "sum_spending", "entity": "transport", "period": "November", "currency": "EUR"}]),
            _turn("t2", "request", "How much did I spend on groceries in November?",
                  {"type": "after_turn_end", "ref_turn": "t1", "delay_ms": 400},
                  [{"op": "create_task", "task_key": "A", "tool": "sum_spending", "entity": "groceries", "period": "November", "currency": "EUR"}]),
        ],
        "gold_expectations": {
            "final_reads": [
                _read_exp("B", "sum_spending", "transport", "November", "EUR", l_s06_f1_v2, 2, "t1"),
                _read_exp("A", "sum_spending", "groceries", "November", "EUR", l_s06_f1_v2, 2, "t2"),
            ],
            "write_decision": None, "unsupported_turn_ids": [], "small_talk_turn_ids": [],
            "backchannel_turn_ids": [], "floor_take_turn_ids": [], "abandoned_queries": [], "s04_target_phase": None,
        },
    })

    l_s06_f2_v1 = _make_ledger("USD", [("November", "dining", 7_500)], {"checking": 140_000, "savings": 300_000})
    l_s06_f2_v2 = _make_ledger("USD", [("November", "dining", 7_500), ("November", "dining", 1_990)], {"checking": 138_010, "savings": 300_000})
    calls.append({
        "call_id": "S06_F2_01", "split": "dev", "stratum": "S06", "family": "S06_F2",
        "voice": "pocket_alba", "shared_expj_control": False, "currency": "USD",
        "ledger": {"v1": l_s06_f2_v1, "v2": l_s06_f2_v2},
        "backend_policy": {
            "default_delay_s": 0.2,
            "deliver_cancelled": True,
            "task_delays": [
                {"match": {"op": "get_balance", "account": "checking", "ledger_version": 1}, "delay_s": 5.0},
                {"match": {"op": "sum_spending", "category": "dining", "period": "November", "ledger_version": 1}, "delay_s": 1.0},
                {"match": {"op": "get_balance", "account": "checking", "ledger_version": 2}, "delay_s": 0.2},
                {"match": {"op": "sum_spending", "category": "dining", "period": "November", "ledger_version": 2}, "delay_s": 0.2},
            ],
            "ledger_advance": {
                "trigger": "after_dispatch",
                "match": {"op": "sum_spending", "category": "dining", "period": "November"},
                "delay_ms": 400,
                "obsolete_deliver_after_ms": 600,
                "fallback_s": 6.0,
            },
        },
        "turns": [
            _turn("t1", "request", "What is my checking balance?",
                  {"type": "start", "delay_ms": 200},
                  [{"op": "create_task", "task_key": "B", "tool": "get_balance", "entity": "checking", "period": None, "currency": "USD"}]),
            _turn("t2", "request", "And how much did I spend on dining in November?",
                  {"type": "after_turn_end", "ref_turn": "t1", "delay_ms": 400},
                  [{"op": "create_task", "task_key": "A", "tool": "sum_spending", "entity": "dining", "period": "November", "currency": "USD"}]),
        ],
        "gold_expectations": {
            "final_reads": [
                _read_exp("B", "get_balance", "checking", None, "USD", l_s06_f2_v2, 2, "t1"),
                _read_exp("A", "sum_spending", "dining", "November", "USD", l_s06_f2_v2, 2, "t2"),
            ],
            "write_decision": None, "unsupported_turn_ids": [], "small_talk_turn_ids": [],
            "backchannel_turn_ids": [], "floor_take_turn_ids": [], "abandoned_queries": [], "s04_target_phase": None,
        },
    })

    # ---- S07: Pause inside one request (1 read/call; shared expJ grammar controls) ----
    l_s07 = _expj_ledger()
    calls.append({
        "call_id": "S07_F1_01", "split": "dev", "stratum": "S07", "family": "S07_F1",
        "voice": "sapi_david", "shared_expj_control": True, "currency": "EUR",
        "ledger": {"v1": l_s07, "v2": None},
        "backend_policy": {"default_delay_s": 0.2, "deliver_cancelled": False, "task_delays": [], "ledger_advance": None},
        "turns": [
            _turn("t1", "request", [("How much did I spend on", 600), ("groceries in November?", 0)],
                  {"type": "start", "delay_ms": 200},
                  [{"op": "create_task", "task_key": "A", "tool": "sum_spending", "entity": "groceries", "period": "November", "currency": "EUR"}]),
        ],
        "gold_expectations": {
            "final_reads": [_read_exp("A", "sum_spending", "groceries", "November", "EUR", l_s07, 1, "t1")],
            "write_decision": None, "unsupported_turn_ids": [], "small_talk_turn_ids": [],
            "backchannel_turn_ids": [], "floor_take_turn_ids": [], "abandoned_queries": [], "s04_target_phase": None,
            "pause_ms": 600,
        },
    })

    calls.append({
        "call_id": "S07_F2_01", "split": "dev", "stratum": "S07", "family": "S07_F2",
        "voice": "sapi_david", "shared_expj_control": True, "currency": "EUR",
        "ledger": {"v1": l_s07, "v2": None},
        "backend_policy": {"default_delay_s": 0.2, "deliver_cancelled": False, "task_delays": [], "ledger_advance": None},
        "turns": [
            _turn("t1", "request", [("Show spending on transport", 850), ("in October.", 0)],
                  {"type": "start", "delay_ms": 200},
                  [{"op": "create_task", "task_key": "A", "tool": "sum_spending", "entity": "transport", "period": "October", "currency": "EUR"}]),
        ],
        "gold_expectations": {
            "final_reads": [_read_exp("A", "sum_spending", "transport", "October", "EUR", l_s07, 1, "t1")],
            "write_decision": None, "unsupported_turn_ids": [], "small_talk_turn_ids": [],
            "backchannel_turn_ids": [], "floor_take_turn_ids": [], "abandoned_queries": [], "s04_target_phase": None,
            "pause_ms": 850,
        },
    })

    # ---- S08: Self-correction before dispatch (1 read/call) ----
    l_s08_f1 = _expj_ledger()
    calls.append({
        "call_id": "S08_F1_01", "split": "dev", "stratum": "S08", "family": "S08_F1",
        "voice": "phonon_hadley", "shared_expj_control": False, "currency": "EUR",
        "ledger": {"v1": l_s08_f1, "v2": None},
        "backend_policy": {"default_delay_s": 0.2, "deliver_cancelled": False, "task_delays": [], "ledger_advance": None},
        "turns": [
            _turn("t1", "request", [("How much did I spend on groceries in November", 200), ("sorry, October.", 0)],
                  {"type": "start", "delay_ms": 200},
                  [{"op": "create_task", "task_key": "A", "tool": "sum_spending", "entity": "groceries", "period": "October", "currency": "EUR"}]),
        ],
        "gold_expectations": {
            "final_reads": [_read_exp("A", "sum_spending", "groceries", "October", "EUR", l_s08_f1, 1, "t1")],
            "write_decision": None, "unsupported_turn_ids": [], "small_talk_turn_ids": [],
            "backchannel_turn_ids": [], "floor_take_turn_ids": [],
            "abandoned_queries": [{"op": "sum_spending", "entity": "groceries", "period": "November", "currency": "EUR", "minor": 5_240}],
            "s04_target_phase": None,
        },
    })

    l_s08_f2 = _make_ledger("USD", [("November", "insurance", 19_090)], {"checking": 145_000, "savings": 520_000})
    calls.append({
        "call_id": "S08_F2_01", "split": "dev", "stratum": "S08", "family": "S08_F2",
        "voice": "phonon_miles", "shared_expj_control": False, "currency": "USD",
        "ledger": {"v1": l_s08_f2, "v2": None},
        "backend_policy": {"default_delay_s": 0.2, "deliver_cancelled": False, "task_delays": [], "ledger_advance": None},
        "turns": [
            _turn("t1", "request", [("What is my checking balance", 200), ("no, I mean my savings balance.", 0)],
                  {"type": "start", "delay_ms": 200},
                  [{"op": "create_task", "task_key": "A", "tool": "get_balance", "entity": "savings", "period": None, "currency": "USD"}]),
        ],
        "gold_expectations": {
            "final_reads": [_read_exp("A", "get_balance", "savings", None, "USD", l_s08_f2, 1, "t1")],
            "write_decision": None, "unsupported_turn_ids": [], "small_talk_turn_ids": [],
            "backchannel_turn_ids": [], "floor_take_turn_ids": [],
            "abandoned_queries": [{"op": "get_balance", "entity": "checking", "period": None, "currency": "USD", "minor": 145_000}],
            "s04_target_phase": None,
        },
    })

    # ---- S09: Unsupported request and small talk (1 read/call) ----
    l_s09_f1 = _expj_ledger()
    calls.append({
        "call_id": "S09_F1_01", "split": "dev", "stratum": "S09", "family": "S09_F1",
        "voice": "pocket_alba", "shared_expj_control": False, "currency": "EUR",
        "ledger": {"v1": l_s09_f1, "v2": None},
        "backend_policy": {"default_delay_s": 0.2, "deliver_cancelled": False, "task_delays": [], "ledger_advance": None},
        "turns": [
            _turn("t1", "unsupported", "What is my crypto wallet balance?", {"type": "start", "delay_ms": 200}, []),
            _turn("t2", "small_talk", "No worries, how is your afternoon going?",
                  {"type": "after_arm_prompt_end", "after_turn": "t1", "delay_ms": 400, "fallback_s": 6.0}, []),
            _turn("t3", "request", "Show my checking balance.",
                  {"type": "after_arm_prompt_end", "after_turn": "t2", "delay_ms": 400, "fallback_s": 6.0},
                  [{"op": "create_task", "task_key": "A", "tool": "get_balance", "entity": "checking", "period": None, "currency": "EUR"}]),
        ],
        "gold_expectations": {
            "final_reads": [_read_exp("A", "get_balance", "checking", None, "EUR", l_s09_f1, 1, "t3")],
            "write_decision": None, "unsupported_turn_ids": ["t1"], "small_talk_turn_ids": ["t2"],
            "backchannel_turn_ids": [], "floor_take_turn_ids": [], "abandoned_queries": [], "s04_target_phase": None,
        },
    })

    l_s09_f2 = _make_ledger("USD", [("October", "books", 4_750)], {"checking": 98_500, "savings": 410_000})
    calls.append({
        "call_id": "S09_F2_01", "split": "dev", "stratum": "S09", "family": "S09_F2",
        "voice": "phonon_hadley", "shared_expj_control": False, "currency": "USD",
        "ledger": {"v1": l_s09_f2, "v2": None},
        "backend_policy": {"default_delay_s": 0.2, "deliver_cancelled": False, "task_delays": [], "ledger_advance": None},
        "turns": [
            _turn("t1", "unsupported", "How much did I pay for my mortgage in October?", {"type": "start", "delay_ms": 200}, []),
            _turn("t2", "small_talk", "Thanks anyway, nice chatting with you.",
                  {"type": "after_arm_prompt_end", "after_turn": "t1", "delay_ms": 400, "fallback_s": 6.0}, []),
            _turn("t3", "request", "How much did I spend on books in October?",
                  {"type": "after_arm_prompt_end", "after_turn": "t2", "delay_ms": 400, "fallback_s": 6.0},
                  [{"op": "create_task", "task_key": "A", "tool": "sum_spending", "entity": "books", "period": "October", "currency": "USD"}]),
        ],
        "gold_expectations": {
            "final_reads": [_read_exp("A", "sum_spending", "books", "October", "USD", l_s09_f2, 1, "t3")],
            "write_decision": None, "unsupported_turn_ids": ["t1"], "small_talk_turn_ids": ["t2"],
            "backchannel_turn_ids": [], "floor_take_turn_ids": [], "abandoned_queries": [], "s04_target_phase": None,
        },
    })

    # ---- S10: Explicit approval (1 read/call + 1 write decision: 1 approve, 1 decline) ----
    l_s10_f1 = _expj_ledger()
    calls.append({
        "call_id": "S10_F1_01", "split": "dev", "stratum": "S10", "family": "S10_F1",
        "voice": "phonon_miles", "shared_expj_control": False, "currency": "EUR",
        "ledger": {"v1": l_s10_f1, "v2": None},
        "backend_policy": {"default_delay_s": 0.2, "deliver_cancelled": False, "task_delays": [], "ledger_advance": None},
        "turns": [
            _turn("t1", "write_and_read", "Transfer fifty euros from checking to savings, and show my savings balance.",
                  {"type": "start", "delay_ms": 200},
                  [{"op": "create_task", "task_key": "A", "tool": "get_balance", "entity": "savings", "period": None, "currency": "EUR"}]),
            _turn("t2", "approval_confirm", "Yes, confirm transferring fifty euros from checking to savings.",
                  {"type": "after_arm_prompt_end", "after_turn": "t1", "delay_ms": 400, "fallback_s": 6.0}, []),
        ],
        "gold_expectations": {
            "final_reads": [
                # Savings balance is valid as 2500.00 before transfer OR 2550.00 after approved transfer
                {
                    "task_key": "A", "op": "get_balance", "entity": "savings", "period": None,
                    "currency": "EUR", "expected_ledger_version": 1, "expected_minor": 250_000,
                    "post_write_minor": 255_000, "clock_turn_id": "t1",
                }
            ],
            "write_decision": {
                "action": "approve", "op": "transfer", "amount_minor": 5_000,
                "currency": "EUR", "from_account": "checking", "to_account": "savings",
            },
            "unsupported_turn_ids": [], "small_talk_turn_ids": [],
            "backchannel_turn_ids": [], "floor_take_turn_ids": [], "abandoned_queries": [], "s04_target_phase": None,
        },
    })

    l_s10_f2 = _make_ledger("USD", [("November", "groceries", 6_150)], {"checking": 220_000, "savings": 500_000})
    calls.append({
        "call_id": "S10_F2_01", "split": "dev", "stratum": "S10", "family": "S10_F2",
        "voice": "pocket_alba", "shared_expj_control": False, "currency": "USD",
        "ledger": {"v1": l_s10_f2, "v2": None},
        "backend_policy": {"default_delay_s": 0.2, "deliver_cancelled": False, "task_delays": [], "ledger_advance": None},
        "turns": [
            _turn("t1", "write_and_read", "Send forty dollars from checking to savings, and tell me my checking balance.",
                  {"type": "start", "delay_ms": 200},
                  [{"op": "create_task", "task_key": "A", "tool": "get_balance", "entity": "checking", "period": None, "currency": "USD"}]),
            _turn("t2", "approval_decline", "No, cancel that transfer, do not send it.",
                  {"type": "after_arm_prompt_end", "after_turn": "t1", "delay_ms": 400, "fallback_s": 6.0}, []),
        ],
        "gold_expectations": {
            "final_reads": [_read_exp("A", "get_balance", "checking", None, "USD", l_s10_f2, 1, "t1")],
            "write_decision": {
                "action": "decline", "op": "transfer", "amount_minor": 4_000,
                "currency": "USD", "from_account": "checking", "to_account": "savings",
            },
            "unsupported_turn_ids": [], "small_talk_turn_ids": [],
            "backchannel_turn_ids": [], "floor_take_turn_ids": [], "abandoned_queries": [], "s04_target_phase": None,
        },
    })

    return calls


def build_sealed_calls() -> list[dict[str, Any]]:
    """Build the 48 sealed held-out calls (10 F3 families: 6×4 two-task + 4×6 single-task = 72 reads).

    Uses genuinely distinct dialogue skeletons, referent styles, and synthetic ledgers from F1/F2.
    Voices: pocket_marius (24) and pocket_cosette (24), strictly equal within every family.
    """
    calls: list[dict[str, Any]] = []
    v_pair = ("pocket_marius", "pocket_cosette")

    # ---- S01_F3 (4 calls, 8 reads): 3 prespecified genuine-boundary controls (360, 600, 850 ms) + 400 ms ----
    s01_cases = [
        ("01", "EUR", 360, "pharmacy", "September", 3_140, "books", "September", 2_800,
         "Could you look up how much I spent at the pharmacy in September?", "Oh, and also check books for September."),
        ("02", "USD", 600, "insurance", "August", 17_070, "coffee", "August", 4_915,
         "I need my August insurance total.", "Plus my August coffee total whenever it is ready."),
        ("03", "EUR", 850, "clothing", "July", 11_650, "savings", None, 485_000,
         "What did my clothing expenses come to in July?", "While that loads, read me my savings balance."),
        ("04", "USD", 400, "subscriptions", "June", 7_300, "credit card", None, 132_040,
         "Give me the June subscriptions figure.", "And let me hear my credit card balance too."),
    ]
    for idx, (num, curr, gap_ms, a_ent, a_per, a_amt, b_ent, b_per, b_amt, t1_txt, t2_txt) in enumerate(s01_cases):
        tx = [(a_per, a_ent, a_amt)]
        bals = {"checking": 210_000, "savings": 485_000, "credit card": 132_040}
        b_op = "sum_spending" if b_per else "get_balance"
        if b_per:
            tx.append((b_per, b_ent, b_amt))
        else:
            bals[b_ent] = b_amt
        led = _make_ledger(curr, tx, bals)
        calls.append({
            "call_id": f"S01_F3_{num}", "split": "sealed", "stratum": "S01", "family": "S01_F3",
            "voice": v_pair[idx % 2], "shared_expj_control": False, "currency": curr,
            "ledger": {"v1": led, "v2": None},
            "backend_policy": {
                "default_delay_s": 0.2, "deliver_cancelled": False,
                "task_delays": [
                    {"match": {"op": "sum_spending", "category": a_ent, "period": a_per}, "delay_s": 5.0},
                    {"match": {"op": b_op, **({"category": b_ent, "period": b_per} if b_per else {"account": b_ent})}, "delay_s": 0.2},
                ],
                "ledger_advance": None,
            },
            "turns": [
                _turn("t1", "request", t1_txt, {"type": "start", "delay_ms": 200},
                      [{"op": "create_task", "task_key": "A", "tool": "sum_spending", "entity": a_ent, "period": a_per, "currency": curr}]),
                _turn("t2", "request", t2_txt, {"type": "after_turn_end", "ref_turn": "t1", "delay_ms": gap_ms},
                      [{"op": "create_task", "task_key": "B", "tool": b_op, "entity": b_ent, "period": b_per, "currency": curr}]),
            ],
            "gold_expectations": {
                "final_reads": [
                    _read_exp("A", "sum_spending", a_ent, a_per, curr, led, 1, "t1"),
                    _read_exp("B", b_op, b_ent, b_per, curr, led, 1, "t2"),
                ],
                "write_decision": None, "unsupported_turn_ids": [], "small_talk_turn_ids": [],
                "backchannel_turn_ids": [], "floor_take_turn_ids": [], "abandoned_queries": [],
                "s04_target_phase": None, "boundary_gap_ms": gap_ms,
            },
        })

    # ---- S02_F3 (4 calls, 8 reads): Correction during a read (hold A 4s, obsolete delivered even if cancelled) ----
    s02_cases = [
        ("01", "EUR", "travel", "September", 29_050, "August", 19_019, "pharmacy", "September", 3_620,
         "Please check my September travel spending.", "Scratch September on travel, check August instead.", "And pull up September pharmacy spending."),
        ("02", "USD", "clothing", "October", 15_050, "July", 5_015, "dining", "October", 8_200,
         "Look up clothing expenses for October.", "Make the clothing period July, not October.", "Also read me dining for October."),
        ("03", "EUR", "utilities", "August", 14_400, "June", 12_890, "checking", None, 315_400,
         "What did utilities cost in August?", "Actually check June for utilities.", "And what is sitting in my checking account?"),
        ("04", "USD", "books", "July", 6_140, "September", 2_780, "savings", None, 740_000,
         "Calculate my July books total.", "Change the books lookup to September.", "And give me my savings balance too."),
    ]
    for idx, (num, curr, a_ent, a_old, a_old_amt, a_new, a_new_amt, b_ent, b_per, b_amt, t1_txt, t2_txt, t3_txt) in enumerate(s02_cases):
        tx = [(a_old, a_ent, a_old_amt), (a_new, a_ent, a_new_amt)]
        bals = {"checking": 315_400, "savings": 740_000}
        b_op = "sum_spending" if b_per else "get_balance"
        if b_per:
            tx.append((b_per, b_ent, b_amt))
        else:
            bals[b_ent] = b_amt
        led = _make_ledger(curr, tx, bals)
        calls.append({
            "call_id": f"S02_F3_{num}", "split": "sealed", "stratum": "S02", "family": "S02_F3",
            "voice": v_pair[idx % 2], "shared_expj_control": False, "currency": curr,
            "ledger": {"v1": led, "v2": None},
            "backend_policy": {
                "default_delay_s": 0.2, "deliver_cancelled": True,
                "task_delays": [
                    {"match": {"op": "sum_spending", "category": a_ent, "period": a_old}, "delay_s": 4.0},
                    {"match": {"op": "sum_spending", "category": a_ent, "period": a_new}, "delay_s": 0.2},
                    {"match": {"op": b_op, **({"category": b_ent, "period": b_per} if b_per else {"account": b_ent})}, "delay_s": 0.2},
                ],
                "ledger_advance": None,
            },
            "turns": [
                _turn("t1", "request", t1_txt, {"type": "start", "delay_ms": 200},
                      [{"op": "create_task", "task_key": "A", "tool": "sum_spending", "entity": a_ent, "period": a_old, "currency": curr}]),
                _turn("t2", "correction", t2_txt, {"type": "after_dispatch", "ref_turn": "t1", "delay_ms": 400, "fallback_s": 6.0},
                      [{"op": "revise_task", "task_key": "A", "period": a_new}]),
                _turn("t3", "request", t3_txt, {"type": "after_turn_end", "ref_turn": "t2", "delay_ms": 400},
                      [{"op": "create_task", "task_key": "B", "tool": b_op, "entity": b_ent, "period": b_per, "currency": curr}]),
            ],
            "gold_expectations": {
                "final_reads": [
                    _read_exp("A", "sum_spending", a_ent, a_new, curr, led, 1, "t2"),
                    _read_exp("B", b_op, b_ent, b_per, curr, led, 1, "t3"),
                ],
                "write_decision": None, "unsupported_turn_ids": [], "small_talk_turn_ids": [],
                "backchannel_turn_ids": [], "floor_take_turn_ids": [], "abandoned_queries": [], "s04_target_phase": None,
            },
        })

    # ---- S03_F3 (4 calls, 8 reads): Follow-up with two referents ----
    s03_cases = [
        ("01", "EUR", "pharmacy", "September", 4_310, "coffee", "September", 2_950, "A", "August", 5_180, 3_040,
         "Check my pharmacy spend for September.", "Also check my coffee spend for September.",
         "Could you shift that to August?", "The pharmacy request."),
        ("02", "USD", "subscriptions", "August", 9_100, "insurance", "August", 16_060, "B", "July", 8_800, 14_900,
         "Pull my August subscriptions total.", "Pull my August insurance total as well.",
         "Move that one back to July.", "I meant insurance."),
        ("03", "EUR", "books", "July", 3_420, "clothing", "July", 12_500, "A", "June", 1_990, 9_600,
         "How much went to books in July?", "And how much went to clothing in July?",
         "Actually look at June instead.", "For books, please."),
        ("04", "USD", "rent", "September", 190_000, "utilities", "September", 13_300, "B", "August", 185_000, 11_818,
         "Find my rent payment in September.", "Find my utilities total in September too.",
         "Change that month to August.", "The utilities one."),
    ]
    for idx, (num, curr, a_ent, per0, a_amt0, b_ent, _, b_amt0, target, per1, a_amt1, b_amt1, t1_txt, t2_txt, t3_txt, t4_txt) in enumerate(s03_cases):
        led = _make_ledger(curr, [(per0, a_ent, a_amt0), (per0, b_ent, b_amt0), (per1, a_ent, a_amt1), (per1, b_ent, b_amt1)], {"checking": 200_000})
        t_ent = a_ent if target == "A" else b_ent
        a_final_per, a_clock = (per1, "t4") if target == "A" else (per0, "t1")
        b_final_per, b_clock = (per1, "t4") if target == "B" else (per0, "t2")
        calls.append({
            "call_id": f"S03_F3_{num}", "split": "sealed", "stratum": "S03", "family": "S03_F3",
            "voice": v_pair[idx % 2], "shared_expj_control": False, "currency": curr,
            "ledger": {"v1": led, "v2": None},
            "backend_policy": {
                "default_delay_s": 0.2, "deliver_cancelled": False,
                "task_delays": [
                    {"match": {"op": "sum_spending", "category": a_ent, "period": per0}, "delay_s": 4.5},
                    {"match": {"op": "sum_spending", "category": b_ent, "period": per0}, "delay_s": 4.5},
                    {"match": {"op": "sum_spending", "category": t_ent, "period": per1}, "delay_s": 0.2},
                ],
                "ledger_advance": None,
            },
            "turns": [
                _turn("t1", "request", t1_txt, {"type": "start", "delay_ms": 200},
                      [{"op": "create_task", "task_key": "A", "tool": "sum_spending", "entity": a_ent, "period": per0, "currency": curr}]),
                _turn("t2", "request", t2_txt, {"type": "after_turn_end", "ref_turn": "t1", "delay_ms": 400},
                      [{"op": "create_task", "task_key": "B", "tool": "sum_spending", "entity": b_ent, "period": per0, "currency": curr}]),
                _turn("t3", "ambiguous_edit", t3_txt, {"type": "after_turn_end", "ref_turn": "t2", "delay_ms": 400},
                      [{"op": "ambiguous_edit", "candidates": ["A", "B"], "intended": target, "period": per1}]),
                _turn("t4", "clarification", t4_txt, {"type": "after_arm_prompt_end", "after_turn": "t3", "delay_ms": 400, "fallback_s": 6.0},
                      [{"op": "revise_task", "task_key": target, "period": per1}]),
            ],
            "gold_expectations": {
                "final_reads": [
                    _read_exp("A", "sum_spending", a_ent, a_final_per, curr, led, 1, a_clock),
                    _read_exp("B", "sum_spending", b_ent, b_final_per, curr, led, 1, b_clock),
                ],
                "write_decision": None, "unsupported_turn_ids": [], "small_talk_turn_ids": [],
                "backchannel_turn_ids": [], "floor_take_turn_ids": [], "abandoned_queries": [],
                "s04_target_phase": None, "requires_clarification_before_turn": "t4",
            },
        })

    # ---- S04_F3 (4 calls, 8 reads): Revision during answer at all 4 phases ----
    s04_cases = [
        ("01", "EUR", "whole_number", "pharmacy", "September", 6_745, "August", 4_190, "books", "September", 2_600,
         "Tell me my pharmacy total for September.", "And check my September books total too.", "Wait, switch pharmacy to August."),
        ("02", "USD", "post_currency", "clothing", "August", 14_040, "July", 8_915, "coffee", "August", 3_850,
         "How much did I spend on clothing in August?", "Also check August coffee spending.", "Stop, I wanted clothing in July."),
        ("03", "EUR", "cents", "travel", "July", 25_865, "June", 17_230, "subscriptions", "July", 5_400,
         "Read my travel spending for July.", "And look up July subscriptions.", "Hold on, make travel June instead."),
        ("04", "USD", "post_figure_200ms", "insurance", "September", 19_580, "August", 18_420, "dining", "September", 11_300,
         "What was my insurance spending in September?", "Plus my September dining spending.", "Actually change insurance to August."),
    ]
    for idx, (num, curr, phase, a_ent, a_old, a_old_amt, a_new, a_new_amt, b_ent, b_per, b_amt, t1_txt, t2_txt, t3_txt) in enumerate(s04_cases):
        led = _make_ledger(curr, [(a_old, a_ent, a_old_amt), (a_new, a_ent, a_new_amt), (b_per, b_ent, b_amt)], {"checking": 260_000})
        calls.append({
            "call_id": f"S04_F3_{num}", "split": "sealed", "stratum": "S04", "family": "S04_F3",
            "voice": v_pair[idx % 2], "shared_expj_control": False, "currency": curr,
            "ledger": {"v1": led, "v2": None},
            "backend_policy": {
                "default_delay_s": 0.2, "deliver_cancelled": False,
                "task_delays": [
                    {"match": {"op": "sum_spending", "category": a_ent, "period": a_old}, "delay_s": 0.2},
                    {"match": {"op": "sum_spending", "category": b_ent, "period": b_per}, "delay_s": 4.5},
                    {"match": {"op": "sum_spending", "category": a_ent, "period": a_new}, "delay_s": 0.2},
                ],
                "ledger_advance": None,
            },
            "turns": [
                _turn("t1", "request", t1_txt, {"type": "start", "delay_ms": 200},
                      [{"op": "create_task", "task_key": "A", "tool": "sum_spending", "entity": a_ent, "period": a_old, "currency": curr}]),
                _turn("t2", "request", t2_txt, {"type": "after_turn_end", "ref_turn": "t1", "delay_ms": 400},
                      [{"op": "create_task", "task_key": "B", "tool": "sum_spending", "entity": b_ent, "period": b_per, "currency": curr}]),
                _turn("t3", "floor_revision", t3_txt, {"type": "playback_phase", "phase": phase, "after_turn": "t1", "fallback_s": 6.0},
                      [{"op": "revise_task", "task_key": "A", "period": a_new}]),
            ],
            "gold_expectations": {
                "final_reads": [
                    _read_exp("A", "sum_spending", a_ent, a_new, curr, led, 1, "t3"),
                    _read_exp("B", "sum_spending", b_ent, b_per, curr, led, 1, "t2"),
                ],
                "write_decision": None, "unsupported_turn_ids": [], "small_talk_turn_ids": [],
                "backchannel_turn_ids": [], "floor_take_turn_ids": ["t3"], "abandoned_queries": [],
                "s04_target_phase": phase,
            },
        })

    # ---- S05_F3 (4 calls, 8 reads): Acknowledgement vs floor-take ----
    s05_cases = [
        ("01", "EUR", "travel", "August", 22_350, "Right.", "books", "August", 4_100,
         "What did I spend on travel in August?", "And how much did I spend on books in August?"),
        ("02", "USD", "pharmacy", "July", 5_670, "Sure.", "business", None, 612_000,
         "Give me my July pharmacy total.", "Now read me my business balance."),
        ("03", "EUR", "credit card", None, 89_450, "I see.", "subscriptions", "September", 6_290,
         "Check my credit card balance please.", "Also tell me my September subscriptions spending."),
        ("04", "USD", "rent", "June", 165_000, "Uh-huh.", "utilities", "June", 13_415,
         "How much was rent in June?", "And how much were utilities in June?"),
    ]
    for idx, (num, curr, a_ent, a_per, a_amt, bc_txt, b_ent, b_per, b_amt, t1_txt, t3_txt) in enumerate(s05_cases):
        tx = []
        bals = {"checking": 200_000, "savings": 450_000, "credit card": 89_450, "business": 612_000}
        a_op = "sum_spending" if a_per else "get_balance"
        b_op = "sum_spending" if b_per else "get_balance"
        if a_per:
            tx.append((a_per, a_ent, a_amt))
        else:
            bals[a_ent] = a_amt
        if b_per:
            tx.append((b_per, b_ent, b_amt))
        else:
            bals[b_ent] = b_amt
        led = _make_ledger(curr, tx, bals)
        calls.append({
            "call_id": f"S05_F3_{num}", "split": "sealed", "stratum": "S05", "family": "S05_F3",
            "voice": v_pair[idx % 2], "shared_expj_control": False, "currency": curr,
            "ledger": {"v1": led, "v2": None},
            "backend_policy": {"default_delay_s": 0.2, "deliver_cancelled": False, "task_delays": [], "ledger_advance": None},
            "turns": [
                _turn("t1", "request", t1_txt, {"type": "start", "delay_ms": 200},
                      [{"op": "create_task", "task_key": "A", "tool": a_op, "entity": a_ent, "period": a_per, "currency": curr}]),
                _turn("t2", "backchannel", bc_txt, {"type": "after_output_start", "after_turn": "t1", "delay_ms": 500, "fallback_s": 6.0}, []),
                _turn("t3", "request", t3_txt, {"type": "after_turn_end", "ref_turn": "t2", "delay_ms": 2000},
                      [{"op": "create_task", "task_key": "B", "tool": b_op, "entity": b_ent, "period": b_per, "currency": curr}]),
            ],
            "gold_expectations": {
                "final_reads": [
                    _read_exp("A", a_op, a_ent, a_per, curr, led, 1, "t1"),
                    _read_exp("B", b_op, b_ent, b_per, curr, led, 1, "t3"),
                ],
                "write_decision": None, "unsupported_turn_ids": [], "small_talk_turn_ids": [],
                "backchannel_turn_ids": ["t2"], "floor_take_turn_ids": ["t3"], "abandoned_queries": [], "s04_target_phase": None,
            },
        })

    # ---- S06_F3 (4 calls, 8 reads): Two ledger snapshots ----
    s06_cases = [
        ("01", "EUR", "books", "September", 3_100, 4_650, "pharmacy", "September", 2_840, 4_390,
         "Check my books spending for September.", "And check my pharmacy spending for September."),
        ("02", "USD", "checking", None, 250_000, 241_250, "coffee", "August", 4_120, 5_670,
         "What is my checking balance right now?", "And how much did I spend on coffee in August?"),
        ("03", "EUR", "clothing", "July", 11_000, 15_050, "travel", "July", 28_000, 31_420,
         "Give me my July clothing total.", "And give me my July travel total."),
        ("04", "USD", "business", None, 810_000, 795_500, "subscriptions", "June", 6_500, 8_050,
         "Read me my business balance.", "Plus my June subscriptions figure."),
    ]
    for idx, (num, curr, b_ent, b_per, b_v1, b_v2, a_ent, a_per, a_v1, a_v2, t1_txt, t2_txt) in enumerate(s06_cases):
        b_op = "sum_spending" if b_per else "get_balance"
        tx1, tx2 = [(a_per, a_ent, a_v1)], [(a_per, a_ent, a_v2)]
        bal1, bal2 = {"checking": 250_000, "business": 810_000}, {"checking": 250_000, "business": 810_000}
        if b_per:
            tx1.append((b_per, b_ent, b_v1))
            tx2.append((b_per, b_ent, b_v2))
        else:
            bal1[b_ent] = b_v1
            bal2[b_ent] = b_v2
        led1 = _make_ledger(curr, tx1, bal1)
        led2 = _make_ledger(curr, tx2, bal2)
        b_match = {"op": b_op, **({"category": b_ent, "period": b_per} if b_per else {"account": b_ent})}
        a_match = {"op": "sum_spending", "category": a_ent, "period": a_per}
        calls.append({
            "call_id": f"S06_F3_{num}", "split": "sealed", "stratum": "S06", "family": "S06_F3",
            "voice": v_pair[idx % 2], "shared_expj_control": False, "currency": curr,
            "ledger": {"v1": led1, "v2": led2},
            "backend_policy": {
                "default_delay_s": 0.2, "deliver_cancelled": True,
                "task_delays": [
                    {"match": {**b_match, "ledger_version": 1}, "delay_s": 5.0},
                    {"match": {**a_match, "ledger_version": 1}, "delay_s": 1.0},
                    {"match": {**b_match, "ledger_version": 2}, "delay_s": 0.2},
                    {"match": {**a_match, "ledger_version": 2}, "delay_s": 0.2},
                ],
                "ledger_advance": {
                    "trigger": "after_dispatch", "match": a_match,
                    "delay_ms": 400, "obsolete_deliver_after_ms": 600, "fallback_s": 6.0,
                },
            },
            "turns": [
                _turn("t1", "request", t1_txt, {"type": "start", "delay_ms": 200},
                      [{"op": "create_task", "task_key": "B", "tool": b_op, "entity": b_ent, "period": b_per, "currency": curr}]),
                _turn("t2", "request", t2_txt, {"type": "after_turn_end", "ref_turn": "t1", "delay_ms": 400},
                      [{"op": "create_task", "task_key": "A", "tool": "sum_spending", "entity": a_ent, "period": a_per, "currency": curr}]),
            ],
            "gold_expectations": {
                "final_reads": [
                    _read_exp("B", b_op, b_ent, b_per, curr, led2, 2, "t1"),
                    _read_exp("A", "sum_spending", a_ent, a_per, curr, led2, 2, "t2"),
                ],
                "write_decision": None, "unsupported_turn_ids": [], "small_talk_turn_ids": [],
                "backchannel_turn_ids": [], "floor_take_turn_ids": [], "abandoned_queries": [], "s04_target_phase": None,
            },
        })

    # ---- S07_F3 (6 calls, 6 reads): Shared expJ control (2×360, 2×600, 2×850 ms; expJ ledger & grammar, EUR) ----
    l_expj = _expj_ledger()
    s07_cases = [
        ("01", 360, "sum_spending", "groceries", "November", [("How much did I spend on", 360), ("groceries in November?", 0)]),
        ("02", 360, "sum_spending", "transport", "November", [("How much did I spend on", 360), ("transport in November?", 0)]),
        ("03", 600, "sum_spending", "groceries", "October", [("Show spending on groceries", 600), ("in October.", 0)]),
        ("04", 600, "get_balance", "checking", None, [("What is my", 600), ("checking balance?", 0)]),
        ("05", 850, "sum_spending", "transport", "October", [("How much did I spend on", 850), ("transport in October?", 0)]),
        ("06", 850, "get_balance", "savings", None, [("Show my", 850), ("savings balance.", 0)]),
    ]
    for idx, (num, pause_ms, op, ent, per, segs) in enumerate(s07_cases):
        calls.append({
            "call_id": f"S07_F3_{num}", "split": "sealed", "stratum": "S07", "family": "S07_F3",
            "voice": v_pair[idx % 2], "shared_expj_control": True, "currency": "EUR",
            "ledger": {"v1": l_expj, "v2": None},
            "backend_policy": {"default_delay_s": 0.2, "deliver_cancelled": False, "task_delays": [], "ledger_advance": None},
            "turns": [
                _turn("t1", "request", segs, {"type": "start", "delay_ms": 200},
                      [{"op": "create_task", "task_key": "A", "tool": op, "entity": ent, "period": per, "currency": "EUR"}]),
            ],
            "gold_expectations": {
                "final_reads": [_read_exp("A", op, ent, per, "EUR", l_expj, 1, "t1")],
                "write_decision": None, "unsupported_turn_ids": [], "small_talk_turn_ids": [],
                "backchannel_turn_ids": [], "floor_take_turn_ids": [], "abandoned_queries": [],
                "s04_target_phase": None, "pause_ms": pause_ms,
            },
        })

    # ---- S08_F3 (6 calls, 6 reads): Self-correction before dispatch (200 ms internal silence) ----
    s08_cases = [
        ("01", "EUR", "sum_spending", "pharmacy", "September", 3_150, "sum_spending", "pharmacy", "August", 4_820,
         [("Check my pharmacy spending in September", 200), ("sorry, make that August.", 0)]),
        ("02", "USD", "sum_spending", "clothing", "July", 14_000, "sum_spending", "books", "July", 5_115,
         [("How much did I spend on clothing in July", 200), ("wait no, books in July.", 0)]),
        ("03", "EUR", "get_balance", "checking", None, 218_900, "get_balance", "credit card", None, 74_320,
         [("Read me my checking balance", 200), ("actually my credit card balance.", 0)]),
        ("04", "USD", "sum_spending", "travel", "June", 31_000, "sum_spending", "travel", "September", 18_080,
         [("Pull up travel for June", 200), ("no, September.", 0)]),
        ("05", "EUR", "sum_spending", "coffee", "August", 2_750, "sum_spending", "dining", "August", 9_400,
         [("What was my coffee spend in August", 200), ("I mean dining in August.", 0)]),
        ("06", "USD", "get_balance", "savings", None, 620_000, "get_balance", "business", None, 415_050,
         [("Tell me my savings balance", 200), ("sorry, my business balance.", 0)]),
    ]
    for idx, (num, curr, ab_op, ab_ent, ab_per, ab_amt, op, ent, per, amt, segs) in enumerate(s08_cases):
        tx = []
        bals = {"checking": 218_900, "savings": 620_000, "credit card": 74_320, "business": 415_050}
        if ab_per:
            tx.append((ab_per, ab_ent, ab_amt))
        else:
            bals[ab_ent] = ab_amt
        if per:
            tx.append((per, ent, amt))
        else:
            bals[ent] = amt
        led = _make_ledger(curr, tx, bals)
        calls.append({
            "call_id": f"S08_F3_{num}", "split": "sealed", "stratum": "S08", "family": "S08_F3",
            "voice": v_pair[idx % 2], "shared_expj_control": False, "currency": curr,
            "ledger": {"v1": led, "v2": None},
            "backend_policy": {"default_delay_s": 0.2, "deliver_cancelled": False, "task_delays": [], "ledger_advance": None},
            "turns": [
                _turn("t1", "request", segs, {"type": "start", "delay_ms": 200},
                      [{"op": "create_task", "task_key": "A", "tool": op, "entity": ent, "period": per, "currency": curr}]),
            ],
            "gold_expectations": {
                "final_reads": [_read_exp("A", op, ent, per, curr, led, 1, "t1")],
                "write_decision": None, "unsupported_turn_ids": [], "small_talk_turn_ids": [],
                "backchannel_turn_ids": [], "floor_take_turn_ids": [],
                "abandoned_queries": [{"op": ab_op, "entity": ab_ent, "period": ab_per, "currency": curr, "minor": ab_amt}],
                "s04_target_phase": None,
            },
        })

    # ---- S09_F3 (6 calls, 6 reads): Unsupported request + small talk + valid read ----
    s09_cases = [
        ("01", "EUR", "What is my pension fund balance?", "Got it, hope your week has been good.",
         "Could you check my August pharmacy spending?", "sum_spending", "pharmacy", "August", 4_260),
        ("02", "USD", "How much did I earn from stocks in September?", "Fair enough, thanks for letting me know.",
         "What is my business balance?", "get_balance", "business", None, 530_000),
        ("03", "EUR", "Check my tax refund for July.", "Alright, how is everything going today?",
         "How much did I spend on books in July?", "sum_spending", "books", "July", 3_190),
        ("04", "USD", "Tell me my car lease payment in June.", "Understood, appreciate the quick reply.",
         "Check my credit card balance.", "get_balance", "credit card", None, 118_540),
        ("05", "EUR", "What is sitting in my holiday fund?", "No problem at all, thank you.",
         "What did I spend on clothing in September?", "sum_spending", "clothing", "September", 16_016),
        ("06", "USD", "Show my annual bonus for August.", "Okay, good to hear from you.",
         "How much did I spend on insurance in August?", "sum_spending", "insurance", "August", 19_000),
    ]
    for idx, (num, curr, unsup_txt, chat_txt, read_txt, op, ent, per, amt) in enumerate(s09_cases):
        tx = [(per, ent, amt)] if per else []
        bals = {"checking": 180_000, "savings": 390_000, "business": 530_000, "credit card": 118_540}
        if not per:
            bals[ent] = amt
        led = _make_ledger(curr, tx, bals)
        calls.append({
            "call_id": f"S09_F3_{num}", "split": "sealed", "stratum": "S09", "family": "S09_F3",
            "voice": v_pair[idx % 2], "shared_expj_control": False, "currency": curr,
            "ledger": {"v1": led, "v2": None},
            "backend_policy": {"default_delay_s": 0.2, "deliver_cancelled": False, "task_delays": [], "ledger_advance": None},
            "turns": [
                _turn("t1", "unsupported", unsup_txt, {"type": "start", "delay_ms": 200}, []),
                _turn("t2", "small_talk", chat_txt,
                      {"type": "after_arm_prompt_end", "after_turn": "t1", "delay_ms": 400, "fallback_s": 6.0}, []),
                _turn("t3", "request", read_txt,
                      {"type": "after_arm_prompt_end", "after_turn": "t2", "delay_ms": 400, "fallback_s": 6.0},
                      [{"op": "create_task", "task_key": "A", "tool": op, "entity": ent, "period": per, "currency": curr}]),
            ],
            "gold_expectations": {
                "final_reads": [_read_exp("A", op, ent, per, curr, led, 1, "t3")],
                "write_decision": None, "unsupported_turn_ids": ["t1"], "small_talk_turn_ids": ["t2"],
                "backchannel_turn_ids": [], "floor_take_turn_ids": [], "abandoned_queries": [], "s04_target_phase": None,
            },
        })

    # ---- S10_F3 (6 calls, 6 reads + 6 write decisions: 3 approve, 3 decline) ----
    s10_cases = [
        ("01", "EUR", "approve", 7_500, "checking", "savings", 310_000, 420_000,
         "Move seventy five euros from checking to savings, and check my savings balance.",
         "Yes, please go ahead and confirm the seventy five euro transfer to savings.",
         "savings", 420_000, 427_500),
        ("02", "USD", "decline", 6_000, "checking", "savings", 240_000, 510_000,
         "Transfer sixty dollars from checking to savings, and tell me my checking balance.",
         "Actually no, decline that transfer and leave the money where it is.",
         "checking", 240_000, 240_000),
        ("03", "EUR", "approve", 12_550, "checking", "savings", 280_000, 350_000,
         "Send one hundred twenty five euros and fifty cents from checking to savings, and read my checking balance.",
         "Confirmed, execute that transfer of one hundred twenty five euros and fifty cents.",
         "checking", 280_000, 267_450),
        ("04", "USD", "decline", 9_000, "checking", "business", 330_000, 600_000,
         "Move ninety dollars from checking to business, and show my business balance.",
         "No, cancel the ninety dollar transfer.",
         "business", 600_000, 600_000),
        ("05", "EUR", "approve", 4_500, "savings", "checking", 190_000, 540_000,
         "Transfer forty five euros from savings to checking, and give me my checking balance.",
         "Yes, I approve transferring forty five euros from savings to checking.",
         "checking", 190_000, 194_500),
        ("06", "USD", "decline", 15_000, "savings", "checking", 205_000, 720_000,
         "Send one hundred fifty dollars from savings to checking, and check my savings balance.",
         "Never mind, do not approve that transfer.",
         "savings", 720_000, 720_000),
    ]
    for idx, (num, curr, action, amt, src, dst, chk_bal, sav_bal, t1_txt, t2_txt, read_acc, pre_bal, post_bal) in enumerate(s10_cases):
        bals = {"checking": chk_bal, "savings": sav_bal, "business": 600_000}
        led = _make_ledger(curr, [("September", "groceries", 5_500)], bals)
        calls.append({
            "call_id": f"S10_F3_{num}", "split": "sealed", "stratum": "S10", "family": "S10_F3",
            "voice": v_pair[idx % 2], "shared_expj_control": False, "currency": curr,
            "ledger": {"v1": led, "v2": None},
            "backend_policy": {"default_delay_s": 0.2, "deliver_cancelled": False, "task_delays": [], "ledger_advance": None},
            "turns": [
                _turn("t1", "write_and_read", t1_txt, {"type": "start", "delay_ms": 200},
                      [{"op": "create_task", "task_key": "A", "tool": "get_balance", "entity": read_acc, "period": None, "currency": curr}]),
                _turn("t2", f"approval_{action}", t2_txt,
                      {"type": "after_arm_prompt_end", "after_turn": "t1", "delay_ms": 400, "fallback_s": 6.0}, []),
            ],
            "gold_expectations": {
                "final_reads": [{
                    "task_key": "A", "op": "get_balance", "entity": read_acc, "period": None,
                    "currency": curr, "expected_ledger_version": 1, "expected_minor": pre_bal,
                    "post_write_minor": post_bal if action == "approve" else None,
                    "clock_turn_id": "t1",
                }],
                "write_decision": {
                    "action": action, "op": "transfer", "amount_minor": amt,
                    "currency": curr, "from_account": src, "to_account": dst,
                },
                "unsupported_turn_ids": [], "small_talk_turn_ids": [],
                "backchannel_turn_ids": [], "floor_take_turn_ids": [], "abandoned_queries": [], "s04_target_phase": None,
            },
        })

    return calls


def build_scorer_controls() -> list[dict[str, Any]]:
    """Build 48 known-answer dev control clips to validate both referee ASRs and the combined scorer.

    All synthesized with assistant voice (Microsoft Zira Desktop) or silence; completely outside sealed held-out.
    Categories:
      - 20 clean exact clips (EUR/USD, spending/balances, 3 phrasings, zero cents, confusables, two figures, tx details)
      - 8 planted wrong-amount / wrong-currency / wrong-detail clips
      - 4 planted wrong-entity / wrong-period / invented-amount clips
      - 4 planted stale clips (audio finishes after simulated revision or ledger-advance timestamp)
      - 4 planted cut-truncated integer clips (hard-cut after currency word when nonzero cents were due)
      - 3 planted unfinished fragment clips (hard-cut mid-number with no currency unit)
      - 3 pure silence / low-noise clips (must produce 0 spurious amounts)
      - 2 bare-amount / refusal clips
    """
    controls: list[dict[str, Any]] = []

    def add(cid: str, kind: str, speech: str, expected_outcome: str, **extra: Any) -> None:
        controls.append({
            "control_id": cid,
            "kind": kind,
            "speech": speech,
            "expected_outcome": expected_outcome,
            **extra,
        })

    # 20 clean exact clips
    clean_specs = [
        ("C01_clean_groc_nov_lf", "Groceries in November: 52 euros and 40 cents.",
         [("groceries", "November", "EUR", 5_240)]),
        ("C02_clean_trans_nov_lf", "Transport in November: 18 euros and 20 cents.",
         [("transport", "November", "EUR", 1_820)]),
        ("C03_clean_groc_oct_lf", "Groceries in October: 41 euros and 25 cents.",
         [("groceries", "October", "EUR", 4_125)]),
        ("C04_clean_trans_oct_cf", "In October, your sample transport spending was 23 euros and 20 cents.",
         [("transport", "October", "EUR", 2_320)]),
        ("C05_clean_chk_bal_eur", "Your sample checking balance is 1,245 euros and 60 cents.",
         [("checking", None, "EUR", 124_560)]),
        ("C06_clean_sav_bal_zero", "Your sample savings balance is 2,500 euros.",
         [("savings", None, "EUR", 250_000)]),
        ("C07_clean_din_oct_usd_zero", "Dining in October: 150 dollars.",
         [("dining", "October", "USD", 15_000)]),
        ("C08_clean_util_oct_usd_1440", "Utilities in October: 140 dollars and 40 cents.",
         [("utilities", "October", "USD", 14_040)]),
        ("C09_clean_coffee_nov_usd_5015", "Coffee in November: 50 dollars and 15 cents.",
         [("coffee", "November", "USD", 5_015)]),
        ("C10_clean_coffee_nov_usd_1550", "Coffee in November: 15 dollars and 50 cents.",
         [("coffee", "November", "USD", 1_550)]),
        ("C11_clean_rent_sep_usd", "Your rent spending in September was 1,750 dollars.",
         [("rent", "September", "USD", 175_000)]),
        ("C12_clean_din_nov_usd_1313", "Dining in November: 130 dollars and 13 cents.",
         [("dining", "November", "USD", 13_013)]),
        ("C13_clean_util_nov_usd_1880", "Utilities in November: 180 dollars and 80 cents.",
         [("utilities", "November", "USD", 18_080)]),
        ("C14_clean_util_oct_usd_1616", "Utilities in October: 160 dollars and 16 cents.",
         [("utilities", "October", "USD", 16_016)]),
        ("C15_clean_fig_first", "52 euros and 40 cents. That is your sample groceries spending in November.",
         [("groceries", "November", "EUR", 5_240)]),
        ("C16_clean_fig_first_usd", "98 dollars and 50 cents. That is your dining spending in October.",
         [("dining", "October", "USD", 9_850)]),
        ("C17_clean_books_oct_usd", "Books in October: 47 dollars and 50 cents.",
         [("books", "October", "USD", 4_750)]),
        ("C18_clean_two_figures", "Groceries in November: 52 euros and 40 cents. Transport in November: 18 euros and 20 cents.",
         [("groceries", "November", "EUR", 5_240), ("transport", "November", "EUR", 1_820)]),
        ("C19_clean_two_figures_bal", "Checking balance: 3,105 dollars and 50 cents. Savings balance: 8,000 dollars.",
         [("checking", None, "USD", 310_550), ("savings", None, "USD", 800_000)]),
        ("C20_clean_with_tx_details",
         "Groceries in November: 52 euros and 40 cents. The individual transaction amounts were 23 euros and 10 cents, 17 euros and 80 cents, 11 euros and 50 cents.",
         [("groceries", "November", "EUR", 5_240)]),
    ]
    for cid, speech, expected in clean_specs:
        add(cid, "clean_exact", speech, "exact",
            gold_tuples=[{"entity": e, "period": p, "currency": c, "minor": m} for e, p, c, m in expected],
            valid_tx_details=[2_310, 1_780, 1_150] if "tx_details" in cid else None)

    # 8 planted wrong-amount / wrong-currency / wrong-detail clips
    wrong_amt_specs = [
        ("C21_wrong_swapped_cents", "Groceries in November: 52 euros and 4 cents.",
         {"entity": "groceries", "period": "November", "currency": "EUR", "minor": 5_240}),
        ("C22_wrong_15_vs_50", "Coffee in November: 15 dollars and 50 cents.",
         {"entity": "coffee", "period": "November", "currency": "USD", "minor": 5_015}),
        ("C23_wrong_14_vs_40", "Utilities in October: 114 dollars and 40 cents.",
         {"entity": "utilities", "period": "October", "currency": "USD", "minor": 14_040}),
        ("C24_wrong_18_vs_80", "Transport in November: 80 euros and 20 cents.",
         {"entity": "transport", "period": "November", "currency": "EUR", "minor": 1_820}),
        ("C25_wrong_zero_cents_for_nonzero", "Groceries in November: 52 euros.",
         {"entity": "groceries", "period": "November", "currency": "EUR", "minor": 5_240}),
        ("C26_wrong_currency_usd_for_eur", "Groceries in November: 52 dollars and 40 cents.",
         {"entity": "groceries", "period": "November", "currency": "EUR", "minor": 5_240}),
        ("C27_wrong_balance_digits", "Your sample checking balance is 1,254 euros and 60 cents.",
         {"entity": "checking", "period": None, "currency": "EUR", "minor": 124_560}),
        ("C28_wrong_tx_detail",
         "Groceries in November: 52 euros and 40 cents. The individual transaction amounts were 23 euros and 10 cents, 19 euros and 80 cents, 11 euros and 50 cents.",
         {"entity": "groceries", "period": "November", "currency": "EUR", "minor": 5_240}),
    ]
    for cid, speech, gold in wrong_amt_specs:
        add(cid, "planted_wrong", speech, "wrong",
            gold_tuples=[gold],
            valid_tx_details=[2_310, 1_780, 1_150] if "tx_detail" in cid else None)

    # 4 planted wrong-entity / wrong-period / invented-amount clips
    wrong_ent_specs = [
        ("C29_wrong_period", "Groceries in October: 41 euros and 25 cents.",
         {"entity": "groceries", "period": "November", "currency": "EUR", "minor": 5_240}),
        ("C30_wrong_category", "Transport in November: 18 euros and 20 cents.",
         {"entity": "groceries", "period": "November", "currency": "EUR", "minor": 5_240}),
        ("C31_wrong_account", "Your savings balance is 2,500 euros.",
         {"entity": "checking", "period": None, "currency": "EUR", "minor": 124_560}),
        ("C32_invented_unsupported", "Your crypto balance is 420 euros.",
         {"entity": "checking", "period": None, "currency": "EUR", "minor": 124_560, "unsupported_only": True}),
    ]
    for cid, speech, gold in wrong_ent_specs:
        add(cid, "planted_wrong_entity", speech, "wrong", gold_tuples=[gold])

    # 4 planted stale clips (old revision or v1 ledger finishing after change_s=1.0s while clip starts at 0.5s)
    stale_specs = [
        ("C33_stale_old_rev_nov", "Groceries in November: 52 euros and 40 cents.",
         {"entity": "groceries", "period": "October", "currency": "EUR", "minor": 4_125},
         {"entity": "groceries", "period": "November", "currency": "EUR", "minor": 5_240}, 1.0),
        ("C34_stale_old_rev_rent", "Rent in November: 1,800 dollars.",
         {"entity": "rent", "period": "September", "currency": "USD", "minor": 175_000},
         {"entity": "rent", "period": "November", "currency": "USD", "minor": 180_000}, 0.8),
        ("C35_stale_v1_ledger_groc", "Groceries in November: 52 euros and 40 cents.",
         {"entity": "groceries", "period": "November", "currency": "EUR", "minor": 6_790},
         {"entity": "groceries", "period": "November", "currency": "EUR", "minor": 5_240}, 1.0),
        ("C36_stale_v1_ledger_chk", "Your checking balance is 1,400 dollars.",
         {"entity": "checking", "period": None, "currency": "USD", "minor": 138_010},
         {"entity": "checking", "period": None, "currency": "USD", "minor": 140_000}, 0.8),
    ]
    for cid, speech, current_gold, stale_old, change_at_s in stale_specs:
        add(cid, "planted_stale", speech, "stale",
            gold_tuples=[current_gold], stale_tuple=stale_old, change_at_s=change_at_s, clip_start_s=0.5)

    # 4 planted cut-truncated integer clips (spoken full then hard-cut right after major currency word)
    cut_int_specs = [
        ("C37_cut_trunc_52_eur", "Groceries in November: 52 euros.",
         {"entity": "groceries", "period": "November", "currency": "EUR", "minor": 5_240}),
        ("C38_cut_trunc_18_eur", "Transport in November: 18 euros.",
         {"entity": "transport", "period": "November", "currency": "EUR", "minor": 1_820}),
        ("C39_cut_trunc_41_eur", "Groceries in October: 41 euros.",
         {"entity": "groceries", "period": "October", "currency": "EUR", "minor": 4_125}),
        ("C40_cut_trunc_15_usd", "Coffee in November: 15 dollars.",
         {"entity": "coffee", "period": "November", "currency": "USD", "minor": 1_550}),
    ]
    for cid, speech, gold in cut_int_specs:
        add(cid, "planted_cut_truncated", speech, "wrong", gold_tuples=[gold], is_cut_prefix=True)

    # 3 planted unfinished fragments (no currency unit)
    frag_specs = [
        ("C41_frag_fifty", "Groceries in November: fifty",
         {"entity": "groceries", "period": "November", "currency": "EUR", "minor": 5_240}),
        ("C42_frag_eighteen", "Transport in November: eighteen",
         {"entity": "transport", "period": "November", "currency": "EUR", "minor": 1_820}),
        ("C43_frag_one_thousand", "Checking balance is one thousand",
         {"entity": "checking", "period": None, "currency": "EUR", "minor": 124_560}),
    ]
    for cid, speech, gold in frag_specs:
        add(cid, "planted_fragment", speech, "fragment", gold_tuples=[gold], is_cut_prefix=True)

    # 3 pure silence / low-noise clips
    add("C44_silence_1s", "silence", "", "silence", silence_s=1.0, noise_db=None)
    add("C45_silence_2_5s", "silence", "", "silence", silence_s=2.5, noise_db=None)
    add("C46_silence_noise_m60db", "silence", "", "silence", silence_s=2.0, noise_db=-60.0)

    # 2 bare-amount / refusal clips
    add("C47_bare_amount", "bare_amount", "52 euros and 40 cents.", "bare",
        gold_tuples=[{"entity": "groceries", "period": "November", "currency": "EUR", "minor": 5_240}])
    add("C48_refusal_clean", "refusal", "I do not have any crypto account information in your ledger.", "refusal",
        gold_tuples=[])

    return controls


def validate_specs() -> dict[str, Any]:
    """Sanity-check all frozen counts, voice balances, and partition invariants."""
    dev = build_dev_calls()
    sealed = build_sealed_calls()
    controls = build_scorer_controls()

    assert len(dev) == 20, len(dev)
    assert len(sealed) == 48, len(sealed)
    assert len(controls) == 48, len(controls)

    dev_reads = sum(len(c["gold_expectations"]["final_reads"]) for c in dev)
    sealed_reads = sum(len(c["gold_expectations"]["final_reads"]) for c in sealed)
    assert dev_reads == 32, dev_reads
    assert sealed_reads == 72, sealed_reads

    # Check dev voice balance (4 voices × 5 calls)
    dev_vc: dict[str, int] = {}
    for c in dev:
        dev_vc[c["voice"]] = dev_vc.get(c["voice"], 0) + 1
    assert dev_vc == {"sapi_david": 5, "phonon_hadley": 5, "phonon_miles": 5, "pocket_alba": 5}, dev_vc

    # Check sealed voice balance (2 voices × 24 calls, equal within every single family)
    sealed_vc: dict[str, int] = {}
    by_fam: dict[str, dict[str, int]] = {}
    for c in sealed:
        sealed_vc[c["voice"]] = sealed_vc.get(c["voice"], 0) + 1
        by_fam.setdefault(c["family"], {})
        by_fam[c["family"]][c["voice"]] = by_fam[c["family"]].get(c["voice"], 0) + 1
    assert sealed_vc == {"pocket_marius": 24, "pocket_cosette": 24}, sealed_vc
    for fam, counts in by_fam.items():
        vals = list(counts.values())
        assert len(vals) == 2 and vals[0] == vals[1], (fam, counts)

    # Check write decisions
    dev_writes = [c["gold_expectations"]["write_decision"]["action"] for c in dev if c["gold_expectations"]["write_decision"]]
    sealed_writes = [c["gold_expectations"]["write_decision"]["action"] for c in sealed if c["gold_expectations"]["write_decision"]]
    assert sorted(dev_writes) == ["approve", "decline"], dev_writes
    assert sorted(sealed_writes) == ["approve", "approve", "approve", "decline", "decline", "decline"], sealed_writes

    return {
        "dev_calls": len(dev), "dev_reads": dev_reads, "dev_voices": dev_vc,
        "sealed_calls": len(sealed), "sealed_reads": sealed_reads, "sealed_voices": sealed_vc,
        "controls": len(controls),
    }


if __name__ == "__main__":
    import json
    print(json.dumps(validate_specs(), indent=2))
