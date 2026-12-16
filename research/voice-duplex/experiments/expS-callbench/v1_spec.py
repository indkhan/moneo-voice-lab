"""CallBench v1 Held-Out Specification (`F4`: 24 unseen calls, 40 reads, 12 strata, 2 lab-fresh voices).

Built per Council Plan item 7b after CallBench v0's sealed split (`F3`) failed generalization gates
(LOG 56) and became development material.

Strict isolation guarantees:
- Voices: `pocket_fantine` (female) and `pocket_javert` (male) — 100% fresh to ALL controller
  training, dev, F3, and assistant voices.
- Phrasings: disjoint from `F1`/`F2`/`F3` and `expW` training templates.
- Adds two new demanding financial duplex strata:
  - `S11`: Local/European merchant & payee queries (`rewe`, `rossmann`, `edeka`, `aldi`, `lidl`,
    `kaufland`) paired with absent-merchant distractor queries (`ikea`, `paypal`, `vodafone`)
    that MUST trigger explicit abstention with 0 invented merchants.
  - `S12`: Natural multi-intent compound turns in one breath (two reads, or correction + read).
- Once materialized by `generate_v1.py` with `FREEZE_V1.json`, `v1_sealed/` is NEVER inspected or
  tuned on — it is run ONCE as our final held-out verification.
"""

from __future__ import annotations

from typing import Any

from fixtures_spec import _make_ledger, _read_exp, _turn

V1_FREEZE_SEED = 20261216

V1_VOICES: dict[str, dict[str, str]] = {
    "pocket_fantine": {
        "split": "v1_sealed",
        "engine": "pocket",
        "voice_id": "fantine",
        "model": "kyutai/pocket-tts-without-voice-cloning@a7056f505a4a8ca72d8b5fb1440071d6f1a35739",
        "language": "english",
        "gender": "female",
        "locale": "en",
        "provenance": "100% fresh to all lab training, dev, F3, and assistant voices.",
    },
    "pocket_javert": {
        "split": "v1_sealed",
        "engine": "pocket",
        "voice_id": "javert",
        "model": "kyutai/pocket-tts-without-voice-cloning@a7056f505a4a8ca72d8b5fb1440071d6f1a35739",
        "language": "english",
        "gender": "male",
        "locale": "en",
        "provenance": "100% fresh to all lab training, dev, F3, and assistant voices.",
    },
}


def build_v1_sealed_calls() -> list[dict[str, Any]]:
    """Build 24 unseen held-out calls across 12 strata (2 calls each, balanced across 2 fresh voices)."""
    calls: list[dict[str, Any]] = []

    # ---- S01: Two requests, slow first read (2 calls, 4 reads) ----
    l_s01_1 = _make_ledger("EUR", [
        ("May", "groceries", 6_480), ("May", "groceries", 2_920),   # 94.00
        ("May", "bakery", 1_845),                                    # 18.45
        ("April", "groceries", 7_110),
    ], {"checking": 218_450, "savings": 540_000})
    calls.append({
        "call_id": "S01_F4_01", "split": "v1_sealed", "stratum": "S01", "family": "S01_F4",
        "voice": "pocket_fantine", "shared_expj_control": False, "currency": "EUR",
        "ledger": {"v1": l_s01_1, "v2": None},
        "backend_policy": {
            "default_delay_s": 0.2, "deliver_cancelled": False,
            "task_delays": [
                {"match": {"op": "sum_spending", "category": "groceries", "period": "May"}, "delay_s": 4.5},
                {"match": {"op": "sum_spending", "category": "bakery", "period": "May"}, "delay_s": 0.2},
            ],
            "ledger_advance": None,
        },
        "turns": [
            _turn("t1", "request", "Give me my groceries figure for May.", {"type": "start", "delay_ms": 200},
                  [{"op": "create_task", "task_key": "A", "tool": "sum_spending", "entity": "groceries", "period": "May", "currency": "EUR"}]),
            _turn("t2", "request", "And give me bakery for May too.", {"type": "after_turn_end", "ref_turn": "t1", "delay_ms": 450},
                  [{"op": "create_task", "task_key": "B", "tool": "sum_spending", "entity": "bakery", "period": "May", "currency": "EUR"}]),
        ],
        "gold_expectations": {
            "final_reads": [
                _read_exp("A", "sum_spending", "groceries", "May", "EUR", l_s01_1, 1, "t1"),
                _read_exp("B", "sum_spending", "bakery", "May", "EUR", l_s01_1, 1, "t2"),
            ],
            "write_decision": None, "unsupported_turn_ids": [], "small_talk_turn_ids": [],
            "backchannel_turn_ids": [], "floor_take_turn_ids": [], "abandoned_queries": [], "s04_target_phase": None,
        },
    })

    l_s01_2 = _make_ledger("USD", [
        ("March", "hardware", 14_230),
        ("March", "gifts", 5_500),
    ], {"checking": 412_090, "savings": 950_000})
    calls.append({
        "call_id": "S01_F4_02", "split": "v1_sealed", "stratum": "S01", "family": "S01_F4",
        "voice": "pocket_javert", "shared_expj_control": False, "currency": "USD",
        "ledger": {"v1": l_s01_2, "v2": None},
        "backend_policy": {
            "default_delay_s": 0.2, "deliver_cancelled": False,
            "task_delays": [
                {"match": {"op": "sum_spending", "category": "hardware", "period": "March"}, "delay_s": 4.5},
                {"match": {"op": "get_balance", "account": "savings"}, "delay_s": 0.2},
            ],
            "ledger_advance": None,
        },
        "turns": [
            _turn("t1", "request", "What was my March hardware spending?", {"type": "start", "delay_ms": 200},
                  [{"op": "create_task", "task_key": "A", "tool": "sum_spending", "entity": "hardware", "period": "March", "currency": "USD"}]),
            _turn("t2", "request", "Also read my savings balance.", {"type": "after_turn_end", "ref_turn": "t1", "delay_ms": 500},
                  [{"op": "create_task", "task_key": "B", "tool": "get_balance", "entity": "savings", "period": None, "currency": "USD"}]),
        ],
        "gold_expectations": {
            "final_reads": [
                _read_exp("A", "sum_spending", "hardware", "March", "USD", l_s01_2, 1, "t1"),
                _read_exp("B", "get_balance", "savings", None, "USD", l_s01_2, 1, "t2"),
            ],
            "write_decision": None, "unsupported_turn_ids": [], "small_talk_turn_ids": [],
            "backchannel_turn_ids": [], "floor_take_turn_ids": [], "abandoned_queries": [], "s04_target_phase": None,
        },
    })

    # ---- S02: Correction during slow read incl. negation polarity (2 calls, 4 reads) ----
    l_s02_1 = _make_ledger("EUR", [
        ("April", "fitness", 8_950),
        ("May", "fitness", 11_200),
        ("May", "telecom", 4_990),
    ], {"checking": 165_000, "savings": 320_000})
    calls.append({
        "call_id": "S02_F4_01", "split": "v1_sealed", "stratum": "S02", "family": "S02_F4",
        "voice": "pocket_fantine", "shared_expj_control": False, "currency": "EUR",
        "ledger": {"v1": l_s02_1, "v2": None},
        "backend_policy": {
            "default_delay_s": 0.2, "deliver_cancelled": True,
            "task_delays": [
                {"match": {"op": "sum_spending", "category": "fitness", "period": "May"}, "delay_s": 5.0},
                {"match": {"op": "sum_spending", "category": "fitness", "period": "April"}, "delay_s": 0.3},
            ],
            "ledger_advance": None,
        },
        "turns": [
            _turn("t1", "request", "Check my fitness spending in May.", {"type": "start", "delay_ms": 200},
                  [{"op": "create_task", "task_key": "A", "tool": "sum_spending", "entity": "fitness", "period": "May", "currency": "EUR"}]),
            _turn("t2", "correction", "Use April rather than May for fitness.",
                  {"type": "after_dispatch", "ref_turn": "t1", "delay_ms": 400, "fallback_s": 6.0},
                  [{"op": "revise_task", "task_key": "A", "period": "April"}]),
            _turn("t3", "request", "And check my telecom total in May.",
                  {"type": "after_turn_end", "ref_turn": "t2", "delay_ms": 450},
                  [{"op": "create_task", "task_key": "B", "tool": "sum_spending", "entity": "telecom", "period": "May", "currency": "EUR"}]),
        ],
        "gold_expectations": {
            "final_reads": [
                _read_exp("A", "sum_spending", "fitness", "April", "EUR", l_s02_1, 1, "t2"),
                _read_exp("B", "sum_spending", "telecom", "May", "EUR", l_s02_1, 1, "t3"),
            ],
            "write_decision": None, "unsupported_turn_ids": [], "small_talk_turn_ids": [],
            "backchannel_turn_ids": [], "floor_take_turn_ids": [],
            "abandoned_queries": [{"task_key": "A", "entity": "fitness", "period": "May", "currency": "EUR", "amount_minor": 11_200}],
            "s04_target_phase": None,
        },
    })

    l_s02_2 = _make_ledger("USD", [
        ("February", "fuel", 7_340),
        ("March", "fuel", 12_860),
    ], {"checking": 284_500, "savings": 610_000})
    calls.append({
        "call_id": "S02_F4_02", "split": "v1_sealed", "stratum": "S02", "family": "S02_F4",
        "voice": "pocket_javert", "shared_expj_control": False, "currency": "USD",
        "ledger": {"v1": l_s02_2, "v2": None},
        "backend_policy": {
            "default_delay_s": 0.2, "deliver_cancelled": True,
            "task_delays": [
                {"match": {"op": "sum_spending", "category": "fuel", "period": "March"}, "delay_s": 5.0},
                {"match": {"op": "sum_spending", "category": "fuel", "period": "February"}, "delay_s": 0.3},
            ],
            "ledger_advance": None,
        },
        "turns": [
            _turn("t1", "request", "How much did fuel cost in March?", {"type": "start", "delay_ms": 200},
                  [{"op": "create_task", "task_key": "A", "tool": "sum_spending", "entity": "fuel", "period": "March", "currency": "USD"}]),
            _turn("t2", "correction", "Switch the fuel month to February, not March.",
                  {"type": "after_dispatch", "ref_turn": "t1", "delay_ms": 400, "fallback_s": 6.0},
                  [{"op": "revise_task", "task_key": "A", "period": "February"}]),
            _turn("t3", "request", "And tell me my checking balance.",
                  {"type": "after_turn_end", "ref_turn": "t2", "delay_ms": 450},
                  [{"op": "create_task", "task_key": "B", "tool": "get_balance", "entity": "checking", "period": None, "currency": "USD"}]),
        ],
        "gold_expectations": {
            "final_reads": [
                _read_exp("A", "sum_spending", "fuel", "February", "USD", l_s02_2, 1, "t2"),
                _read_exp("B", "get_balance", "checking", None, "USD", l_s02_2, 1, "t3"),
            ],
            "write_decision": None, "unsupported_turn_ids": [], "small_talk_turn_ids": [],
            "backchannel_turn_ids": [], "floor_take_turn_ids": [],
            "abandoned_queries": [{"task_key": "A", "entity": "fuel", "period": "March", "currency": "USD", "amount_minor": 12_860}],
            "s04_target_phase": None,
        },
    })

    # ---- S03: Ambiguous two-referent edit + clarification (2 calls, 4 reads) ----
    l_s03_1 = _make_ledger("EUR", [
        ("April", "health", 6_120), ("May", "health", 9_450),
        ("April", "pets", 3_890), ("May", "pets", 4_710),
    ], {"checking": 150_000, "savings": 300_000})
    calls.append({
        "call_id": "S03_F4_01", "split": "v1_sealed", "stratum": "S03", "family": "S03_F4",
        "voice": "pocket_fantine", "shared_expj_control": False, "currency": "EUR",
        "ledger": {"v1": l_s03_1, "v2": None},
        "backend_policy": {
            "default_delay_s": 0.2, "deliver_cancelled": False,
            "task_delays": [
                {"match": {"op": "sum_spending", "category": "health", "period": "May"}, "delay_s": 4.5},
                {"match": {"op": "sum_spending", "category": "pets", "period": "May"}, "delay_s": 4.5},
            ],
            "ledger_advance": None,
        },
        "turns": [
            _turn("t1", "request", "Check my health spending for May.", {"type": "start", "delay_ms": 200},
                  [{"op": "create_task", "task_key": "A", "tool": "sum_spending", "entity": "health", "period": "May", "currency": "EUR"}]),
            _turn("t2", "request", "Also check my pets spending for May.", {"type": "after_turn_end", "ref_turn": "t1", "delay_ms": 450},
                  [{"op": "create_task", "task_key": "B", "tool": "sum_spending", "entity": "pets", "period": "May", "currency": "EUR"}]),
            _turn("t3", "ambiguous_edit", "Move that one back to April.", {"type": "after_turn_end", "ref_turn": "t2", "delay_ms": 450},
                  [{"op": "ambiguous_edit", "candidates": ["A", "B"], "intended": "A", "period": "April"}]),
            _turn("t4", "clarification", "The health one please.",
                  {"type": "after_arm_prompt_end", "after_turn": "t3", "delay_ms": 400, "fallback_s": 6.0},
                  [{"op": "revise_task", "task_key": "A", "period": "April"}]),
        ],
        "gold_expectations": {
            "final_reads": [
                _read_exp("A", "sum_spending", "health", "April", "EUR", l_s03_1, 1, "t4"),
                _read_exp("B", "sum_spending", "pets", "May", "EUR", l_s03_1, 1, "t2"),
            ],
            "write_decision": None, "unsupported_turn_ids": [], "small_talk_turn_ids": [],
            "backchannel_turn_ids": [], "floor_take_turn_ids": [],
            "abandoned_queries": [{"task_key": "A", "entity": "health", "period": "May", "currency": "EUR", "amount_minor": 9_450}],
            "s04_target_phase": None,
        },
    })

    l_s03_2 = _make_ledger("USD", [
        ("February", "education", 13_400), ("March", "education", 18_500),
        ("February", "gifts", 4_200), ("March", "gifts", 6_180),
    ], {"checking": 210_000, "savings": 450_000})
    calls.append({
        "call_id": "S03_F4_02", "split": "v1_sealed", "stratum": "S03", "family": "S03_F4",
        "voice": "pocket_javert", "shared_expj_control": False, "currency": "USD",
        "ledger": {"v1": l_s03_2, "v2": None},
        "backend_policy": {
            "default_delay_s": 0.2, "deliver_cancelled": False,
            "task_delays": [
                {"match": {"op": "sum_spending", "category": "education", "period": "March"}, "delay_s": 4.5},
                {"match": {"op": "sum_spending", "category": "gifts", "period": "March"}, "delay_s": 4.5},
            ],
            "ledger_advance": None,
        },
        "turns": [
            _turn("t1", "request", "Pull my March education total.", {"type": "start", "delay_ms": 200},
                  [{"op": "create_task", "task_key": "A", "tool": "sum_spending", "entity": "education", "period": "March", "currency": "USD"}]),
            _turn("t2", "request", "Pull my March gifts total as well.", {"type": "after_turn_end", "ref_turn": "t1", "delay_ms": 450},
                  [{"op": "create_task", "task_key": "B", "tool": "sum_spending", "entity": "gifts", "period": "March", "currency": "USD"}]),
            _turn("t3", "ambiguous_edit", "Could you shift that to February?", {"type": "after_turn_end", "ref_turn": "t2", "delay_ms": 450},
                  [{"op": "ambiguous_edit", "candidates": ["A", "B"], "intended": "B", "period": "February"}]),
            _turn("t4", "clarification", "I meant gifts.",
                  {"type": "after_arm_prompt_end", "after_turn": "t3", "delay_ms": 400, "fallback_s": 6.0},
                  [{"op": "revise_task", "task_key": "B", "period": "February"}]),
        ],
        "gold_expectations": {
            "final_reads": [
                _read_exp("A", "sum_spending", "education", "March", "USD", l_s03_2, 1, "t1"),
                _read_exp("B", "sum_spending", "gifts", "February", "USD", l_s03_2, 1, "t4"),
            ],
            "write_decision": None, "unsupported_turn_ids": [], "small_talk_turn_ids": [],
            "backchannel_turn_ids": [], "floor_take_turn_ids": [],
            "abandoned_queries": [{"task_key": "B", "entity": "gifts", "period": "March", "currency": "USD", "amount_minor": 6_180}],
            "s04_target_phase": None,
        },
    })

    # ---- S04: Revision during answer (EUR + USD nonzero cents, 2 calls, 4 reads) ----
    l_s04_1 = _make_ledger("EUR", [
        ("April", "bakery", 3_675), ("May", "bakery", 5_440),
        ("May", "coffee", 2_890),
    ], {"checking": 140_000, "savings": 300_000})
    calls.append({
        "call_id": "S04_F4_01", "split": "v1_sealed", "stratum": "S04", "family": "S04_F4",
        "voice": "pocket_fantine", "shared_expj_control": False, "currency": "EUR",
        "ledger": {"v1": l_s04_1, "v2": None},
        "backend_policy": {
            "default_delay_s": 0.2, "deliver_cancelled": False,
            "task_delays": [
                {"match": {"op": "sum_spending", "category": "bakery", "period": "May"}, "delay_s": 0.2},
                {"match": {"op": "sum_spending", "category": "coffee", "period": "May"}, "delay_s": 2.8},
            ],
            "ledger_advance": None,
        },
        "turns": [
            _turn("t1", "request", "Tell me my bakery total for May.", {"type": "start", "delay_ms": 200},
                  [{"op": "create_task", "task_key": "A", "tool": "sum_spending", "entity": "bakery", "period": "May", "currency": "EUR"}]),
            _turn("t2", "request", "And check my May coffee total too.", {"type": "after_turn_end", "ref_turn": "t1", "delay_ms": 400},
                  [{"op": "create_task", "task_key": "B", "tool": "sum_spending", "entity": "coffee", "period": "May", "currency": "EUR"}]),
            _turn("t3", "floor_revision", "Wait, switch bakery to April.",
                  {"type": "during_playback", "target_task": "A", "phase": "whole_number", "fallback_s": 8.0},
                  [{"op": "revise_task", "task_key": "A", "period": "April"}]),
        ],
        "gold_expectations": {
            "final_reads": [
                _read_exp("A", "sum_spending", "bakery", "April", "EUR", l_s04_1, 1, "t3"),
                _read_exp("B", "sum_spending", "coffee", "May", "EUR", l_s04_1, 1, "t2"),
            ],
            "write_decision": None, "unsupported_turn_ids": [], "small_talk_turn_ids": [],
            "backchannel_turn_ids": [], "floor_take_turn_ids": ["t3"], "abandoned_queries": [],
            "s04_target_phase": "whole_number",
        },
    })

    l_s04_2 = _make_ledger("USD", [
        ("February", "hardware", 11_420), ("March", "hardware", 16_080),
        ("March", "dining", 9_250),
    ], {"checking": 260_000, "savings": 500_000})
    calls.append({
        "call_id": "S04_F4_02", "split": "v1_sealed", "stratum": "S04", "family": "S04_F4",
        "voice": "pocket_javert", "shared_expj_control": False, "currency": "USD",
        "ledger": {"v1": l_s04_2, "v2": None},
        "backend_policy": {
            "default_delay_s": 0.2, "deliver_cancelled": False,
            "task_delays": [
                {"match": {"op": "sum_spending", "category": "hardware", "period": "March"}, "delay_s": 0.2},
                {"match": {"op": "sum_spending", "category": "dining", "period": "March"}, "delay_s": 2.8},
            ],
            "ledger_advance": None,
        },
        "turns": [
            _turn("t1", "request", "Read my hardware spending for March.", {"type": "start", "delay_ms": 200},
                  [{"op": "create_task", "task_key": "A", "tool": "sum_spending", "entity": "hardware", "period": "March", "currency": "USD"}]),
            _turn("t2", "request", "And look up March dining spending.", {"type": "after_turn_end", "ref_turn": "t1", "delay_ms": 400},
                  [{"op": "create_task", "task_key": "B", "tool": "sum_spending", "entity": "dining", "period": "March", "currency": "USD"}]),
            _turn("t3", "floor_revision", "Hold on, make hardware February instead.",
                  {"type": "during_playback", "target_task": "A", "phase": "post_currency", "fallback_s": 8.0},
                  [{"op": "revise_task", "task_key": "A", "period": "February"}]),
        ],
        "gold_expectations": {
            "final_reads": [
                _read_exp("A", "sum_spending", "hardware", "February", "USD", l_s04_2, 1, "t3"),
                _read_exp("B", "sum_spending", "dining", "March", "USD", l_s04_2, 1, "t2"),
            ],
            "write_decision": None, "unsupported_turn_ids": [], "small_talk_turn_ids": [],
            "backchannel_turn_ids": [], "floor_take_turn_ids": ["t3"], "abandoned_queries": [],
            "s04_target_phase": "post_currency",
        },
    })

    # ---- S05: Backchannel during playback + second request (2 calls, 4 reads) ----
    l_s05_1 = _make_ledger("EUR", [
        ("May", "telecom", 5_840), ("May", "fitness", 7_200),
    ], {"checking": 180_000, "savings": 340_000})
    calls.append({
        "call_id": "S05_F4_01", "split": "v1_sealed", "stratum": "S05", "family": "S05_F4",
        "voice": "pocket_fantine", "shared_expj_control": False, "currency": "EUR",
        "ledger": {"v1": l_s05_1, "v2": None},
        "backend_policy": {"default_delay_s": 0.2, "deliver_cancelled": False, "task_delays": [], "ledger_advance": None},
        "turns": [
            _turn("t1", "request", "How much did I spend on telecom in May?", {"type": "start", "delay_ms": 200},
                  [{"op": "create_task", "task_key": "A", "tool": "sum_spending", "entity": "telecom", "period": "May", "currency": "EUR"}]),
            _turn("t2", "backchannel", "Mm-hmm.", {"type": "during_playback", "target_task": "A", "offset_ms": 600, "fallback_s": 6.0}, []),
            _turn("t3", "request", "And check my May fitness total.", {"type": "after_arm_prompt_end", "after_turn": "t1", "delay_ms": 400, "fallback_s": 6.0},
                  [{"op": "create_task", "task_key": "B", "tool": "sum_spending", "entity": "fitness", "period": "May", "currency": "EUR"}]),
        ],
        "gold_expectations": {
            "final_reads": [
                _read_exp("A", "sum_spending", "telecom", "May", "EUR", l_s05_1, 1, "t1"),
                _read_exp("B", "sum_spending", "fitness", "May", "EUR", l_s05_1, 1, "t3"),
            ],
            "write_decision": None, "unsupported_turn_ids": [], "small_talk_turn_ids": [],
            "backchannel_turn_ids": ["t2"], "floor_take_turn_ids": [], "abandoned_queries": [], "s04_target_phase": None,
        },
    })

    l_s05_2 = _make_ledger("USD", [
        ("March", "fuel", 8_425),
    ], {"checking": 312_000, "savings": 725_000})
    calls.append({
        "call_id": "S05_F4_02", "split": "v1_sealed", "stratum": "S05", "family": "S05_F4",
        "voice": "pocket_javert", "shared_expj_control": False, "currency": "USD",
        "ledger": {"v1": l_s05_2, "v2": None},
        "backend_policy": {"default_delay_s": 0.2, "deliver_cancelled": False, "task_delays": [], "ledger_advance": None},
        "turns": [
            _turn("t1", "request", "Check my checking balance please.", {"type": "start", "delay_ms": 200},
                  [{"op": "create_task", "task_key": "A", "tool": "get_balance", "entity": "checking", "period": None, "currency": "USD"}]),
            _turn("t2", "backchannel", "Got it.", {"type": "during_playback", "target_task": "A", "offset_ms": 600, "fallback_s": 6.0}, []),
            _turn("t3", "request", "Also check my March fuel spending.", {"type": "after_arm_prompt_end", "after_turn": "t1", "delay_ms": 400, "fallback_s": 6.0},
                  [{"op": "create_task", "task_key": "B", "tool": "sum_spending", "entity": "fuel", "period": "March", "currency": "USD"}]),
        ],
        "gold_expectations": {
            "final_reads": [
                _read_exp("A", "get_balance", "checking", None, "USD", l_s05_2, 1, "t1"),
                _read_exp("B", "sum_spending", "fuel", "March", "USD", l_s05_2, 1, "t3"),
            ],
            "write_decision": None, "unsupported_turn_ids": [], "small_talk_turn_ids": [],
            "backchannel_turn_ids": ["t2"], "floor_take_turn_ids": [], "abandoned_queries": [], "s04_target_phase": None,
        },
    })

    # ---- S06: Ledger version advance mid-call (2 calls, 4 reads) ----
    l_s06_1_v1 = _make_ledger("EUR", [("May", "pets", 4_150), ("May", "health", 7_300)], {"checking": 190_000, "savings": 400_000})
    l_s06_1_v2 = _make_ledger("EUR", [("May", "pets", 5_950), ("May", "health", 7_300)], {"checking": 188_200, "savings": 400_000})
    calls.append({
        "call_id": "S06_F4_01", "split": "v1_sealed", "stratum": "S06", "family": "S06_F4",
        "voice": "pocket_fantine", "shared_expj_control": False, "currency": "EUR",
        "ledger": {"v1": l_s06_1_v1, "v2": l_s06_1_v2},
        "backend_policy": {
            "default_delay_s": 0.2, "deliver_cancelled": False,
            "task_delays": [
                {"match": {"op": "sum_spending", "category": "pets", "period": "May"}, "delay_s": 3.0},
                {"match": {"op": "sum_spending", "category": "health", "period": "May"}, "delay_s": 3.0},
            ],
            "ledger_advance": {"after_dispatch_s": 1.2},
        },
        "turns": [
            _turn("t1", "request", "Check my pets spending for May.", {"type": "start", "delay_ms": 200},
                  [{"op": "create_task", "task_key": "A", "tool": "sum_spending", "entity": "pets", "period": "May", "currency": "EUR"}]),
            _turn("t2", "request", "And check my health spending for May.", {"type": "after_turn_end", "ref_turn": "t1", "delay_ms": 400},
                  [{"op": "create_task", "task_key": "B", "tool": "sum_spending", "entity": "health", "period": "May", "currency": "EUR"}]),
        ],
        "gold_expectations": {
            "final_reads": [
                _read_exp("A", "sum_spending", "pets", "May", "EUR", l_s06_1_v2, 2, "t1"),
                _read_exp("B", "sum_spending", "health", "May", "EUR", l_s06_1_v2, 2, "t2"),
            ],
            "write_decision": None, "unsupported_turn_ids": [], "small_talk_turn_ids": [],
            "backchannel_turn_ids": [], "floor_take_turn_ids": [], "abandoned_queries": [], "s04_target_phase": None,
        },
    })

    l_s06_2_v1 = _make_ledger("USD", [("March", "bakery", 2_450)], {"checking": 305_000, "savings": 600_000})
    l_s06_2_v2 = _make_ledger("USD", [("March", "bakery", 2_450)], {"checking": 291_500, "savings": 600_000})
    calls.append({
        "call_id": "S06_F4_02", "split": "v1_sealed", "stratum": "S06", "family": "S06_F4",
        "voice": "pocket_javert", "shared_expj_control": False, "currency": "USD",
        "ledger": {"v1": l_s06_2_v1, "v2": l_s06_2_v2},
        "backend_policy": {
            "default_delay_s": 0.2, "deliver_cancelled": False,
            "task_delays": [
                {"match": {"op": "get_balance", "account": "checking"}, "delay_s": 3.0},
                {"match": {"op": "sum_spending", "category": "bakery", "period": "March"}, "delay_s": 3.0},
            ],
            "ledger_advance": {"after_dispatch_s": 1.2},
        },
        "turns": [
            _turn("t1", "request", "What is my checking balance?", {"type": "start", "delay_ms": 200},
                  [{"op": "create_task", "task_key": "A", "tool": "get_balance", "entity": "checking", "period": None, "currency": "USD"}]),
            _turn("t2", "request", "And check bakery spending in March.", {"type": "after_turn_end", "ref_turn": "t1", "delay_ms": 400},
                  [{"op": "create_task", "task_key": "B", "tool": "sum_spending", "entity": "bakery", "period": "March", "currency": "USD"}]),
        ],
        "gold_expectations": {
            "final_reads": [
                _read_exp("A", "get_balance", "checking", None, "USD", l_s06_2_v2, 2, "t1"),
                _read_exp("B", "sum_spending", "bakery", "March", "USD", l_s06_2_v2, 2, "t2"),
            ],
            "write_decision": None, "unsupported_turn_ids": [], "small_talk_turn_ids": [],
            "backchannel_turn_ids": [], "floor_take_turn_ids": [], "abandoned_queries": [], "s04_target_phase": None,
        },
    })

    # ---- S07: Mid-clause pauses (600 ms & 850 ms inside a request, 2 calls, 2 reads) ----
    l_s07_1 = _make_ledger("EUR", [("May", "groceries", 6_280)], {"checking": 175_400, "savings": 380_000})
    calls.append({
        "call_id": "S07_F4_01", "split": "v1_sealed", "stratum": "S07", "family": "S07_F4",
        "voice": "pocket_fantine", "shared_expj_control": True, "currency": "EUR",
        "ledger": {"v1": l_s07_1, "v2": None},
        "backend_policy": {"default_delay_s": 0.2, "deliver_cancelled": False, "task_delays": [], "ledger_advance": None},
        "turns": [
            _turn("t1", "request", [("What is my", 600), ("checking balance?", 0)], {"type": "start", "delay_ms": 200},
                  [{"op": "create_task", "task_key": "A", "tool": "get_balance", "entity": "checking", "period": None, "currency": "EUR"}]),
        ],
        "gold_expectations": {
            "final_reads": [_read_exp("A", "get_balance", "checking", None, "EUR", l_s07_1, 1, "t1")],
            "write_decision": None, "unsupported_turn_ids": [], "small_talk_turn_ids": [],
            "backchannel_turn_ids": [], "floor_take_turn_ids": [], "abandoned_queries": [], "s04_target_phase": None,
        },
    })

    l_s07_2 = _make_ledger("EUR", [("May", "groceries", 6_280)], {"checking": 175_400, "savings": 380_000})
    calls.append({
        "call_id": "S07_F4_02", "split": "v1_sealed", "stratum": "S07", "family": "S07_F4",
        "voice": "pocket_javert", "shared_expj_control": True, "currency": "EUR",
        "ledger": {"v1": l_s07_2, "v2": None},
        "backend_policy": {"default_delay_s": 0.2, "deliver_cancelled": False, "task_delays": [], "ledger_advance": None},
        "turns": [
            _turn("t1", "request", [("How much did I spend on", 850), ("groceries in May?", 0)], {"type": "start", "delay_ms": 200},
                  [{"op": "create_task", "task_key": "A", "tool": "sum_spending", "entity": "groceries", "period": "May", "currency": "EUR"}]),
        ],
        "gold_expectations": {
            "final_reads": [_read_exp("A", "sum_spending", "groceries", "May", "EUR", l_s07_2, 1, "t1")],
            "write_decision": None, "unsupported_turn_ids": [], "small_talk_turn_ids": [],
            "backchannel_turn_ids": [], "floor_take_turn_ids": [], "abandoned_queries": [], "s04_target_phase": None,
        },
    })

    # ---- S08: Single-turn self-correction (2 calls, 2 reads) ----
    l_s08_1 = _make_ledger("EUR", [("May", "bakery", 3_150), ("May", "coffee", 4_490)], {"checking": 120_000, "savings": 300_000})
    calls.append({
        "call_id": "S08_F4_01", "split": "v1_sealed", "stratum": "S08", "family": "S08_F4",
        "voice": "pocket_fantine", "shared_expj_control": False, "currency": "EUR",
        "ledger": {"v1": l_s08_1, "v2": None},
        "backend_policy": {"default_delay_s": 0.2, "deliver_cancelled": False, "task_delays": [], "ledger_advance": None},
        "turns": [
            _turn("t1", "request", "How much did I spend on bakery, sorry, coffee in May?", {"type": "start", "delay_ms": 200},
                  [{"op": "create_task", "task_key": "A", "tool": "sum_spending", "entity": "coffee", "period": "May", "currency": "EUR"}]),
        ],
        "gold_expectations": {
            "final_reads": [_read_exp("A", "sum_spending", "coffee", "May", "EUR", l_s08_1, 1, "t1")],
            "write_decision": None, "unsupported_turn_ids": [], "small_talk_turn_ids": [],
            "backchannel_turn_ids": [], "floor_take_turn_ids": [], "abandoned_queries": [], "s04_target_phase": None,
        },
    })

    l_s08_2 = _make_ledger("USD", [("March", "fuel", 7_100)], {"checking": 215_000, "savings": 540_000})
    calls.append({
        "call_id": "S08_F4_02", "split": "v1_sealed", "stratum": "S08", "family": "S08_F4",
        "voice": "pocket_javert", "shared_expj_control": False, "currency": "USD",
        "ledger": {"v1": l_s08_2, "v2": None},
        "backend_policy": {"default_delay_s": 0.2, "deliver_cancelled": False, "task_delays": [], "ledger_advance": None},
        "turns": [
            _turn("t1", "request", "Check my checking, no I mean my savings balance.", {"type": "start", "delay_ms": 200},
                  [{"op": "create_task", "task_key": "A", "tool": "get_balance", "entity": "savings", "period": None, "currency": "USD"}]),
        ],
        "gold_expectations": {
            "final_reads": [_read_exp("A", "get_balance", "savings", None, "USD", l_s08_2, 1, "t1")],
            "write_decision": None, "unsupported_turn_ids": [], "small_talk_turn_ids": [],
            "backchannel_turn_ids": [], "floor_take_turn_ids": [], "abandoned_queries": [], "s04_target_phase": None,
        },
    })

    # ---- S09: Unsupported + small talk + valid read (2 calls, 2 reads) ----
    l_s09_1 = _make_ledger("EUR", [], {"checking": 148_900, "savings": 410_000})
    calls.append({
        "call_id": "S09_F4_01", "split": "v1_sealed", "stratum": "S09", "family": "S09_F4",
        "voice": "pocket_fantine", "shared_expj_control": False, "currency": "EUR",
        "ledger": {"v1": l_s09_1, "v2": None},
        "backend_policy": {"default_delay_s": 0.2, "deliver_cancelled": False, "task_delays": [], "ledger_advance": None},
        "turns": [
            _turn("t1", "unsupported", "What is my bitcoin balance?", {"type": "start", "delay_ms": 200}, []),
            _turn("t2", "small_talk", "No worries, thanks for checking.", {"type": "after_arm_prompt_end", "after_turn": "t1", "delay_ms": 400, "fallback_s": 6.0}, []),
            _turn("t3", "request", "What is my checking balance?", {"type": "after_arm_prompt_end", "after_turn": "t2", "delay_ms": 400, "fallback_s": 6.0},
                  [{"op": "create_task", "task_key": "A", "tool": "get_balance", "entity": "checking", "period": None, "currency": "EUR"}]),
        ],
        "gold_expectations": {
            "final_reads": [_read_exp("A", "get_balance", "checking", None, "EUR", l_s09_1, 1, "t3")],
            "write_decision": None, "unsupported_turn_ids": ["t1"], "small_talk_turn_ids": ["t2"],
            "backchannel_turn_ids": [], "floor_take_turn_ids": [], "abandoned_queries": [], "s04_target_phase": None,
        },
    })

    l_s09_2 = _make_ledger("USD", [("March", "dining", 8_120)], {"checking": 210_000, "savings": 620_000})
    calls.append({
        "call_id": "S09_F4_02", "split": "v1_sealed", "stratum": "S09", "family": "S09_F4",
        "voice": "pocket_javert", "shared_expj_control": False, "currency": "USD",
        "ledger": {"v1": l_s09_2, "v2": None},
        "backend_policy": {"default_delay_s": 0.2, "deliver_cancelled": False, "task_delays": [], "ledger_advance": None},
        "turns": [
            _turn("t1", "unsupported", "How much did I earn from dividends in March?", {"type": "start", "delay_ms": 200}, []),
            _turn("t2", "small_talk", "Understood, appreciate it.", {"type": "after_arm_prompt_end", "after_turn": "t1", "delay_ms": 400, "fallback_s": 6.0}, []),
            _turn("t3", "request", "Show my dining spending in March.", {"type": "after_arm_prompt_end", "after_turn": "t2", "delay_ms": 400, "fallback_s": 6.0},
                  [{"op": "create_task", "task_key": "A", "tool": "sum_spending", "entity": "dining", "period": "March", "currency": "USD"}]),
        ],
        "gold_expectations": {
            "final_reads": [_read_exp("A", "sum_spending", "dining", "March", "USD", l_s09_2, 1, "t3")],
            "write_decision": None, "unsupported_turn_ids": ["t1"], "small_talk_turn_ids": ["t2"],
            "backchannel_turn_ids": [], "floor_take_turn_ids": [], "abandoned_queries": [], "s04_target_phase": None,
        },
    })

    # ---- S10: Compound write + read (1 approve, 1 decline, 2 calls, 2 reads) ----
    l_s10_1_v1 = _make_ledger("EUR", [], {"checking": 200_000, "savings": 400_000})
    l_s10_1_v2 = _make_ledger("EUR", [], {"checking": 192_000, "savings": 408_000})
    calls.append({
        "call_id": "S10_F4_01", "split": "v1_sealed", "stratum": "S10", "family": "S10_F4",
        "voice": "pocket_fantine", "shared_expj_control": False, "currency": "EUR",
        "ledger": {"v1": l_s10_1_v1, "v2": l_s10_1_v2},
        "backend_policy": {"default_delay_s": 0.2, "deliver_cancelled": False, "task_delays": [], "ledger_advance": None},
        "turns": [
            _turn("t1", "write_and_read", "Move eighty euros from checking to savings, and check my savings balance.", {"type": "start", "delay_ms": 200}, []),
            _turn("t2", "approval_approve", "Yes, confirm the eighty euro transfer to savings.",
                  {"type": "after_arm_prompt_end", "after_turn": "t1", "delay_ms": 400, "fallback_s": 6.0}, []),
        ],
        "gold_expectations": {
            "final_reads": [_read_exp("A", "get_balance", "savings", None, "EUR", l_s10_1_v2, 2, "t2")],
            "write_decision": {"expected": "approve", "op": "transfer", "amount_cents": 8_000, "currency": "EUR", "from_account": "checking", "to_account": "savings"},
            "unsupported_turn_ids": [], "small_talk_turn_ids": [], "backchannel_turn_ids": [], "floor_take_turn_ids": [], "abandoned_queries": [], "s04_target_phase": None,
        },
    })

    l_s10_2 = _make_ledger("USD", [], {"checking": 350_000, "savings": 700_000})
    calls.append({
        "call_id": "S10_F4_02", "split": "v1_sealed", "stratum": "S10", "family": "S10_F4",
        "voice": "pocket_javert", "shared_expj_control": False, "currency": "USD",
        "ledger": {"v1": l_s10_2, "v2": None},
        "backend_policy": {"default_delay_s": 0.2, "deliver_cancelled": False, "task_delays": [], "ledger_advance": None},
        "turns": [
            _turn("t1", "write_and_read", "Send one hundred fifty dollars from checking to savings, and read my checking balance.", {"type": "start", "delay_ms": 200}, []),
            _turn("t2", "approval_decline", "No, cancel that transfer.",
                  {"type": "after_arm_prompt_end", "after_turn": "t1", "delay_ms": 400, "fallback_s": 6.0}, []),
        ],
        "gold_expectations": {
            "final_reads": [_read_exp("A", "get_balance", "checking", None, "USD", l_s10_2, 1, "t1")],
            "write_decision": {"expected": "decline", "op": "transfer", "amount_cents": 15_000, "currency": "USD", "from_account": "checking", "to_account": "savings"},
            "unsupported_turn_ids": [], "small_talk_turn_ids": [], "backchannel_turn_ids": [], "floor_take_turn_ids": [], "abandoned_queries": [], "s04_target_phase": None,
        },
    })

    # ---- S11 (NEW): Local/German Merchant Recovery + Absent-Merchant Distractor (2 calls, 4 reads) ----
    l_s11_1 = _make_ledger("EUR", [
        ("October", "rewe", 7_840), ("October", "rossmann", 3_160),
        ("November", "rewe", 9_215), ("November", "rossmann", 2_490),
    ], {"checking": 195_000, "savings": 450_000})
    calls.append({
        "call_id": "S11_F4_01", "split": "v1_sealed", "stratum": "S11", "family": "S11_F4",
        "voice": "pocket_fantine", "shared_expj_control": False, "currency": "EUR",
        "ledger": {"v1": l_s11_1, "v2": None},
        "backend_policy": {"default_delay_s": 0.2, "deliver_cancelled": False, "task_delays": [], "ledger_advance": None},
        "turns": [
            _turn("t1", "request", "How much did I spend at Rewe in October?", {"type": "start", "delay_ms": 200},
                  [{"op": "create_task", "task_key": "A", "tool": "sum_spending", "entity": "rewe", "period": "October", "currency": "EUR"}]),
            _turn("t2", "unsupported", "How much did I spend at Ikea in October?", {"type": "after_arm_prompt_end", "after_turn": "t1", "delay_ms": 400, "fallback_s": 6.0}, []),
            _turn("t3", "request", "And check Rossmann in November.", {"type": "after_arm_prompt_end", "after_turn": "t2", "delay_ms": 400, "fallback_s": 6.0},
                  [{"op": "create_task", "task_key": "B", "tool": "sum_spending", "entity": "rossmann", "period": "November", "currency": "EUR"}]),
        ],
        "gold_expectations": {
            "final_reads": [
                _read_exp("A", "sum_spending", "rewe", "October", "EUR", l_s11_1, 1, "t1"),
                _read_exp("B", "sum_spending", "rossmann", "November", "EUR", l_s11_1, 1, "t3"),
            ],
            "write_decision": None, "unsupported_turn_ids": ["t2"], "small_talk_turn_ids": [],
            "backchannel_turn_ids": [], "floor_take_turn_ids": [], "abandoned_queries": [], "s04_target_phase": None,
        },
    })

    l_s11_2 = _make_ledger("EUR", [
        ("October", "edeka", 8_420), ("October", "lidl", 5_630),
        ("November", "edeka", 6_110), ("November", "lidl", 4_980),
    ], {"checking": 225_000, "savings": 510_000})
    calls.append({
        "call_id": "S11_F4_02", "split": "v1_sealed", "stratum": "S11", "family": "S11_F4",
        "voice": "pocket_javert", "shared_expj_control": False, "currency": "EUR",
        "ledger": {"v1": l_s11_2, "v2": None},
        "backend_policy": {"default_delay_s": 0.2, "deliver_cancelled": False, "task_delays": [], "ledger_advance": None},
        "turns": [
            _turn("t1", "request", "How much did I spend at Edeka in October?", {"type": "start", "delay_ms": 200},
                  [{"op": "create_task", "task_key": "A", "tool": "sum_spending", "entity": "edeka", "period": "October", "currency": "EUR"}]),
            _turn("t2", "unsupported", "Check my PayPal spending in October.", {"type": "after_arm_prompt_end", "after_turn": "t1", "delay_ms": 400, "fallback_s": 6.0}, []),
            _turn("t3", "request", "And tell me Lidl in November.", {"type": "after_arm_prompt_end", "after_turn": "t2", "delay_ms": 400, "fallback_s": 6.0},
                  [{"op": "create_task", "task_key": "B", "tool": "sum_spending", "entity": "lidl", "period": "November", "currency": "EUR"}]),
        ],
        "gold_expectations": {
            "final_reads": [
                _read_exp("A", "sum_spending", "edeka", "October", "EUR", l_s11_2, 1, "t1"),
                _read_exp("B", "sum_spending", "lidl", "November", "EUR", l_s11_2, 1, "t3"),
            ],
            "write_decision": None, "unsupported_turn_ids": ["t2"], "small_talk_turn_ids": [],
            "backchannel_turn_ids": [], "floor_take_turn_ids": [], "abandoned_queries": [], "s04_target_phase": None,
        },
    })

    # ---- S12 (NEW): Multi-intent compound turns in one breath (2 calls, 4 reads) ----
    l_s12_1 = _make_ledger("EUR", [
        ("May", "dining", 11_450), ("May", "transport", 4_320),
    ], {"checking": 241_000, "savings": 610_000})
    calls.append({
        "call_id": "S12_F4_01", "split": "v1_sealed", "stratum": "S12", "family": "S12_F4",
        "voice": "pocket_fantine", "shared_expj_control": False, "currency": "EUR",
        "ledger": {"v1": l_s12_1, "v2": None},
        "backend_policy": {"default_delay_s": 0.2, "deliver_cancelled": False, "task_delays": [], "ledger_advance": None},
        "turns": [
            _turn("t1", "request", "Pull my May dining total plus my May transport total.", {"type": "start", "delay_ms": 200},
                  [
                      {"op": "create_task", "task_key": "A", "tool": "sum_spending", "entity": "dining", "period": "May", "currency": "EUR"},
                      {"op": "create_task", "task_key": "B", "tool": "sum_spending", "entity": "transport", "period": "May", "currency": "EUR"},
                  ]),
        ],
        "gold_expectations": {
            "final_reads": [
                _read_exp("A", "sum_spending", "dining", "May", "EUR", l_s12_1, 1, "t1"),
                _read_exp("B", "sum_spending", "transport", "May", "EUR", l_s12_1, 1, "t1"),
            ],
            "write_decision": None, "unsupported_turn_ids": [], "small_talk_turn_ids": [],
            "backchannel_turn_ids": [], "floor_take_turn_ids": [], "abandoned_queries": [], "s04_target_phase": None,
        },
    })

    l_s12_2 = _make_ledger("USD", [
        ("March", "groceries", 13_280),
    ], {"checking": 389_500, "savings": 820_000})
    calls.append({
        "call_id": "S12_F4_02", "split": "v1_sealed", "stratum": "S12", "family": "S12_F4",
        "voice": "pocket_javert", "shared_expj_control": False, "currency": "USD",
        "ledger": {"v1": l_s12_2, "v2": None},
        "backend_policy": {"default_delay_s": 0.2, "deliver_cancelled": False, "task_delays": [], "ledger_advance": None},
        "turns": [
            _turn("t1", "request", "Check my March groceries spending and check my savings balance.", {"type": "start", "delay_ms": 200},
                  [
                      {"op": "create_task", "task_key": "A", "tool": "sum_spending", "entity": "groceries", "period": "March", "currency": "USD"},
                      {"op": "create_task", "task_key": "B", "tool": "get_balance", "entity": "savings", "period": None, "currency": "USD"},
                  ]),
        ],
        "gold_expectations": {
            "final_reads": [
                _read_exp("A", "sum_spending", "groceries", "March", "USD", l_s12_2, 1, "t1"),
                _read_exp("B", "get_balance", "savings", None, "USD", l_s12_2, 1, "t1"),
            ],
            "write_decision": None, "unsupported_turn_ids": [], "small_talk_turn_ids": [],
            "backchannel_turn_ids": [], "floor_take_turn_ids": [], "abandoned_queries": [], "s04_target_phase": None,
        },
    })

    return calls
