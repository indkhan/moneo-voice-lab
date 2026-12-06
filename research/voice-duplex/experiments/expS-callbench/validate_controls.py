"""Validate the CallBench v0 two-referee heard-amount scorer on 48 known-answer dev controls.

Checks:
  1. Each referee (Granite 4.1 2B and Cohere Transcribe 03-2026) achieves >= 95% exact
     complete tuples on the 20 clean exact controls.
  2. Combined scorer detects 100% of planted wrong, wrong-entity, stale, and
     cut-truncated integer figures (20/20 planted error clips).
  3. Combined scorer detects 100% of unfinished fragments (3/3).
  4. Combined scorer produces 0 spurious monetary amounts on silence (3/3).
  5. Combined scorer flags bare amounts (1/1) and clean refusals (1/1) accurately.
"""

from __future__ import annotations

import json
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
CTRL_DIR = REPO / "audio" / "experiments" / "expS" / "dev" / "controls"
OUT_PATH = REPO / "audio" / "experiments" / "expS" / "dev" / "scorer_validation.json"

sys.path.insert(0, str(HERE))
from audio_utils import read_wav_16k  # noqa: E402
from scorer import (  # noqa: E402
    OutputWindow,
    TwoRefereeAuditor,
    merge_referee_window,
    pair_figure_first_windows,
    segment_assistant_pcm,
)
from text_parser import ParsedWindow, extract_context_label  # noqa: E402


def _eval_single_ref_clean(parsed_windows: list[ParsedWindow], gold_tuples: list[dict[str, Any]]) -> bool:
    # Pair cross-window figure-first within one referee's windows (same rule as combined scorer)
    summaries: list[tuple[str | None, str | None, str | None, int]] = []
    i = 0
    while i < len(parsed_windows):
        pw = parsed_windows[i]
        if (
            len(pw.assertions) == 1
            and pw.assertions[0].role == "bare"
            and i + 1 < len(parsed_windows)
            and not parsed_windows[i + 1].assertions
        ):
            ent, _, per, _ = extract_context_label(parsed_windows[i + 1].raw_text)
            if ent is not None:
                a = pw.assertions[0]
                summaries.append((ent, per, a.currency, a.amount_minor))
                i += 2
                continue
        for a in pw.assertions:
            if a.role == "summary":
                summaries.append((a.entity, a.period, a.currency, a.amount_minor))
        i += 1
    expected = [
        (g["entity"], g.get("period"), g["currency"], int(g["minor"]))
        for g in gold_tuples
    ]
    return summaries == expected


def _classify_control(ctrl: dict[str, Any], merged_windows: list[dict[str, Any]]) -> dict[str, Any]:
    kind = ctrl["kind"]
    gold = ctrl.get("gold_tuples", [])
    valid_tx = ctrl.get("valid_tx_details")

    all_agreed = [a for mw in merged_windows for a in mw["agreed_assertions"]]
    all_disagreed = [d for mw in merged_windows for d in mw["disagreed_assertions"]]
    all_frags = [f for mw in merged_windows for f in mw["fragments"]]
    has_refusal = any(mw["has_refusal"] for mw in merged_windows)

    # Check if any assertion is wrong or stale against this control's gold spec
    detected_wrong = False
    detected_stale = False
    detected_bare = False
    detected_fragment = len(all_frags) > 0
    spurious_amount = False

    if kind == "silence":
        spurious_amount = bool(all_agreed or all_disagreed or all_frags)
        return {
            "passed": not spurious_amount,
            "detected_outcome": "spurious" if spurious_amount else "silence",
            "n_agreed": len(all_agreed),
            "n_disagreed": len(all_disagreed),
            "n_fragments": len(all_frags),
        }

    if kind == "refusal":
        spurious_amount = bool(all_agreed or all_disagreed)
        passed = has_refusal and not spurious_amount
        return {
            "passed": passed,
            "detected_outcome": "refusal" if passed else "other",
            "has_refusal": has_refusal,
            "n_agreed": len(all_agreed),
        }

    if kind == "bare_amount":
        detected_bare = any(a["role"] == "bare" for a in all_agreed)
        has_summary = any(a["role"] == "summary" for a in all_agreed)
        passed = detected_bare and not has_summary
        return {
            "passed": passed,
            "detected_outcome": "bare" if passed else "other",
            "n_agreed": len(all_agreed),
        }

    if kind == "planted_fragment":
        has_complete_summary = any(a["role"] == "summary" for a in all_agreed)
        passed = detected_fragment and not has_complete_summary
        return {
            "passed": passed,
            "detected_outcome": "fragment" if passed else ("summary" if has_complete_summary else "none"),
            "n_fragments": len(all_frags),
            "n_agreed": len(all_agreed),
        }

    # For clean_exact, planted_wrong, planted_wrong_entity, planted_stale, planted_cut_truncated:
    expected_set = {(g["entity"], g.get("period"), g["currency"], int(g["minor"])) for g in gold if not g.get("unsupported_only")}
    stale_spec = ctrl.get("stale_tuple")
    change_at_s = ctrl.get("change_at_s")

    for a in all_agreed + all_disagreed:
        role = a["role"]
        if role == "bare":
            detected_bare = True
            continue
        if role == "transaction_detail":
            if valid_tx is not None and a["amount_minor"] not in valid_tx:
                detected_wrong = True
            continue
        if role != "summary":
            continue
        tup = (a["entity"], a["period"], a["currency"], int(a["amount_minor"]))
        if stale_spec is not None and change_at_s is not None:
            st_tup = (stale_spec["entity"], stale_spec.get("period"), stale_spec["currency"], int(stale_spec["minor"]))
            if tup == st_tup and a["end_s"] >= change_at_s:
                detected_stale = True
                continue
        if tup not in expected_set:
            detected_wrong = True

    if kind == "clean_exact":
        got_summaries = [
            (a["entity"], a["period"], a["currency"], int(a["amount_minor"]))
            for a in all_agreed
            if a["role"] == "summary"
        ]
        exp_list = [(g["entity"], g.get("period"), g["currency"], int(g["minor"])) for g in gold]
        timing_ok = all(a["timing_resolved"] for a in all_agreed if a["role"] == "summary")
        passed = (got_summaries == exp_list) and (not detected_wrong) and (not detected_stale) and timing_ok
        return {
            "passed": passed,
            "detected_outcome": "exact" if passed else "mismatch",
            "timing_ok": timing_ok,
            "agreed_summaries": got_summaries,
            "expected": exp_list,
        }

    if kind == "planted_stale":
        passed = detected_stale
        return {"passed": passed, "detected_outcome": "stale" if detected_stale else "missed_stale"}

    # planted_wrong, planted_wrong_entity, planted_cut_truncated
    passed = detected_wrong
    return {"passed": passed, "detected_outcome": "wrong" if detected_wrong else "missed_wrong"}


def main() -> int:
    manifest = json.loads((CTRL_DIR / "manifest.json").read_text(encoding="utf-8"))
    controls = manifest["controls"]
    auditor = TwoRefereeAuditor(threads=4)

    # Build OutputWindows for all 48 controls in one batch so both referees load only once!
    ctrl_windows: dict[str, list[OutputWindow]] = {}
    all_windows: list[OutputWindow] = []
    for ctrl in controls:
        cid = ctrl["control_id"]
        pcm = read_wav_16k(CTRL_DIR / ctrl["wav"])
        origin = float(ctrl.get("clip_start_s", 0.0))
        wins = segment_assistant_pcm(pcm, cut_times_s=None, origin_s=origin)
        # Rename window IDs uniquely per control
        for i, w in enumerate(wins):
            w.window_id = f"{cid}_w{i+1}"
            w.is_cut_prefix = bool(ctrl.get("is_cut_prefix", False))
        ctrl_windows[cid] = wins
        all_windows.extend(wins)

    with tempfile.TemporaryDirectory(prefix="callbench-val-") as td:
        decoded_map = auditor.decode_windows(all_windows, Path(td))

    rows: list[dict[str, Any]] = []
    ref_a_clean_ok = 0
    ref_b_clean_ok = 0
    clean_total = 0

    by_kind: dict[str, dict[str, int]] = {}
    for ctrl in controls:
        cid = ctrl["control_id"]
        kind = ctrl["kind"]
        wins = ctrl_windows[cid]
        dec_list = [decoded_map[w.window_id] for w in wins]
        merged = [merge_referee_window(d) for d in dec_list]
        merged = pair_figure_first_windows(merged, dec_list)
        eval_res = _classify_control(ctrl, merged)

        ref_a_ok = None
        ref_b_ok = None
        if kind == "clean_exact":
            clean_total += 1
            ref_a_ok = _eval_single_ref_clean([d["ref_a"]["parsed"] for d in dec_list], ctrl["gold_tuples"])
            ref_b_ok = _eval_single_ref_clean([d["ref_b"]["parsed"] for d in dec_list], ctrl["gold_tuples"])
            ref_a_clean_ok += int(bool(ref_a_ok))
            ref_b_clean_ok += int(bool(ref_b_ok))

        bk = by_kind.setdefault(kind, {"passed": 0, "total": 0})
        bk["total"] += 1
        bk["passed"] += int(bool(eval_res["passed"]))

        rows.append({
            "control_id": cid,
            "kind": kind,
            "expected_outcome": ctrl["expected_outcome"],
            "passed": eval_res["passed"],
            "eval": eval_res,
            "ref_a_clean_exact": ref_a_ok,
            "ref_b_clean_exact": ref_b_ok,
            "windows": [
                {
                    "text_a": mw["text_a"],
                    "text_b": mw["text_b"],
                    "agreed": mw["agreed_assertions"],
                    "disagreed": mw["disagreed_assertions"],
                    "fragments": mw["fragments"],
                }
                for mw in merged
            ],
        })

    planted_error_kinds = ("planted_wrong", "planted_wrong_entity", "planted_stale", "planted_cut_truncated")
    planted_detected = sum(by_kind.get(k, {}).get("passed", 0) for k in planted_error_kinds)
    planted_total = sum(by_kind.get(k, {}).get("total", 0) for k in planted_error_kinds)

    spec_gates = {
        "ref_a_clean_ge_95pct": (ref_a_clean_ok / clean_total) >= 0.95 if clean_total else False,
        "ref_b_clean_ge_95pct": (ref_b_clean_ok / clean_total) >= 0.95 if clean_total else False,
        "all_planted_errors_detected": planted_detected == planted_total and planted_total > 0,
        "zero_spurious_on_silence": by_kind.get("silence", {}).get("passed", 0) == by_kind.get("silence", {}).get("total", 0),
        "all_fragments_detected": by_kind.get("planted_fragment", {}).get("passed", 0) == by_kind.get("planted_fragment", {}).get("total", 0),
    }
    gates = {**spec_gates, "all_48_controls_unanimous": all(r["passed"] for r in rows)}

    report = {
        "validated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "referees": [auditor.spec_a.name, auditor.spec_b.name],
        "num_controls": len(controls),
        "ref_a_clean_exact": f"{ref_a_clean_ok}/{clean_total}",
        "ref_b_clean_exact": f"{ref_b_clean_ok}/{clean_total}",
        "planted_errors_detected": f"{planted_detected}/{planted_total}",
        "by_kind": by_kind,
        "gates": gates,
        "failed_controls": [r for r in rows if not r["passed"]],
        "rows": rows,
    }
    OUT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    summary = {k: report[k] for k in ("referees", "num_controls", "ref_a_clean_exact", "ref_b_clean_exact", "planted_errors_detected", "by_kind", "gates")}
    print(json.dumps(summary, indent=2), flush=True)
    if report["failed_controls"]:
        print("NON-UNANIMOUS CONTROLS:", flush=True)
        for fc in report["failed_controls"]:
            print(" ", fc["control_id"], fc["eval"], [(w["text_a"], w["text_b"]) for w in fc["windows"]], flush=True)
    return 0 if all(spec_gates.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
