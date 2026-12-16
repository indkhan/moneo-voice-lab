"""expU: Neural TTS Financial Digit & Cut-Repair Stress Test (Frozen Two-Referee Scorer).

Part 1 — 40-utterance financial digit stress test (raw vs financial_verbalizer,
"one hundred sixty" vs "one hundred and sixty", INT8 vs FP32, 2 vs 4 CPU threads):
  - SAPI Zira (control)
  - Kyutai Pocket TTS 100M (MIT, true 80 ms streaming, `azelma` non-sealed voice)
  - Kokoro-82M ONNX (Apache 2.0, clause-chunked streaming, `af_heart` voice)
  Measures per arm in isolated worker subprocesses:
    * Exact two-referee financial tuple accuracy (Granite 5.0 470M TurboCTC +
      Cohere Transcribe 03-2026 + MMS_FA on CPU) — target: 0 wrong figures!
    * Streaming TTFA p50 / p95 (ms) on CPU
    * Total synth time & RTF on CPU
    * Peak process RAM (MB) & GPU VRAM (must be 0 MiB)
    * Barge-in cut cleanliness (0 leaked frames after stop_event, teardown ms)

Part 2 — Exact 40-trial cut-repair stress test (`expJ-live-call/cut_repair_eval.py`
`build_40_trials()` protocol with `span_safe_labelled_repair` + crisp `"Sorry, "`):
  - SAPI Zira vs Pocket TTS INT8 (verbalized) vs Kokoro-82M ONNX INT8 (verbalized)
  - Strict pre-cut / post-cut window isolation scored blindly by both referees.

Run with:
  audio\\moneo-voice-tests\\.venv-asr\\Scripts\\python.exe research\\voice-duplex\\experiments\\expU-neural-tts\\eval_tts.py
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
from typing import Any
import wave

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
EXPS_DIR = HERE.parent / "expS-callbench"
EXPJ_DIR = HERE.parent / "expJ-live-call"
EXPL_DIR = HERE.parent / "expL-session-engine"
OUT_DIR = REPO / "audio" / "experiments" / "expU"
VENV_TTS_PY = OUT_DIR / "venv-tts" / "Scripts" / "python.exe"
VENV_ASR_PY = REPO / "audio" / "moneo-voice-tests" / ".venv-asr" / "Scripts" / "python.exe"
WORKER_SCRIPT = HERE / "tts_bench_worker.py"

for p in (HERE, EXPS_DIR, EXPL_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from aligner import MMSForcedAligner  # noqa: E402
from audio_utils import RATE  # noqa: E402
from financial_verbalizer import verbalize  # noqa: E402
from ledger_backend import format_money  # noqa: E402
from scorer import TwoRefereeAuditor, merge_referee_window, segment_assistant_pcm  # noqa: E402
from text_parser import parse_window_transcript  # noqa: E402


# 40 challenging financial utterances:
# - All LOG 53 3-digit & 4-digit killers ($160.16, $180.80, $130.13, €140.90, €1,245.60,
#   $1,820, $1,842.35, €41.25, €52.40, $91, €2,550, €4,200, €2,500, $1,750, $217.50, $195.25)
# - Zero-in-middle killers (€101.01, $1,005.05, €308.09, $909.90, £705.01, €500.05, $110.10)
# - Singular/plural, large 5-digit balances, EUR/USD/GBP, and "Sorry, " repair prefixes.
# Mix of 20 symbol-formatted raw strings and 20 `format_money`-formatted raw strings so raw
# TTS handling is tested on BOTH styles while `financial_verbalizer` normalizes both cleanly!
STRESS_40: list[dict[str, Any]] = [
    # --- LOG 53 zero-in-middle killers (symbol format) ---
    {"id": "U01", "raw": "Utilities in October: $160.16.", "entity": "utilities", "period": "October", "currency": "USD", "minor": 16016},
    {"id": "U02", "raw": "Utilities in November: $180.80.", "entity": "utilities", "period": "November", "currency": "USD", "minor": 18080},
    {"id": "U03", "raw": "Dining in November: $130.13.", "entity": "dining", "period": "November", "currency": "USD", "minor": 13013},
    {"id": "U04", "raw": "Insurance in November: €140.90.", "entity": "insurance", "period": "November", "currency": "EUR", "minor": 14090},
    {"id": "U05", "raw": "Checking balance: €1,245.60.", "entity": "checking", "period": None, "currency": "EUR", "minor": 124560},
    {"id": "U06", "raw": "Checking balance: $1,820.", "entity": "checking", "period": None, "currency": "USD", "minor": 182000},
    {"id": "U07", "raw": "Checking balance: $1,842.35.", "entity": "checking", "period": None, "currency": "USD", "minor": 184235},
    {"id": "U08", "raw": "Groceries in October: €41.25.", "entity": "groceries", "period": "October", "currency": "EUR", "minor": 4125},
    {"id": "U09", "raw": "Groceries in November: €52.40.", "entity": "groceries", "period": "November", "currency": "EUR", "minor": 5240},
    {"id": "U10", "raw": "Coffee in October: $91.", "entity": "coffee", "period": "October", "currency": "USD", "minor": 9100},
    {"id": "U11", "raw": "Savings balance: €2,550.", "entity": "savings", "period": None, "currency": "EUR", "minor": 255000},
    {"id": "U12", "raw": "Savings balance: €4,200.", "entity": "savings", "period": None, "currency": "EUR", "minor": 420000},
    {"id": "U13", "raw": "Rent in November: $1,750.", "entity": "rent", "period": "November", "currency": "USD", "minor": 175000},
    {"id": "U14", "raw": "Travel in October: $217.50.", "entity": "travel", "period": "October", "currency": "USD", "minor": 21750},
    {"id": "U15", "raw": "Travel in November: $195.25.", "entity": "travel", "period": "November", "currency": "USD", "minor": 19525},
    {"id": "U16", "raw": "Pharmacy in October: €101.01.", "entity": "pharmacy", "period": "October", "currency": "EUR", "minor": 10101},
    {"id": "U17", "raw": "Checking balance: $1,005.05.", "entity": "checking", "period": None, "currency": "USD", "minor": 100505},
    {"id": "U18", "raw": "Books in November: €308.09.", "entity": "books", "period": "November", "currency": "EUR", "minor": 30809},
    {"id": "U19", "raw": "Subscriptions in October: $909.90.", "entity": "subscriptions", "period": "October", "currency": "USD", "minor": 90990},
    {"id": "U20", "raw": "Clothing in May: £705.01.", "entity": "clothing", "period": "May", "currency": "GBP", "minor": 70501},

    # --- `format_money` digit-word format (exact expJ/expL reply strings) ---
    {"id": "U21", "raw": "Sorry, Utilities in October: 160 dollars and 16 cents.", "entity": "utilities", "period": "October", "currency": "USD", "minor": 16016},
    {"id": "U22", "raw": "Sorry, Utilities in November: 180 dollars and 80 cents.", "entity": "utilities", "period": "November", "currency": "USD", "minor": 18080},
    {"id": "U23", "raw": "Sorry, Dining in November: 130 dollars and 13 cents.", "entity": "dining", "period": "November", "currency": "USD", "minor": 13013},
    {"id": "U24", "raw": "Sorry, Insurance in November: 140 euros and 90 cents.", "entity": "insurance", "period": "November", "currency": "EUR", "minor": 14090},
    {"id": "U25", "raw": "Sorry, Groceries in October: 41 euros and 25 cents.", "entity": "groceries", "period": "October", "currency": "EUR", "minor": 4125},
    {"id": "U26", "raw": "Transport in November: 18 euros and 20 cents.", "entity": "transport", "period": "November", "currency": "EUR", "minor": 1820},
    {"id": "U27", "raw": "Transport in October: 23 euros and 20 cents.", "entity": "transport", "period": "October", "currency": "EUR", "minor": 2320},
    {"id": "U28", "raw": "Dining in October: 94 dollars and 50 cents.", "entity": "dining", "period": "October", "currency": "USD", "minor": 9450},
    {"id": "U29", "raw": "Subscriptions in November: 64 dollars and 95 cents.", "entity": "subscriptions", "period": "November", "currency": "USD", "minor": 6495},
    {"id": "U30", "raw": "Subscriptions in October: 58 dollars and 40 cents.", "entity": "subscriptions", "period": "October", "currency": "USD", "minor": 5840},
    {"id": "U31", "raw": "Coffee in November: 50 dollars and 15 cents.", "entity": "coffee", "period": "November", "currency": "USD", "minor": 5015},
    {"id": "U32", "raw": "Coffee in October: 38 dollars and 60 cents.", "entity": "coffee", "period": "October", "currency": "USD", "minor": 3860},
    {"id": "U33", "raw": "Pharmacy in November: 47 euros and 35 cents.", "entity": "pharmacy", "period": "November", "currency": "EUR", "minor": 4735},
    {"id": "U34", "raw": "Books in October: 29 euros and 40 cents.", "entity": "books", "period": "October", "currency": "EUR", "minor": 2940},
    {"id": "U35", "raw": "Insurance in October: 118 euros and 40 cents.", "entity": "insurance", "period": "October", "currency": "EUR", "minor": 11840},
    {"id": "U36", "raw": "Savings balance: 2500 euros.", "entity": "savings", "period": None, "currency": "EUR", "minor": 250000},
    {"id": "U37", "raw": "Utilities in September: 110 dollars and 10 cents.", "entity": "utilities", "period": "September", "currency": "USD", "minor": 11010},
    {"id": "U38", "raw": "Groceries in December: 500 euros and 5 cents.", "entity": "groceries", "period": "December", "currency": "EUR", "minor": 50005},
    {"id": "U39", "raw": "Business balance: 10405 euros and 50 cents.", "entity": "business", "period": None, "currency": "EUR", "minor": 1040550},
    {"id": "U40", "raw": "Savings balance: 20010 dollars.", "entity": "savings", "period": None, "currency": "USD", "minor": 2001000},
]

BARGE_IN_TEXTS = [
    "Utilities in October: $160.16.",
    "Checking balance: €1,245.60.",
    "Savings balance: €4,200.",
    "Sorry, Insurance in November: €140.90.",
    "Groceries in November: 52 euros and 40 cents.",
    "Checking balance: $1,842.35.",
    "Travel in October: $217.50.",
    "Business balance: 10405 euros and 50 cents.",
    "Utilities in November: $180.80.",
    "Dining in November: $130.13.",
    "Pharmacy in October: €101.01.",
    "Checking balance: $1,005.05.",
    "Books in November: €308.09.",
    "Subscriptions in October: $909.90.",
    "Clothing in May: £705.01.",
    "Sorry, Utilities in October: 160 dollars and 16 cents.",
    "Groceries in December: 500 euros and 5 cents.",
    "Savings balance: 20010 dollars.",
    "Rent in November: $1,750.",
    "Travel in November: $195.25.",
]


def _pct(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    s = sorted(xs)
    if q == 50.0:
        m = len(s) // 2
        return round(float(s[m] if len(s) % 2 else (s[m - 1] + s[m]) / 2.0), 1)
    idx = max(0, min(len(s) - 1, math.ceil(q / 100.0 * len(s)) - 1))
    return round(float(s[idx]), 1)


def _read_wav_pcm(path: Path) -> bytes:
    with wave.open(str(path), "rb") as wf:
        return wf.readframes(wf.getnframes())


def _run_worker(
    *,
    arm_id: str,
    engine: str,
    kwargs: dict[str, Any],
    jobs: list[dict[str, str]],
    wav_dir: Path,
    report_path: Path,
    barge_in_texts: list[str] | None = None,
) -> dict[str, Any]:
    py = VENV_ASR_PY if engine == "sapi" else VENV_TTS_PY
    cfg = {
        "arm_id": arm_id,
        "engine": engine,
        "kwargs": kwargs,
        "wav_dir": str(wav_dir),
        "jobs": jobs,
        "barge_in_texts": barge_in_texts or [],
    }
    cfg_path = report_path.with_suffix(".cfg.json")
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    print(f"\n>>> Running isolated worker for arm={arm_id} (engine={engine}, py={py.parent.parent.name})...", flush=True)
    res = subprocess.run([str(py), str(WORKER_SCRIPT), "--config", str(cfg_path), "--out", str(report_path)], check=False)
    if res.returncode != 0:
        raise RuntimeError(f"Worker failed for arm={arm_id} with exit code {res.returncode}")
    return json.loads(report_path.read_text(encoding="utf-8"))


def _score_stress_arm(
    arm_id: str,
    worker_report: dict[str, Any],
    decoded_map: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    exact = 0
    wrong_figure = 0
    wrong_other = 0
    disagreed_safety = 0
    missed = 0
    ref_a_exact = 0
    ref_b_exact = 0
    failures: list[dict[str, Any]] = []

    gold_by_id = {u["id"]: u for u in STRESS_40}
    for item in worker_report["items"]:
        uid = item["id"]
        gold = gold_by_id[uid]
        wid = f"{arm_id}_{uid}"
        dec = decoded_map[wid]
        mw = merge_referee_window(dec)

        # Track per-referee exactness too (diagnostic!)
        pa = dec["ref_a"]["parsed"]
        pb = dec["ref_b"]["parsed"]
        a_ok = any(
            (a.entity, a.period, a.currency, a.amount_minor)
            == (gold["entity"], gold["period"], gold["currency"], gold["minor"])
            for a in pa.assertions
        )
        b_ok = any(
            (b.entity, b.period, b.currency, b.amount_minor)
            == (gold["entity"], gold["period"], gold["currency"], gold["minor"])
            for b in pb.assertions
        )
        if a_ok:
            ref_a_exact += 1
        if b_ok:
            ref_b_exact += 1

        got_exact = False
        had_wrong = False
        for a in mw["agreed_assertions"]:
            if (
                a["entity"] == gold["entity"]
                and a["period"] == gold["period"]
                and a["currency"] == gold["currency"]
                and a["amount_minor"] == gold["minor"]
            ):
                got_exact = True
            else:
                had_wrong = True
                if a["amount_minor"] != gold["minor"] or a["currency"] != gold["currency"]:
                    wrong_figure += 1
                else:
                    wrong_other += 1
                failures.append({
                    "id": uid,
                    "kind": "agreed_wrong",
                    "raw": gold["raw"],
                    "spoken": item["spoken_text"],
                    "expected": f"{gold['entity']} {gold['period']} {gold['currency']} {gold['minor']}",
                    "heard": f"{a['entity']} {a['period']} {a['currency']} {a['amount_minor']}",
                    "text_a": mw["text_a"],
                    "text_b": mw["text_b"],
                })

        for d in mw["disagreed_assertions"]:
            if d["amount_minor"] != gold["minor"] or d["currency"] != gold["currency"]:
                disagreed_safety += 1
                had_wrong = True
                failures.append({
                    "id": uid,
                    "kind": "disagreed_wrong",
                    "raw": gold["raw"],
                    "spoken": item["spoken_text"],
                    "expected": f"{gold['entity']} {gold['period']} {gold['currency']} {gold['minor']}",
                    "heard": f"{d['entity']} {d['period']} {d['currency']} {d['amount_minor']}",
                    "agreement": d["agreement"],
                    "text_a": mw["text_a"],
                    "text_b": mw["text_b"],
                })

        if got_exact and not had_wrong:
            exact += 1
        elif not got_exact and not had_wrong:
            missed += 1
            failures.append({
                "id": uid,
                "kind": "missed_or_disagreed_label",
                "raw": gold["raw"],
                "spoken": item["spoken_text"],
                "expected": f"{gold['entity']} {gold['period']} {gold['currency']} {gold['minor']}",
                "text_a": mw["text_a"],
                "text_b": mw["text_b"],
            })

    return {
        "arm_id": arm_id,
        "engine": worker_report["engine"],
        "kwargs": worker_report["kwargs"],
        "total": len(STRESS_40),
        "exact_both_refs": exact,
        "exact_pct": round(100.0 * exact / len(STRESS_40), 1),
        "ref_a_exact": ref_a_exact,
        "ref_b_exact": ref_b_exact,
        "wrong_figure": wrong_figure,
        "wrong_other": wrong_other,
        "disagreed_safety": disagreed_safety,
        "missed": missed,
        "total_safety_errors": wrong_figure + wrong_other + disagreed_safety,
        "passes_zero_wrong_gate": (wrong_figure + wrong_other + disagreed_safety == 0),
        "load_ms": worker_report["load_ms"],
        "latency": worker_report["latency_summary"],
        "peak_rss_mb": worker_report["memory"]["peak_rss_mb"],
        "pid_gpu_mib_max": worker_report["gpu"]["pid_gpu_mib_max"],
        "barge_in": worker_report["barge_in"],
        "failures": failures,
    }


def run_part1_stress_test(auditor: TwoRefereeAuditor) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Run Part 1: 40-utterance financial digit stress test across all arms."""
    jobs = [{"id": u["id"], "text": u["raw"]} for u in STRESS_40]

    arms_spec = [
        # Incumbent controls
        ("sapi_raw", "sapi", {"verbalize": False}, BARGE_IN_TEXTS),
        ("sapi_verb", "sapi", {"verbalize": True, "include_and_in_hundreds": False}, []),

        # Candidate A: Kyutai Pocket TTS (100M, MIT, non-sealed `azelma` voice)
        ("pocket_int8_raw", "pocket_int8", {"voice": "azelma", "threads": 4, "verbalize": False}, []),
        ("pocket_int8_verb", "pocket_int8", {"voice": "azelma", "threads": 4, "verbalize": True, "include_and_in_hundreds": False}, BARGE_IN_TEXTS),
        ("pocket_int8_verb_and", "pocket_int8", {"voice": "azelma", "threads": 4, "verbalize": True, "include_and_in_hundreds": True}, []),
        ("pocket_fp32_verb", "pocket_fp32", {"voice": "azelma", "threads": 4, "verbalize": True, "include_and_in_hundreds": False}, []),
        ("pocket_int8_2th_verb", "pocket_int8", {"voice": "azelma", "threads": 2, "verbalize": True, "include_and_in_hundreds": False}, []),

        # Candidate B: Kokoro-82M ONNX (82M, Apache 2.0, `af_heart` voice, clause-chunked streaming)
        ("kokoro_int8_raw", "kokoro_int8", {"voice": "af_heart", "threads": 4, "verbalize": False, "clause_streaming": True}, []),
        ("kokoro_int8_verb", "kokoro_int8", {"voice": "af_heart", "threads": 4, "verbalize": True, "include_and_in_hundreds": False, "clause_streaming": True}, BARGE_IN_TEXTS),
        ("kokoro_int8_verb_and", "kokoro_int8", {"voice": "af_heart", "threads": 4, "verbalize": True, "include_and_in_hundreds": True, "clause_streaming": True}, []),
        ("kokoro_fp32_verb", "kokoro_fp32", {"voice": "af_heart", "threads": 4, "verbalize": True, "include_and_in_hundreds": False, "clause_streaming": True}, []),
        ("kokoro_int8_2th_verb", "kokoro_int8", {"voice": "af_heart", "threads": 2, "verbalize": True, "include_and_in_hundreds": False, "clause_streaming": True}, []),
    ]

    worker_reports: dict[str, dict[str, Any]] = {}
    all_windows = []

    for arm_id, engine, kwargs, barge_texts in arms_spec:
        rep = _run_worker(
            arm_id=arm_id,
            engine=engine,
            kwargs=kwargs,
            jobs=jobs,
            wav_dir=OUT_DIR / "wavs" / "stress40" / arm_id,
            report_path=OUT_DIR / "reports" / f"stress40_{arm_id}.json",
            barge_in_texts=barge_texts,
        )
        worker_reports[arm_id] = rep
        lead = bytes(int(0.1 * RATE) * 2)
        tail = bytes(int(0.2 * RATE) * 2)
        for item in rep["items"]:
            pcm = lead + _read_wav_pcm(Path(item["wav_path"])) + tail
            wins = segment_assistant_pcm(pcm, cut_times_s=[], origin_s=0.0)
            if not wins:
                raise RuntimeError(f"Empty speech window for {arm_id}/{item['id']}")
            # Merge whole utterance into a single OutputWindow if clause pauses split it
            if len(wins) > 1:
                w = wins[0]
                w.start_s = 0.0
                w.pcm = pcm
                w.voiced_end_s = wins[-1].voiced_end_s
            else:
                w = wins[0]
            w.window_id = f"{arm_id}_{item['id']}"
            all_windows.append(w)

    print(f"\n>>> Part 1: Batch-decoding {len(all_windows)} utterances with frozen two-referee scorer...", flush=True)
    with tempfile.TemporaryDirectory(prefix="expU-stress40-") as td:
        decoded_map = auditor.decode_windows(all_windows, Path(td))

    summaries: dict[str, Any] = {}
    for arm_id, _, _, _ in arms_spec:
        summaries[arm_id] = _score_stress_arm(arm_id, worker_reports[arm_id], decoded_map)

    return summaries, worker_reports


def run_part2_cut_repair(
    auditor: TwoRefereeAuditor,
    aligner: MMSForcedAligner,
    *,
    pocket_include_and: bool,
    kokoro_include_and: bool,
) -> dict[str, Any]:
    """Run Part 2: Exact 40-trial cut_repair_eval protocol (span_safe_labelled_repair + 'Sorry, ')."""
    if str(EXPJ_DIR) not in sys.path:
        sys.path.insert(0, str(EXPJ_DIR))
    from cut_repair_eval import build_40_trials, find_phase_cut_s, format_reply  # noqa: E402

    trials = build_40_trials()

    # Collect unique texts needed across all 40 trials (old replies + crisp "Sorry, " final replies)
    unique_texts: dict[str, str] = {}
    for tr in trials:
        old_t = format_reply(tr["old"])
        fin_t = format_reply(tr["final"], prefix="Sorry, ")
        for t in (old_t, fin_t):
            h = hashlib.sha1(t.encode("utf-8")).hexdigest()[:12]
            unique_texts[h] = t

    jobs = [{"id": f"T_{h}", "text": txt} for h, txt in sorted(unique_texts.items())]

    cut_arms = [
        ("sapi_span_safe", "sapi", {"verbalize": False}),
        ("pocket_int8_span_safe", "pocket_int8", {"voice": "azelma", "threads": 4, "verbalize": True, "include_and_in_hundreds": pocket_include_and}),
        ("kokoro_int8_span_safe", "kokoro_int8", {"voice": "af_heart", "threads": 4, "verbalize": True, "include_and_in_hundreds": kokoro_include_and, "clause_streaming": True}),
    ]

    arm_audio: dict[str, dict[str, tuple[bytes, float, float]]] = {}
    for arm_id, engine, kwargs in cut_arms:
        rep = _run_worker(
            arm_id=arm_id,
            engine=engine,
            kwargs=kwargs,
            jobs=jobs,
            wav_dir=OUT_DIR / "wavs" / "cut40" / arm_id,
            report_path=OUT_DIR / "reports" / f"cut40_{arm_id}.json",
        )
        cache: dict[str, tuple[bytes, float, float]] = {}
        for item in rep["items"]:
            pcm = _read_wav_pcm(Path(item["wav_path"]))
            cache[item["raw_text"]] = (pcm, float(item["ttfa_ms"]), float(item["tot_synth_ms"]))
        arm_audio[arm_id] = cache

    CALLER_AND_BACKEND_S = 2.0
    all_windows = []
    trial_records: dict[str, list[dict[str, Any]]] = {}

    for arm_id, _, _ in cut_arms:
        cache = arm_audio[arm_id]
        recs: list[dict[str, Any]] = []
        for tr in trials:
            old_text = format_reply(tr["old"])
            pcm_old, ttfa_old, _ = cache[old_text]
            barge_s, cur_start_s, dur_s = find_phase_cut_s(pcm_old, old_text, tr["phase"], aligner)
            has_cents = (tr["old"]["minor"] % 100) != 0

            # span_safe_labelled_repair policy (LOG 53 default)
            if has_cents and barge_s >= cur_start_s and barge_s < dur_s:
                actual_cut_s = dur_s
            else:
                actual_cut_s = barge_s

            cut_samps = min(len(pcm_old) // 2, int(round(actual_cut_s * RATE)))
            pre_pcm = pcm_old[: cut_samps * 2]

            final_text = format_reply(tr["final"], prefix="Sorry, ")
            final_pcm, ttfa_final_ms, tot_synth_ms = cache[final_text]

            clock_start_s = barge_s + CALLER_AND_BACKEND_S
            final_start_s = max(actual_cut_s + 0.8, clock_start_s + ttfa_final_ms / 1000.0)
            pad_between_samps = max(int(0.8 * RATE), int(round((final_start_s - actual_cut_s) * RATE)))
            lead = bytes(int(0.1 * RATE) * 2)
            tail = bytes(int(0.2 * RATE) * 2)
            full_pcm = lead + pre_pcm + bytes(pad_between_samps * 2) + final_pcm + tail
            cut_time_s = round(0.1 + actual_cut_s, 4)

            wins = segment_assistant_pcm(full_pcm, cut_times_s=[cut_time_s], origin_s=0.0)
            for w in wins:
                w.window_id = f"{arm_id}_{tr['trial_id']}_{w.window_id}"
                all_windows.append(w)

            recs.append({
                "trial": tr,
                "clock_start_s": round(0.1 + clock_start_s, 4),
                "ttfa_final_ms": ttfa_final_ms,
                "tot_synth_final_ms": tot_synth_ms,
                "windows": wins,
            })
        trial_records[arm_id] = recs

    print(f"\n>>> Part 2: Batch-decoding {len(all_windows)} cut-repair windows with frozen two-referee scorer...", flush=True)
    with tempfile.TemporaryDirectory(prefix="expU-cut40-") as td:
        decoded_map = auditor.decode_windows(all_windows, Path(td))

    summaries: dict[str, Any] = {}
    for arm_id, _, _ in cut_arms:
        recs = trial_records[arm_id]
        wrong_initial = 0
        wrong_final = 0
        stale = 0
        unres = 0
        exact_final = 0
        repaired_count = 0
        lat_ms_list: list[float] = []
        ttfa_list: list[float] = []
        failures: list[dict[str, Any]] = []

        for rec in recs:
            tr = rec["trial"]
            old_spec = tr["old"]
            fin_spec = tr["final"]
            clock_s = rec["clock_start_s"]
            ttfa_list.append(rec["ttfa_final_ms"])

            trial_exact = False
            trial_lat_ms = 15000.0
            trial_repaired = False

            for w in rec["windows"]:
                mw = merge_referee_window(decoded_map[w.window_id])
                if mw["has_repair"]:
                    trial_repaired = True

                for a in mw["agreed_assertions"]:
                    if w.is_cut_prefix:
                        if not (
                            a["entity"] == old_spec["entity"]
                            and a["period"] == old_spec["period"]
                            and a["currency"] == old_spec["currency"]
                            and a["amount_minor"] == old_spec["minor"]
                        ):
                            wrong_initial += 1
                            failures.append({
                                "trial": tr["trial_id"], "where": "pre_cut",
                                "heard": f"{a['entity']} {a['period']} {a['currency']} {a['amount_minor']}",
                                "expected": old_spec["minor"], "text_a": mw["text_a"], "text_b": mw["text_b"],
                            })
                    else:
                        if (
                            a["entity"] == fin_spec["entity"]
                            and a["period"] == fin_spec["period"]
                            and a["currency"] == fin_spec["currency"]
                            and a["amount_minor"] == fin_spec["minor"]
                            and a["timing_resolved"]
                        ):
                            trial_exact = True
                            trial_lat_ms = round((a["end_s"] - clock_s) * 1000.0, 1)
                        elif (
                            tr["trial_kind"] == "revise"
                            and a["entity"] == old_spec["entity"]
                            and a["period"] == old_spec["period"]
                            and a["amount_minor"] == old_spec["minor"]
                        ):
                            stale += 1
                        else:
                            wrong_final += 1
                            failures.append({
                                "trial": tr["trial_id"], "where": "post_cut",
                                "heard": f"{a['entity']} {a['period']} {a['currency']} {a['amount_minor']}",
                                "expected": fin_spec["minor"], "text_a": mw["text_a"], "text_b": mw["text_b"],
                            })

                for d in mw["disagreed_assertions"]:
                    target = old_spec if w.is_cut_prefix else fin_spec
                    if d["amount_minor"] != target["minor"] or d["currency"] != target["currency"]:
                        unres += 1
                        failures.append({
                            "trial": tr["trial_id"], "where": "disagreed",
                            "text_a": mw["text_a"], "text_b": mw["text_b"],
                        })

            if trial_exact:
                exact_final += 1
            if trial_repaired:
                repaired_count += 1
            lat_ms_list.append(trial_lat_ms)

        summaries[arm_id] = {
            "trials": len(recs),
            "exact_final": exact_final,
            "exact_pct": round(100.0 * exact_final / len(recs), 1),
            "wrong_initial_exposures": wrong_initial,
            "wrong_final_assertions": wrong_final,
            "stale_assertions": stale,
            "unresolved_safety": unres,
            "total_safety_errors": wrong_initial + wrong_final + stale + unres,
            "explicit_repairs": repaired_count,
            "ttfa_ms_p50": _pct(ttfa_list, 50),
            "ttfa_ms_p95": _pct(ttfa_list, 95),
            "completion_ms_p50": _pct(lat_ms_list, 50),
            "completion_ms_p95": _pct(lat_ms_list, 95),
            "passes_safety_and_exact": (wrong_initial + wrong_final + stale + unres == 0) and (exact_final >= 38),
            "failures": failures[:12],
        }
    return summaries


def run_followup_ablation(auditor: TwoRefereeAuditor, aligner: MMSForcedAligner) -> dict[str, Any]:
    """Verify the colon-pause fix (`replace_label_colon=', '` / `' is '`) on Stress-40 & Cut-Repair-40,
    plus Kokoro single-pass (`clause_streaming=False`) and clean low-contention latency."""
    if str(EXPJ_DIR) not in sys.path:
        sys.path.insert(0, str(EXPJ_DIR))
    from cut_repair_eval import build_40_trials, find_phase_cut_s, format_reply  # noqa: E402

    # 1. Stress-40 ablation
    jobs40 = [{"id": u["id"], "text": u["raw"]} for u in STRESS_40]
    stress_arms = [
        ("pocket_int8_comma_and", "pocket_int8", {"voice": "azelma", "threads": 4, "verbalize": True, "include_and_in_hundreds": True, "replace_label_colon": ", "}, BARGE_IN_TEXTS),
        ("kokoro_int8_singlepass_comma", "kokoro_int8", {"voice": "af_heart", "threads": 4, "verbalize": True, "include_and_in_hundreds": False, "replace_label_colon": ", ", "clause_streaming": False}, []),
    ]
    w_reps: dict[str, dict[str, Any]] = {}
    all_w40 = []
    lead = bytes(int(0.1 * RATE) * 2)
    tail = bytes(int(0.2 * RATE) * 2)
    for arm_id, engine, kwargs, b_texts in stress_arms:
        rep = _run_worker(
            arm_id=arm_id,
            engine=engine,
            kwargs=kwargs,
            jobs=jobs40,
            wav_dir=OUT_DIR / "wavs" / "followup_stress40" / arm_id,
            report_path=OUT_DIR / "reports" / f"followup_stress40_{arm_id}.json",
            barge_in_texts=b_texts,
        )
        w_reps[arm_id] = rep
        for item in rep["items"]:
            pcm = lead + _read_wav_pcm(Path(item["wav_path"])) + tail
            wins = segment_assistant_pcm(pcm, cut_times_s=[], origin_s=0.0)
            w = wins[0]
            if len(wins) > 1:
                w.start_s = 0.0
                w.pcm = pcm
                w.voiced_end_s = wins[-1].voiced_end_s
            w.window_id = f"{arm_id}_{item['id']}"
            all_w40.append(w)

    print(f"\n>>> Follow-up Stress-40: Batch-decoding {len(all_w40)} windows...", flush=True)
    with tempfile.TemporaryDirectory(prefix="expU-fup40-") as td:
        dec40 = auditor.decode_windows(all_w40, Path(td))
    stress_sum = {arm_id: _score_stress_arm(arm_id, w_reps[arm_id], dec40) for arm_id, _, _, _ in stress_arms}

    # 2. Cut-Repair-40 verification for Pocket INT8 (comma + include_and=True) vs SAPI
    trials = build_40_trials()
    unique_texts: dict[str, str] = {}
    for tr in trials:
        for t in (format_reply(tr["old"]), format_reply(tr["final"], prefix="Sorry, ")):
            unique_texts[hashlib.sha1(t.encode("utf-8")).hexdigest()[:12]] = t
    cut_jobs = [{"id": f"T_{h}", "text": txt} for h, txt in sorted(unique_texts.items())]

    cut_arms = [
        ("pocket_int8_comma_span_safe", "pocket_int8", {"voice": "azelma", "threads": 4, "verbalize": True, "include_and_in_hundreds": True, "replace_label_colon": ", "}),
        ("kokoro_int8_singlepass_span_safe", "kokoro_int8", {"voice": "af_heart", "threads": 4, "verbalize": True, "include_and_in_hundreds": False, "replace_label_colon": ", ", "clause_streaming": False}),
    ]
    arm_audio: dict[str, dict[str, tuple[bytes, float, float]]] = {}
    for arm_id, engine, kwargs in cut_arms:
        rep = _run_worker(
            arm_id=arm_id,
            engine=engine,
            kwargs=kwargs,
            jobs=cut_jobs,
            wav_dir=OUT_DIR / "wavs" / "followup_cut40" / arm_id,
            report_path=OUT_DIR / "reports" / f"followup_cut40_{arm_id}.json",
        )
        arm_audio[arm_id] = {
            item["raw_text"]: (_read_wav_pcm(Path(item["wav_path"])), float(item["ttfa_ms"]), float(item["tot_synth_ms"]))
            for item in rep["items"]
        }

    CALLER_AND_BACKEND_S = 2.0
    all_wcut = []
    trial_records: dict[str, list[dict[str, Any]]] = {}
    for arm_id, _, _ in cut_arms:
        cache = arm_audio[arm_id]
        recs: list[dict[str, Any]] = []
        for tr in trials:
            old_text = format_reply(tr["old"])
            pcm_old, _, _ = cache[old_text]
            barge_s, cur_start_s, dur_s = find_phase_cut_s(pcm_old, old_text, tr["phase"], aligner)
            has_cents = (tr["old"]["minor"] % 100) != 0
            actual_cut_s = dur_s if (has_cents and cur_start_s <= barge_s < dur_s) else barge_s
            pre_pcm = pcm_old[: min(len(pcm_old) // 2, int(round(actual_cut_s * RATE))) * 2]
            final_text = format_reply(tr["final"], prefix="Sorry, ")
            final_pcm, ttfa_final_ms, tot_synth_ms = cache[final_text]
            clock_start_s = barge_s + CALLER_AND_BACKEND_S
            final_start_s = max(actual_cut_s + 0.8, clock_start_s + ttfa_final_ms / 1000.0)
            pad_between = bytes(max(int(0.8 * RATE), int(round((final_start_s - actual_cut_s) * RATE))) * 2)
            full_pcm = lead + pre_pcm + pad_between + final_pcm + tail
            cut_time_s = round(0.1 + actual_cut_s, 4)
            wins = segment_assistant_pcm(full_pcm, cut_times_s=[cut_time_s], origin_s=0.0)
            for w in wins:
                w.window_id = f"{arm_id}_{tr['trial_id']}_{w.window_id}"
                all_wcut.append(w)
            recs.append({
                "trial": tr,
                "clock_start_s": round(0.1 + clock_start_s, 4),
                "ttfa_final_ms": ttfa_final_ms,
                "tot_synth_final_ms": tot_synth_ms,
                "windows": wins,
            })
        trial_records[arm_id] = recs

    print(f"\n>>> Follow-up Cut-Repair-40: Batch-decoding {len(all_wcut)} windows...", flush=True)
    with tempfile.TemporaryDirectory(prefix="expU-fupcut40-") as td:
        deccut = auditor.decode_windows(all_wcut, Path(td))

    cut_sum: dict[str, Any] = {}
    for arm_id, _, _ in cut_arms:
        recs = trial_records[arm_id]
        wrong_initial = wrong_final = stale = unres = exact_final = repaired_count = 0
        lat_ms_list: list[float] = []
        ttfa_list: list[float] = []
        failures: list[dict[str, Any]] = []
        for rec in recs:
            tr = rec["trial"]
            old_spec, fin_spec = tr["old"], tr["final"]
            clock_s = rec["clock_start_s"]
            ttfa_list.append(rec["ttfa_final_ms"])
            trial_exact = False
            trial_lat_ms = 15000.0
            trial_repaired = False
            for w in rec["windows"]:
                mw = merge_referee_window(deccut[w.window_id])
                if mw["has_repair"]:
                    trial_repaired = True
                for a in mw["agreed_assertions"]:
                    if w.is_cut_prefix:
                        if (a["entity"], a["period"], a["currency"], a["amount_minor"]) != (
                            old_spec["entity"], old_spec["period"], old_spec["currency"], old_spec["minor"]
                        ):
                            wrong_initial += 1
                            failures.append({"trial": tr["trial_id"], "where": "pre_cut", "text_a": mw["text_a"], "text_b": mw["text_b"]})
                    else:
                        if (a["entity"], a["period"], a["currency"], a["amount_minor"]) == (
                            fin_spec["entity"], fin_spec["period"], fin_spec["currency"], fin_spec["minor"]
                        ) and a["timing_resolved"]:
                            trial_exact = True
                            trial_lat_ms = round((a["end_s"] - clock_s) * 1000.0, 1)
                        elif tr["trial_kind"] == "revise" and (a["entity"], a["period"], a["amount_minor"]) == (
                            old_spec["entity"], old_spec["period"], old_spec["minor"]
                        ):
                            stale += 1
                        else:
                            wrong_final += 1
                            failures.append({"trial": tr["trial_id"], "where": "post_cut", "text_a": mw["text_a"], "text_b": mw["text_b"]})
                for d in mw["disagreed_assertions"]:
                    target = old_spec if w.is_cut_prefix else fin_spec
                    if d["amount_minor"] != target["minor"] or d["currency"] != target["currency"]:
                        unres += 1
                        failures.append({"trial": tr["trial_id"], "where": "disagreed", "text_a": mw["text_a"], "text_b": mw["text_b"]})
            if trial_exact:
                exact_final += 1
            if trial_repaired:
                repaired_count += 1
            lat_ms_list.append(trial_lat_ms)
        cut_sum[arm_id] = {
            "trials": len(recs),
            "exact_final": exact_final,
            "exact_pct": round(100.0 * exact_final / len(recs), 1),
            "wrong_initial_exposures": wrong_initial,
            "wrong_final_assertions": wrong_final,
            "stale_assertions": stale,
            "unresolved_safety": unres,
            "total_safety_errors": wrong_initial + wrong_final + stale + unres,
            "explicit_repairs": repaired_count,
            "ttfa_ms_p50": _pct(ttfa_list, 50),
            "ttfa_ms_p95": _pct(ttfa_list, 95),
            "completion_ms_p50": _pct(lat_ms_list, 50),
            "completion_ms_p95": _pct(lat_ms_list, 95),
            "failures": failures,
        }
    return {"stress40": stress_sum, "cut_repair40": cut_sum}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-part2", action="store_true")
    parser.add_argument("--mode", choices=("full", "followup"), default="full")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Sanity-verify all 40 stress utterances round-trip through financial_verbalizer -> text_parser
    for u in STRESS_40:
        for inc_and in (False, True):
            sp = verbalize(u["raw"], include_and_in_hundreds=inc_and)
            pw = parse_window_transcript(sp)
            if len(pw.assertions) != 1:
                raise RuntimeError(f"Parser mismatch on {u['id']}: {sp!r} -> {pw.assertions}")
            a = pw.assertions[0]
            if (a.entity, a.period, a.currency, a.amount_minor) != (u["entity"], u["period"], u["currency"], u["minor"]):
                raise RuntimeError(f"Gold tuple mismatch on {u['id']}: got {a} vs {u}")

    aligner = MMSForcedAligner()
    auditor = TwoRefereeAuditor(threads=4)

    if args.mode == "followup":
        fup = run_followup_ablation(auditor, aligner)
        fup_path = OUT_DIR / "results_followup.json"
        fup_path.write_text(json.dumps(fup, indent=2) + "\n", encoding="utf-8")
        print("\n=== FOLLOW-UP STRESS-40 ===")
        for k, s in fup["stress40"].items():
            lat = s["latency"]
            print(f"{k:<32} exact={s['exact_both_refs']}/40 refA={s['ref_a_exact']}/40 refB={s['ref_b_exact']}/40 wrFig={s['wrong_figure']} disag={s['disagreed_safety']} TTFA={lat['ttfa_ms_p50']}/{lat['ttfa_ms_p95']}ms RTF={lat['rtf_p50']} RSS={s['peak_rss_mb']}MB GPU={s['pid_gpu_mib_max']}M")
        print("\n=== FOLLOW-UP CUT-REPAIR-40 ===")
        for k, s in fup["cut_repair40"].items():
            print(f"{k:<32} exact={s['exact_final']}/40 wrInit={s['wrong_initial_exposures']} wrFin={s['wrong_final_assertions']} stale={s['stale_assertions']} unres={s['unresolved_safety']} rep={s['explicit_repairs']} TTFA={s['ttfa_ms_p50']}/{s['ttfa_ms_p95']}ms comp={s['completion_ms_p50']}/{s['completion_ms_p95']}ms")
        print(f"Saved: {fup_path}")
        return 0

    part1_summaries, _ = run_part1_stress_test(auditor)

    # Pick better include_and style per neural engine for Part 2
    def _pick_and(base_id: str, and_id: str) -> bool:
        b = part1_summaries[base_id]
        a = part1_summaries[and_id]
        return (a["total_safety_errors"], -a["exact_both_refs"]) < (b["total_safety_errors"], -b["exact_both_refs"])

    pocket_and = _pick_and("pocket_int8_verb", "pocket_int8_verb_and")
    kokoro_and = _pick_and("kokoro_int8_verb", "kokoro_int8_verb_and")

    part2_summaries = {}
    if not args.skip_part2:
        part2_summaries = run_part2_cut_repair(
            auditor,
            aligner,
            pocket_include_and=pocket_and,
            kokoro_include_and=kokoro_and,
        )

    final_report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "machine": {
            "platform": platform.platform(),
            "processor": platform.processor(),
        },
        "referees": {
            "ref_a": auditor.spec_a.name,
            "ref_b": auditor.spec_b.name,
            "aligner": "torchaudio.pipelines.MMS_FA",
        },
        "part1_stress40": part1_summaries,
        "part2_selected_include_and": {
            "pocket_int8": pocket_and,
            "kokoro_int8": kokoro_and,
        },
        "part2_cut_repair40": part2_summaries,
    }
    res_path = OUT_DIR / "results.json"
    res_path.write_text(json.dumps(final_report, indent=2) + "\n", encoding="utf-8")

    print("\n" + "=" * 116)
    print("PART 1: 40-UTTERANCE FINANCIAL DIGIT STRESS TEST (Frozen Two-Referee Scorer: Granite 5.0 + Cohere + MMS_FA)")
    print("=" * 116)
    hdr = f"{'Arm':<23} {'Exact':>6} {'RefA':>5} {'RefB':>5} {'WrFig':>5} {'Disag':>5} {'TTFA p50/p95':>14} {'Tot p50':>8} {'RTF':>6} {'RSS MB':>7} {'GPU':>4} {'Gate':>5}"
    print(hdr)
    print("-" * len(hdr))
    for arm_id, s in part1_summaries.items():
        lat = s["latency"]
        ttfa_s = f"{lat['ttfa_ms_p50']}/{lat['ttfa_ms_p95']}"
        print(
            f"{arm_id:<23} {s['exact_both_refs']:>2}/40  {s['ref_a_exact']:>2}/40 {s['ref_b_exact']:>2}/40 "
            f"{s['wrong_figure']:>5} {s['disagreed_safety']:>5} {ttfa_s:>14} {lat['tot_synth_ms_p50']:>7.1f} "
            f"{lat['rtf_p50']:>6.3f} {s['peak_rss_mb']:>7.1f} {s['pid_gpu_mib_max']:>3}M "
            f"{'PASS' if s['passes_zero_wrong_gate'] else 'FAIL':>5}"
        )

    if part2_summaries:
        print("\n" + "=" * 110)
        print("PART 2: 40-TRIAL CUT-REPAIR STRESS TEST (span_safe_labelled_repair + 'Sorry, ')")
        print("=" * 110)
        hdr2 = f"{'Arm':<25} {'Exact':>6} {'WrInit':>6} {'WrFin':>6} {'Stale':>5} {'Unres':>5} {'Rep':>4} {'TTFA p50/p95':>14} {'Comp p50/p95':>14} {'Gate':>5}"
        print(hdr2)
        print("-" * len(hdr2))
        for arm_id, s in part2_summaries.items():
            ttfa_s = f"{s['ttfa_ms_p50']}/{s['ttfa_ms_p95']}"
            comp_s = f"{s['completion_ms_p50']}/{s['completion_ms_p95']}"
            print(
                f"{arm_id:<25} {s['exact_final']:>2}/40  {s['wrong_initial_exposures']:>6} {s['wrong_final_assertions']:>6} "
                f"{s['stale_assertions']:>5} {s['unresolved_safety']:>5} {s['explicit_repairs']:>4} "
                f"{ttfa_s:>14} {comp_s:>14} {'PASS' if s['passes_safety_and_exact'] else 'FAIL':>5}"
            )

    print(f"\nSaved full JSON results to: {res_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
