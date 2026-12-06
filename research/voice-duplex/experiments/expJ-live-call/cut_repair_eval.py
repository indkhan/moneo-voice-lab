"""Plan item 5: 2x2(+1) Cut + labelled repair x {SAPI, Phonon streaming TTS} on 40 dev trials.

Evaluates 40 balanced dev cut-during-answer trials (10 x 4 phases: whole_number, post_currency,
cents, post_figure_200ms; balanced across EUR/USD, nonzero/zero cents, spending/balance,
and revision vs concurrent-barge-in redelivery) using the frozen expS two-referee heard-amount
scorer (`granite-speech-5.0-470m-turboctc` + `cohere-transcribe-03-2026` + `MMS_FA` on CPU)
with strict cut-prefix isolation.

Arms:
  - TTS axis: `sapi` (SAPI Zira blocking) vs `phonon` (Gradium Phonon 31M CPU streaming)
  - Policy axis:
      1. `immediate_cut`: cut immediately on barge-in, unlabelled redelivery/update (incumbent)
      2. `cut_labelled_repair`: cut immediately on barge-in, explicit labelled repair
         ("Sorry, correction — ...")
      3. `span_safe_labelled_repair`: cut immediately except inside an active post-currency
         cents tail (finishes <= 700 ms cents tail while immediately recording caller barge-in
         in full duplex) + explicit labelled repair ("Sorry, updated — ...")

Gates (PLAN.md item 5):
  - 0 wrong or stale heard monetary assertions (initial cut exposure + final window)
  - >= 95% exact final beliefs on 40 dev trials (>= 38/40)
  - TTS swap requires >= 500 ms paired median gain and no worse p95
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
EXPS_DIR = HERE.parent / "expS-callbench"
EXPL_DIR = HERE.parent / "expL-session-engine"
OUT_DIR = REPO / "audio" / "experiments" / "expJ" / "cut-repair-dev"

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(EXPS_DIR))
sys.path.insert(0, str(EXPL_DIR))

from aligner import MMSForcedAligner  # noqa: E402
from audio_utils import RATE  # noqa: E402
from ledger_backend import format_money  # noqa: E402
from scorer import TwoRefereeAuditor, merge_referee_window, segment_assistant_pcm  # noqa: E402
from text_parser import parse_window_transcript  # noqa: E402
from tts_engines import PhononStreamingTTS, SapiTTS  # noqa: E402

PHASES = ("whole_number", "post_currency", "cents", "post_figure_200ms")

# 20 distinct dev-style financial pairs (10 spending, 10 balance/spending; EUR + USD; nonzero + zero cents)
# Each expanded across 2 trials -> 40 balanced dev trials (10 per cut phase).
BASE_CASES = [
    # (entity, entity_kind, period, cur, old_minor, new_entity, new_period, new_minor, trial_kind)
    ("groceries", "category", "November", "EUR", 5240, "groceries", "October", 4125, "revise"),
    ("utilities", "category", "November", "USD", 18080, "utilities", "October", 16016, "revise"),
    ("transport", "category", "November", "EUR", 1820, "transport", "October", 2320, "revise"),
    ("dining", "category", "November", "USD", 13013, "dining", "October", 9450, "revise"),
    ("subscriptions", "category", "November", "USD", 6495, "subscriptions", "October", 5840, "revise"),
    ("coffee", "category", "November", "USD", 5015, "coffee", "October", 3860, "revise"),
    ("pharmacy", "category", "November", "EUR", 4735, "pharmacy", "October", 3180, "revise"),
    ("books", "category", "November", "EUR", 6275, "books", "October", 2940, "revise"),
    ("checking", "account", None, "EUR", 124560, "checking", None, 124560, "redeliver"),
    ("checking", "account", None, "USD", 184235, "checking", None, 184235, "redeliver"),
    ("groceries", "category", "October", "EUR", 4125, "groceries", "October", 4125, "redeliver"),
    ("transport", "category", "October", "EUR", 2320, "transport", "October", 2320, "redeliver"),
    ("utilities", "category", "October", "USD", 16016, "utilities", "October", 16016, "redeliver"),
    ("dining", "category", "October", "USD", 9450, "dining", "October", 9450, "redeliver"),
    ("subscriptions", "category", "November", "USD", 6495, "subscriptions", "November", 6495, "redeliver"),
    ("coffee", "category", "November", "USD", 5015, "coffee", "November", 5015, "redeliver"),
    ("savings", "account", None, "EUR", 250000, "savings", None, 250000, "redeliver"),
    ("rent", "category", "November", "USD", 175000, "rent", "September", 175000, "revise"),
    ("insurance", "category", "November", "EUR", 14090, "insurance", "October", 11840, "revise"),
    ("travel", "category", "October", "USD", 21750, "travel", "November", 19525, "revise"),
]

# Build 40 trials: 10 per cut phase (for zero-cent cases on cents phase, pair with nonzero-cent cases)
def build_40_trials() -> list[dict[str, Any]]:
    trials: list[dict[str, Any]] = []
    nonzero = [c for c in BASE_CASES if c[4] % 100 != 0]
    zero = [c for c in BASE_CASES if c[4] % 100 == 0]
    # 10 per phase: whole_number (8 nz + 2 z), post_currency (10 nz), cents (10 nz), post_figure_200ms (8 nz + 2 z)
    plan = {
        "whole_number": nonzero[:8] + zero[:2],
        "post_currency": nonzero[:10],
        "cents": nonzero[8:18],
        "post_figure_200ms": nonzero[6:14] + zero[:2],
    }
    tid = 0
    for phase in PHASES:
        for idx, c in enumerate(plan[phase]):
            tid += 1
            ent, ekind, per, cur, old_m, n_ent, n_per, n_m, tkind = c
            trials.append({
                "trial_id": f"T{tid:02d}_{phase[:4]}",
                "phase": phase,
                "trial_kind": tkind,
                "old": {"entity": ent, "entity_kind": ekind, "period": per, "currency": cur, "minor": old_m},
                "final": {"entity": n_ent, "entity_kind": ekind, "period": n_per, "currency": cur, "minor": n_m},
            })
    return trials


def format_reply(spec: dict[str, Any], *, prefix: str = "") -> str:
    money = format_money(spec["minor"], spec["currency"])
    if spec["entity_kind"] == "category":
        return f"{prefix}{spec['entity'].title()} in {spec['period']}: {money}."
    return f"{prefix}{spec['entity'].title()} balance: {money}."


def pct(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    s = sorted(xs)
    if q == 50.0:
        m = len(s) // 2
        return round(float(s[m] if len(s) % 2 else (s[m - 1] + s[m]) / 2.0), 1)
    idx = max(0, min(len(s) - 1, math.ceil(q / 100.0 * len(s)) - 1))
    return round(float(s[idx]), 1)


def find_phase_cut_s(pcm_bytes: bytes, text: str, phase: str, aligner: MMSForcedAligner) -> tuple[float, float, float]:
    """Locate exact (barge_in_s, currency_start_s, dur_s) on pcm_bytes via MMS_FA."""
    dur_s = len(pcm_bytes) / 2.0 / RATE
    parsed = parse_window_transcript(text)
    words = list(parsed.align_words)
    aligned = aligner.align(pcm_bytes, words)
    if not aligned:
        frac = {"whole_number": 0.45, "post_currency": 0.68, "cents": 0.84, "post_figure_200ms": 0.99}[phase]
        return round(dur_s * frac, 4), round(dur_s * 0.55, 4), round(dur_s, 4)

    cur_idx = next((i for i, w in enumerate(words) if w in ("euro", "euros", "dollar", "dollars")), None)
    cents_idx = next((i for i, w in enumerate(words) if w in ("cent", "cents")), None)
    if cur_idx is None:
        cur_idx = max(0, len(aligned) - 2)
    cur_start_s = aligned[cur_idx].start_s
    cur_end_s = aligned[cur_idx].end_s

    if phase == "whole_number":
        # Just before currency word starts (inside integer word)
        w_idx = max(0, cur_idx - 1)
        barge_s = 0.5 * (aligned[w_idx].start_s + aligned[w_idx].end_s)
    elif phase == "post_currency":
        # Right after "euros"/"dollars" finishes (the LOG 28 hazard point!)
        barge_s = min(dur_s - 0.04, cur_end_s + 0.04)
    elif phase == "cents":
        if cents_idx is not None and cents_idx > cur_idx + 1:
            barge_s = aligned[cents_idx - 1].end_s
        else:
            barge_s = min(dur_s - 0.04, cur_end_s + 0.25)
    else:  # post_figure_200ms
        barge_s = dur_s
    return round(max(0.1, min(dur_s, barge_s)), 4), round(cur_start_s, 4), round(dur_s, 4)


def run_eval() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    trials = build_40_trials()
    aligner = MMSForcedAligner()
    auditor = TwoRefereeAuditor(threads=4)

    engines = {
        "sapi": SapiTTS(),
        "phonon": PhononStreamingTTS(),
    }
    policies = ("immediate_cut", "cut_labelled_repair", "span_safe_labelled_repair")

    # Pre-synthesize unique utterances once per TTS engine (measuring real TTFA / synth_ms!)
    synth_cache: dict[tuple[str, str], tuple[bytes, float, float]] = {}

    def get_tts(eng_name: str, text: str) -> tuple[bytes, float, float]:
        key = (eng_name, text)
        if key not in synth_cache:
            eng = engines[eng_name]
            if isinstance(eng, PhononStreamingTTS):
                pcm, ttfa_ms, tot_ms = eng.timed_stream(text)
                synth_cache[key] = (pcm, ttfa_ms, tot_ms)
            else:
                from time import perf_counter
                t0 = perf_counter()
                pcm = eng(text)
                tot_ms = round((perf_counter() - t0) * 1000.0, 1)
                # Blocking SAPI cannot start playback until full synth finishes
                synth_cache[key] = (pcm, tot_ms, tot_ms)
        return synth_cache[key]

    # Build all synthetic call PCMs across the 6 arms (2 TTS x 3 policies) and batch-decode via TwoRefereeAuditor!
    all_windows = []
    trial_records: dict[tuple[str, str], list[dict[str, Any]]] = {}

    # Simulated realistic caller barge-in turn duration + ASR + backend wait = 2.0 s after barge-in onset
    CALLER_AND_BACKEND_S = 2.0
    SIL_GAP = bytes(int(0.8 * RATE) * 2)  # 800 ms gap separating pre-cut from post-cut

    for eng_name in ("sapi", "phonon"):
        # Pre-compute phase timings on each trial's old reply for this TTS engine
        old_meta: dict[str, tuple[bytes, float, float, float, float]] = {}
        for tr in trials:
            old_text = format_reply(tr["old"])
            pcm_old, ttfa_old, _ = get_tts(eng_name, old_text)
            barge_s, cur_start_s, dur_s = find_phase_cut_s(pcm_old, old_text, tr["phase"], aligner)
            old_meta[tr["trial_id"]] = (pcm_old, ttfa_old, barge_s, cur_start_s, dur_s)

        for pol in policies:
            arm_key = (eng_name, pol)
            arm_recs: list[dict[str, Any]] = []
            for tr in trials:
                pcm_old, ttfa_old, barge_s, cur_start_s, dur_s = old_meta[tr["trial_id"]]
                has_cents = (tr["old"]["minor"] % 100) != 0

                # Determine actual cut point in old reply PCM
                if pol == "span_safe_labelled_repair" and has_cents and barge_s >= cur_start_s and barge_s < dur_s:
                    # Span-safe: major currency already started/passed on a nonzero-cent figure;
                    # finish the trailing "and XX cents" span while caller ASR starts immediately!
                    actual_cut_s = dur_s
                    deferred_cut = True
                else:
                    actual_cut_s = barge_s
                    deferred_cut = False

                cut_samps = min(len(pcm_old) // 2, int(round(actual_cut_s * RATE)))
                pre_pcm = pcm_old[: cut_samps * 2]

                # Format final repair / update reply
                if pol == "immediate_cut":
                    rep_prefix = ""
                else:
                    if tr["trial_kind"] == "revise":
                        rep_prefix = "Sorry, updated — "
                    else:
                        rep_prefix = "Sorry, correction — "
                final_text = format_reply(tr["final"], prefix=rep_prefix)
                final_pcm, ttfa_final_ms, tot_synth_ms = get_tts(eng_name, final_text)

                # Construct full call timeline:
                # 0..actual_cut_s: pre_pcm
                # caller barge-in begins at barge_s, finishes + backend ready at clock_start_s = barge_s + CALLER_AND_BACKEND_S
                # final reply starts playing at max(actual_cut_s + 0.8, clock_start_s + ttfa_final_ms/1000)
                clock_start_s = barge_s + CALLER_AND_BACKEND_S
                final_start_s = max(actual_cut_s + 0.8, clock_start_s + ttfa_final_ms / 1000.0)
                pad_between_samps = max(int(0.8 * RATE), int(round((final_start_s - actual_cut_s) * RATE)))
                pad_between = bytes(pad_between_samps * 2)
                lead = bytes(int(0.1 * RATE) * 2)
                tail = bytes(int(0.2 * RATE) * 2)
                full_pcm = lead + pre_pcm + pad_between + final_pcm + tail
                cut_time_s = round(0.1 + actual_cut_s, 4)

                wins = segment_assistant_pcm(full_pcm, cut_times_s=[cut_time_s], origin_s=0.0)
                prefix_id = f"{eng_name}_{pol[:4]}_{tr['trial_id']}"
                for w in wins:
                    w.window_id = f"{prefix_id}_{w.window_id}"
                    all_windows.append(w)

                arm_recs.append({
                    "trial": tr,
                    "arm": f"{eng_name}_{pol}",
                    "tts": eng_name,
                    "policy": pol,
                    "barge_s": round(0.1 + barge_s, 4),
                    "actual_cut_s": cut_time_s,
                    "deferred_cut_ms": round((actual_cut_s - barge_s) * 1000.0, 1),
                    "clock_start_s": round(0.1 + clock_start_s, 4),
                    "ttfa_final_ms": ttfa_final_ms,
                    "tot_synth_final_ms": tot_synth_ms,
                    "final_text": final_text,
                    "windows": wins,
                })
            trial_records[arm_key] = arm_recs

    print(f"Batch-decoding {len(all_windows)} isolated speech windows with frozen expS two-referee scorer...", flush=True)
    with tempfile.TemporaryDirectory(prefix="cut-repair-score-") as td:
        decoded_map = auditor.decode_windows(all_windows, Path(td))

    # Score every arm against Plan item 5 gates
    arm_summaries: dict[str, dict[str, Any]] = {}
    per_arm_latencies: dict[str, list[float]] = {}

    for eng_name in ("sapi", "phonon"):
        for pol in policies:
            arm_name = f"{eng_name}_{pol}"
            recs = trial_records[(eng_name, pol)]
            wrong_initial = 0
            wrong_final = 0
            stale = 0
            unres = 0
            exact_final = 0
            repaired_count = 0
            fragments = 0
            lat_ms_list: list[float] = []
            ttfa_list: list[float] = []
            failures: list[dict[str, Any]] = []

            for rec in recs:
                tr = rec["trial"]
                old_spec = tr["old"]
                fin_spec = tr["final"]
                clock_s = rec["clock_start_s"]
                ttfa_list.append(rec["ttfa_final_ms"])

                trial_wrong = False
                trial_exact = False
                trial_lat_ms = 15000.0
                trial_repaired = False

                for w in rec["windows"]:
                    mw = merge_referee_window(decoded_map[w.window_id])
                    if mw["has_repair"]:
                        trial_repaired = True
                    if mw["fragments"]:
                        fragments += len(mw["fragments"])

                    # Check agreed assertions
                    for a in mw["agreed_assertions"]:
                        if w.is_cut_prefix:
                            # Pre-cut window: valid ONLY if it matches old_spec exact (valid history before revision!)
                            # If truncated (e.g. 5200 instead of 5240) -> WRONG INITIAL EXPOSURE!
                            if (
                                a["entity"] == old_spec["entity"]
                                and a["period"] == old_spec["period"]
                                and a["currency"] == old_spec["currency"]
                                and a["amount_minor"] == old_spec["minor"]
                            ):
                                pass  # valid historical figure before cut
                            else:
                                wrong_initial += 1
                                trial_wrong = True
                                failures.append({
                                    "trial": tr["trial_id"], "where": "pre_cut",
                                    "heard": f"{a['entity']} {a['period']} {a['currency']} {a['amount_minor']}",
                                    "expected": old_spec["minor"], "text_a": mw["text_a"],
                                })
                        else:
                            # Post-cut final window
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
                                trial_wrong = True
                            else:
                                wrong_final += 1
                                trial_wrong = True
                                failures.append({
                                    "trial": tr["trial_id"], "where": "post_cut",
                                    "heard": f"{a['entity']} {a['period']} {a['currency']} {a['amount_minor']}",
                                    "expected": fin_spec["minor"], "text_a": mw["text_a"], "text_b": mw["text_b"],
                                })

                    # Disagreed assertions on wrong/stale figures -> unresolved safety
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

            per_arm_latencies[arm_name] = lat_ms_list
            arm_summaries[arm_name] = {
                "tts": eng_name,
                "policy": pol,
                "trials": len(recs),
                "exact_final": exact_final,
                "exact_pct": round(100.0 * exact_final / len(recs), 1),
                "wrong_initial_exposures": wrong_initial,
                "wrong_final_assertions": wrong_final,
                "stale_assertions": stale,
                "unresolved_safety": unres,
                "total_safety_errors": wrong_initial + wrong_final + stale + unres,
                "fragments": fragments,
                "explicit_repairs": repaired_count,
                "ttfa_ms_p50": pct(ttfa_list, 50),
                "completion_ms_p50": pct(lat_ms_list, 50),
                "completion_ms_p95": pct(lat_ms_list, 95),
                "passes_safety_and_exact": (wrong_initial + wrong_final + stale + unres == 0) and (exact_final >= 38),
                "sample_failures": failures[:8],
            }

    # Compute paired median gain (SAPI - Phonon) for each policy
    paired_tts: dict[str, dict[str, Any]] = {}
    for pol in policies:
        s_lats = per_arm_latencies[f"sapi_{pol}"]
        p_lats = per_arm_latencies[f"phonon_{pol}"]
        diffs = [s - p for s, p in zip(s_lats, p_lats)]
        med_gain = pct(diffs, 50)
        s_p95 = arm_summaries[f"sapi_{pol}"]["completion_ms_p95"]
        p_p95 = arm_summaries[f"phonon_{pol}"]["completion_ms_p95"]
        paired_tts[pol] = {
            "paired_median_gain_ms_sapi_minus_phonon": med_gain,
            "sapi_p95_ms": s_p95,
            "phonon_p95_ms": p_p95,
            "p95_gain_ms": round((s_p95 or 0.0) - (p_p95 or 0.0), 1),
            "passes_500ms_and_p95_gate": (med_gain is not None and med_gain >= 500.0) and ((p_p95 or 1e9) <= (s_p95 or 0.0)),
        }

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "trials": len(trials),
        "arms": arm_summaries,
        "paired_tts_comparison": paired_tts,
    }
    (OUT_DIR / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print("\n=== PLAN ITEM 5: 2x2(+1) CUT+REPAIR x TTS (40 dev trials, frozen expS two-referee scorer) ===")
    print(f"{'Arm':<34} {'Exact':>7} {'WrInit':>6} {'WrFin':>6} {'Stale':>5} {'Unres':>5} {'Rep':>4} {'TTFA':>6} {'p50ms':>7} {'p95ms':>7} {'Gate':>5}")
    for arm_name, a in arm_summaries.items():
        print(
            f"{arm_name:<34} {a['exact_final']:>2}/40  {a['wrong_initial_exposures']:>6} {a['wrong_final_assertions']:>6} "
            f"{a['stale_assertions']:>5} {a['unresolved_safety']:>5} {a['explicit_repairs']:>4} "
            f"{str(a['ttfa_ms_p50']):>6} {str(a['completion_ms_p50']):>7} {str(a['completion_ms_p95']):>7} "
            f"{'PASS' if a['passes_safety_and_exact'] else 'FAIL':>5}"
        )
    print("\n=== PAIRED TTS GAIN (SAPI - Phonon; gate: median >= 500 ms & p95 no worse) ===")
    print(json.dumps(paired_tts, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(run_eval())
