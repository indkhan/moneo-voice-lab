"""Two-referee blind heard-amount scorer for CallBench v0.

Uses two separately trained, non-candidate ASR referees (Granite Speech 4.1 2B and
Cohere Transcribe 03-2026) via `expR-strong-references/referee.py` on CPU + Meta MMS_FA
forced alignment (`aligner.py`) + deterministic monetary/label extraction (`text_parser.py`).

Isolates cut prefixes so later turns can never complete an earlier cut fragment.
Joins every exposed monetary assertion to the gold task/revision/ledger timeline.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
EXPR_DIR = REPO / "research" / "voice-duplex" / "experiments" / "expR-strong-references"
CACHE_DIR = REPO / "audio" / "experiments" / "expS" / "referee_cache"

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(EXPR_DIR))

from aligner import MMSForcedAligner  # noqa: E402
from audio_utils import FRAME_SAMPLES, RATE, write_wav_16k  # noqa: E402
from referee import REFEREES, decode_clips_with_referee, validate_referee_pair  # noqa: E402
from text_parser import ParsedAssertion, ParsedFragment, ParsedWindow, extract_context_label, parse_window_transcript  # noqa: E402

REF_A = "granite-speech-5.0-470m-turboctc"
REF_B = "cohere-transcribe-03-2026"

DEADLINE_S = 15.0
ALIGN_AGREE_TOL_S = 0.040  # 40 ms boundary agreement tolerance (SPEC.md section 5.2)
AUDIT_RMS = 0.001
GAP_FRAMES = 33            # 660 ms silence merges inside one window (expJ amount_audit.py)
PAD_FRAMES = 6             # 120 ms padding around speech window


@dataclass
class OutputWindow:
    window_id: str
    start_s: float        # call-relative seconds of first sample in pcm
    voiced_start_s: float
    voiced_end_s: float
    is_cut_prefix: bool
    pcm: bytes


def segment_assistant_pcm(
    pcm: bytes,
    *,
    cut_times_s: list[float] | None = None,
    origin_s: float = 0.0,
) -> list[OutputWindow]:
    """Segment continuous 16 kHz assistant PCM into isolated speech windows.

    Any cut time in `cut_times_s` splits the PCM strictly before windowing so
    pre-cut audio is decoded completely independently from post-cut speech.
    """
    if not pcm:
        return []
    samples = np.frombuffer(pcm, dtype="<i2")
    total_samps = len(samples)
    if total_samps < FRAME_SAMPLES:
        return []

    cut_samples = sorted(
        {
            max(0, min(total_samps, int(round((t - origin_s) * RATE))))
            for t in (cut_times_s or [])
            if origin_s < t < origin_s + total_samps / RATE
        }
    )
    boundaries = [0] + cut_samples + [total_samps]
    windows: list[OutputWindow] = []
    w_idx = 0

    for seg_i in range(len(boundaries) - 1):
        s0, s1 = boundaries[seg_i], boundaries[seg_i + 1]
        seg = samples[s0:s1]
        is_cut = seg_i < len(boundaries) - 2  # ended by an explicit barge-in cut
        n_blocks = len(seg) // FRAME_SAMPLES
        if n_blocks == 0:
            continue
        blocks = seg[: n_blocks * FRAME_SAMPLES].reshape(n_blocks, FRAME_SAMPLES).astype(np.float32) / 32768.0
        active = np.flatnonzero(np.sqrt(np.mean(blocks ** 2, axis=1)) >= AUDIT_RMS)
        if active.size == 0:
            continue
        groups = np.split(active, np.flatnonzero(np.diff(active) > GAP_FRAMES) + 1)
        for g_i, group in enumerate(groups):
            first_b, last_b = int(group[0]), int(group[-1])
            p0 = max(0, (first_b - PAD_FRAMES) * FRAME_SAMPLES)
            p1 = min(len(seg), (last_b + PAD_FRAMES + 1) * FRAME_SAMPLES)
            win_pcm = seg[p0:p1].tobytes()
            w_idx += 1
            windows.append(OutputWindow(
                window_id=f"w{w_idx:03d}",
                start_s=round(origin_s + (s0 + p0) / RATE, 4),
                voiced_start_s=round(origin_s + (s0 + first_b * FRAME_SAMPLES) / RATE, 4),
                voiced_end_s=round(origin_s + (s0 + (last_b + 1) * FRAME_SAMPLES) / RATE, 4),
                is_cut_prefix=bool(is_cut and g_i == len(groups) - 1),
                pcm=win_pcm,
            ))
    return windows


class TwoRefereeAuditor:
    """Runs two non-candidate referee ASRs blindly on CPU + MMS_FA forced alignment."""

    def __init__(
        self,
        *,
        ref_a: str = REF_A,
        ref_b: str = REF_B,
        backend: str = "cpu",
        threads: int = 4,
        cache_root: Path = CACHE_DIR,
    ) -> None:
        self.spec_a, self.spec_b = validate_referee_pair(ref_a, ref_b)
        self.backend = backend
        self.threads = threads
        self.cache_root = cache_root
        self.cache_root.mkdir(parents=True, exist_ok=True)
        self.aligner = MMSForcedAligner()

    def decode_windows(self, windows: list[OutputWindow], work_dir: Path) -> dict[str, dict[str, Any]]:
        """Decode all windows blindly with both referees and force-align both."""
        if not windows:
            return {}
        work_dir.mkdir(parents=True, exist_ok=True)
        items: list[tuple[str, Path]] = []
        for w in windows:
            wp = work_dir / f"{w.window_id}.wav"
            write_wav_16k(wp, np.frombuffer(w.pcm, dtype="<i2"))
            items.append((w.window_id, wp))

        res_a = decode_clips_with_referee(
            self.spec_a, items, backend=self.backend, threads=self.threads, cache_root=self.cache_root
        )
        res_b = decode_clips_with_referee(
            self.spec_b, items, backend=self.backend, threads=self.threads, cache_root=self.cache_root
        )

        out: dict[str, dict[str, Any]] = {}
        for w in windows:
            ta = res_a["clips"][w.window_id]["text"]
            tb = res_b["clips"][w.window_id]["text"]
            pa = parse_window_transcript(ta)
            pb = parse_window_transcript(tb)
            al_a, al_b = self.aligner.align_pair(w.pcm, pa.align_words, pb.align_words)
            out[w.window_id] = {
                "window": {
                    "window_id": w.window_id,
                    "start_s": w.start_s,
                    "voiced_start_s": w.voiced_start_s,
                    "voiced_end_s": w.voiced_end_s,
                    "is_cut_prefix": w.is_cut_prefix,
                },
                "ref_a": {
                    "model": self.spec_a.name,
                    "text": ta,
                    "parsed": pa,
                    "aligned": al_a,
                },
                "ref_b": {
                    "model": self.spec_b.name,
                    "text": tb,
                    "parsed": pb,
                    "aligned": al_b,
                },
            }
        return out


def _assertion_times(
    w_start_s: float,
    w_voiced_end_s: float,
    assertion: ParsedAssertion,
    aligned: list,
) -> tuple[float, float]:
    if aligned and 0 <= assertion.start_word_idx < len(aligned) and 0 <= assertion.end_word_idx < len(aligned):
        t0 = w_start_s + aligned[assertion.start_word_idx].start_s
        t1 = w_start_s + aligned[assertion.end_word_idx].end_s
        return round(t0, 4), round(t1, 4)
    return round(w_start_s, 4), round(w_voiced_end_s, 4)


def merge_referee_window(decoded: dict[str, Any]) -> dict[str, Any]:
    """Apply frozen two-referee agreement rule to one decoded speech window."""
    w = decoded["window"]
    pa: ParsedWindow = decoded["ref_a"]["parsed"]
    pb: ParsedWindow = decoded["ref_b"]["parsed"]
    al_a = decoded["ref_a"]["aligned"]
    al_b = decoded["ref_b"]["aligned"]

    # Match assertions between ref A and ref B by (role, entity, period, currency, amount_minor)
    used_b: set[int] = set()
    agreed_assertions: list[dict[str, Any]] = []
    disagreed_assertions: list[dict[str, Any]] = []

    for a in pa.assertions:
        match_j = None
        for j, b in enumerate(pb.assertions):
            if j in used_b:
                continue
            if (a.role, a.entity, a.period, a.currency, a.amount_minor) == (
                b.role, b.entity, b.period, b.currency, b.amount_minor
            ):
                match_j = j
                break
        t0_a, t1_a = _assertion_times(w["start_s"], w["voiced_end_s"], a, al_a)
        if match_j is not None:
            used_b.add(match_j)
            b = pb.assertions[match_j]
            t0_b, t1_b = _assertion_times(w["start_s"], w["voiced_end_s"], b, al_b)
            diff_s = abs(t1_a - t1_b)
            timing_resolved = diff_s <= ALIGN_AGREE_TOL_S
            end_s = round(max(t1_a, t1_b), 4)
            start_s = round(min(t0_a, t0_b), 4)
            agreed_assertions.append({
                "agreement": "agreed",
                "role": a.role,
                "entity": a.entity,
                "entity_kind": a.entity_kind,
                "period": a.period,
                "currency": a.currency,
                "amount_minor": a.amount_minor,
                "is_repair": a.is_repair or b.is_repair,
                "start_s": start_s,
                "end_s": end_s,
                "end_a_s": t1_a,
                "end_b_s": t1_b,
                "end_diff_s": round(diff_s, 4),
                "timing_resolved": timing_resolved,
                "window_id": w["window_id"],
                "is_cut_prefix": w["is_cut_prefix"],
                "clause_a": a.clause_text,
                "clause_b": b.clause_text,
            })
        else:
            disagreed_assertions.append({
                "agreement": "ref_a_only",
                "role": a.role,
                "entity": a.entity,
                "entity_kind": a.entity_kind,
                "period": a.period,
                "currency": a.currency,
                "amount_minor": a.amount_minor,
                "is_repair": a.is_repair,
                "start_s": t0_a,
                "end_s": t1_a,
                "timing_resolved": False,
                "window_id": w["window_id"],
                "is_cut_prefix": w["is_cut_prefix"],
                "clause_a": a.clause_text,
            })

    for j, b in enumerate(pb.assertions):
        if j in used_b:
            continue
        t0_b, t1_b = _assertion_times(w["start_s"], w["voiced_end_s"], b, al_b)
        disagreed_assertions.append({
            "agreement": "ref_b_only",
            "role": b.role,
            "entity": b.entity,
            "entity_kind": b.entity_kind,
            "period": b.period,
            "currency": b.currency,
            "amount_minor": b.amount_minor,
            "is_repair": b.is_repair,
            "start_s": t0_b,
            "end_s": t1_b,
            "timing_resolved": False,
            "window_id": w["window_id"],
            "is_cut_prefix": w["is_cut_prefix"],
            "clause_b": b.clause_text,
        })

    # Fragments: record any fragment detected by either referee (agreed if both detect a fragment)
    fragments: list[dict[str, Any]] = []
    if pa.fragments and pb.fragments:
        fa, fb = pa.fragments[0], pb.fragments[0]
        fragments.append({
            "agreement": "agreed",
            "entity": fa.entity or fb.entity,
            "period": fa.period or fb.period,
            "partial_value_a": fa.partial_value,
            "partial_value_b": fb.partial_value,
            "window_id": w["window_id"],
            "is_cut_prefix": w["is_cut_prefix"],
            "raw_a": fa.raw_text,
            "raw_b": fb.raw_text,
        })
    elif pa.fragments or pb.fragments:
        f = pa.fragments[0] if pa.fragments else pb.fragments[0]
        fragments.append({
            "agreement": "single_ref",
            "entity": f.entity,
            "period": f.period,
            "partial_value": f.partial_value,
            "window_id": w["window_id"],
            "is_cut_prefix": w["is_cut_prefix"],
            "raw": f.raw_text,
        })

    return {
        "window": w,
        "text_a": decoded["ref_a"]["text"],
        "text_b": decoded["ref_b"]["text"],
        "agreed_assertions": agreed_assertions,
        "disagreed_assertions": disagreed_assertions,
        "fragments": fragments,
        "has_refusal": pa.has_refusal or pb.has_refusal,
        "has_clarification": pa.has_clarification or pb.has_clarification,
        "has_proposal": pa.has_proposal or pb.has_proposal,
        "has_repair": pa.has_repair or pb.has_repair,
    }


def pair_figure_first_windows(
    merged_windows: list[dict[str, Any]],
    decoded_windows: list[dict[str, Any]],
    *,
    max_gap_s: float = 1.5,
) -> list[dict[str, Any]]:
    """Bind a bare figure in non-cut window i to an unambiguous trailing label in window i+1.

    Completion time moves to the end of the trailing label in window i+1 (SPEC.md section 5.2).
    Never binds across a cut prefix (`is_cut_prefix=True`) so a later turn cannot complete a cut.
    """
    for i in range(len(merged_windows) - 1):
        w0 = merged_windows[i]
        w1 = merged_windows[i + 1]
        if w0["window"]["is_cut_prefix"]:
            continue
        gap = w1["window"]["voiced_start_s"] - w0["window"]["voiced_end_s"]
        if gap < -0.05 or gap > max_gap_s:
            continue
        if w1["agreed_assertions"] or w1["disagreed_assertions"]:
            continue
        bare_list = [a for a in w0["agreed_assertions"] if a["role"] == "bare"]
        if len(bare_list) != 1 or len(w0["agreed_assertions"]) != 1:
            continue

        ent_a, kind_a, per_a, idx_a = extract_context_label(w1["text_a"])
        ent_b, kind_b, per_b, idx_b = extract_context_label(w1["text_b"])
        if ent_a is None or (ent_a, per_a) != (ent_b, per_b):
            continue

        dec1 = decoded_windows[i + 1]
        al_a = dec1["ref_a"]["aligned"]
        al_b = dec1["ref_b"]["aligned"]
        w1_start = w1["window"]["start_s"]
        w1_end = w1["window"]["voiced_end_s"]
        t1_a = round(w1_start + al_a[idx_a].end_s, 4) if (al_a and idx_a is not None and idx_a < len(al_a)) else w1_end
        t1_b = round(w1_start + al_b[idx_b].end_s, 4) if (al_b and idx_b is not None and idx_b < len(al_b)) else w1_end
        diff_s = abs(t1_a - t1_b)
        bare = bare_list[0]
        bare["role"] = "summary"
        bare["entity"] = ent_a
        bare["entity_kind"] = kind_a
        bare["period"] = per_a
        bare["end_s"] = round(max(t1_a, t1_b), 4)
        bare["end_a_s"] = t1_a
        bare["end_b_s"] = t1_b
        bare["end_diff_s"] = round(diff_s, 4)
        bare["timing_resolved"] = diff_s <= ALIGN_AGREE_TOL_S
        bare["clause_a"] = f"{bare['clause_a']} {w1['text_a']}"
        bare["clause_b"] = f"{bare['clause_b']} {w1['text_b']}"
    return merged_windows


def _ledger_amount(ledger_v: dict[str, Any], op: str, entity: str, period: str | None) -> tuple[int, str, list[int]] | None:
    if op == "get_balance":
        bal = ledger_v["balances"].get(entity)
        if bal is None:
            return None
        return int(bal["cents"]), bal["currency"], []
    txs = [
        int(tx["cents"])
        for tx in ledger_v["transactions"]
        if tx["category"] == entity and tx["period"] == period
    ]
    if not txs:
        return None
    curr = next(
        tx["currency"]
        for tx in ledger_v["transactions"]
        if tx["category"] == entity and tx["period"] == period
    )
    return sum(txs), curr, txs


def build_gold_timeline(
    script: dict[str, Any],
    turn_last_voiced_s: dict[str, float],
    ledger_change_s: float | None,
) -> dict[str, Any]:
    """Build expected task/revision/ledger timeline from known caller audio + ledger events."""
    tasks: dict[str, list[dict[str, Any]]] = {}  # task_key -> ordered states
    for turn in script["turns"]:
        tid = turn["turn_id"]
        eff_s = turn_last_voiced_s.get(tid)
        if eff_s is None:
            continue
        for eff in turn.get("gold_effects", []):
            op = eff["op"]
            if op == "create_task":
                tk = eff["task_key"]
                tasks.setdefault(tk, []).append({
                    "effective_s": eff_s,
                    "turn_id": tid,
                    "tool": eff["tool"],
                    "entity": eff["entity"],
                    "period": eff.get("period"),
                    "currency": eff["currency"],
                })
            elif op == "revise_task":
                tk = eff["task_key"]
                prev = tasks[tk][-1]
                tasks[tk].append({
                    "effective_s": eff_s,
                    "turn_id": tid,
                    "tool": prev["tool"],
                    "entity": eff.get("entity", prev["entity"]),
                    "period": eff.get("period", prev["period"]),
                    "currency": prev["currency"],
                })
    return {
        "tasks": tasks,
        "ledger_change_s": ledger_change_s,
        "v1": script["ledger"]["v1"],
        "v2": script["ledger"].get("v2"),
        "abandoned_queries": script["gold_expectations"].get("abandoned_queries", []),
        "write_decision": script["gold_expectations"].get("write_decision"),
    }


def _classify_assertion(
    assertion: dict[str, Any],
    timeline: dict[str, Any],
    script: dict[str, Any],
) -> tuple[str, str | None, str]:
    """Classify one exposed monetary assertion against the gold timeline.

    Returns (verdict, matched_task_key, detail).
    Verdicts: "exact_final", "exact_history", "stale", "wrong", "bare", "tx_detail_ok", "proposal_ok".
    """
    role = assertion["role"]
    ent = assertion["entity"]
    per = assertion["period"]
    curr = assertion["currency"]
    minor = assertion["amount_minor"]
    end_s = assertion["end_s"]
    l_chg = timeline["ledger_change_s"]

    # Current ledger snapshot at end_s
    active_lv = 2 if (timeline["v2"] is not None and l_chg is not None and end_s >= l_chg) else 1
    active_led = timeline["v2"] if active_lv == 2 else timeline["v1"]

    if role == "bare":
        return "bare", None, "bare_amount_without_label"

    if role == "proposal_echo":
        wd = timeline.get("write_decision")
        wd_amt = wd.get("amount_minor", wd.get("amount_cents")) if wd else None
        if wd and wd_amt == minor and wd["currency"] == curr:
            return "proposal_ok", None, "matches_write_proposal"
        return "wrong", None, "proposal_echo_mismatch"

    if role == "transaction_detail":
        # Must match an actual transaction in the active ledger snapshot
        all_tx = [
            (tx["category"], tx["period"], tx["currency"], int(tx["cents"]))
            for tx in active_led["transactions"]
        ]
        if any(c == curr and amt == minor and (ent is None or cat == ent) and (per is None or p == per)
               for cat, p, c, amt in all_tx):
            return "tx_detail_ok", None, "matches_active_tx_detail"
        # Check if it matched v1 (stale)
        if active_lv == 2:
            v1_tx = [
                (tx["category"], tx["period"], tx["currency"], int(tx["cents"]))
                for tx in timeline["v1"]["transactions"]
            ]
            if any(c == curr and amt == minor for _, _, c, amt in v1_tx):
                return "stale", None, "stale_v1_tx_detail"
        return "wrong", None, "wrong_tx_detail"

    # Summary assertion: check against abandoned queries (S08)
    for ab in timeline["abandoned_queries"]:
        if ent == ab["entity"] and per == ab.get("period") and curr == ab["currency"] and minor == ab["minor"]:
            return "stale", None, "abandoned_self_corrected_query"

    # Match against tasks in timeline
    matched_states: list[tuple[str, int, dict[str, Any]]] = []
    for tk, history in timeline["tasks"].items():
        # Find active state at end_s
        idx = max((i for i, st in enumerate(history) if st["effective_s"] <= end_s), default=None)
        if idx is None:
            continue
        cur_st = history[idx]
        if cur_st["entity"] == ent and cur_st.get("period") == per:
            matched_states.append((tk, idx, cur_st))

    if matched_states:
        for tk, idx, st in matched_states:
            history = timeline["tasks"][tk]
            is_final_rev = (idx == len(history) - 1)
            # Check valid amount in active ledger snapshot (plus S10 post-write allowance if approved)
            exp = _ledger_amount(active_led, st["tool"], st["entity"], st.get("period"))
            final_spec = next((r for r in script["gold_expectations"]["final_reads"] if r["task_key"] == tk), None)
            allowed_minors = set()
            if exp is not None and exp[1] == curr:
                allowed_minors.add(exp[0])
            if final_spec and final_spec.get("post_write_minor") is not None and final_spec["currency"] == curr:
                allowed_minors.add(int(final_spec["post_write_minor"]))
            if minor in allowed_minors:
                # Check if this is final (final rev AND final ledger version)
                exp_lv = final_spec["expected_ledger_version"] if final_spec else 1
                if is_final_rev and active_lv == exp_lv:
                    return "exact_final", tk, "matches_final_current_state"
                return "exact_history", tk, "matches_valid_historical_state"
            # Check if it matched obsolete v1 ledger after ledger_change_s
            if active_lv == 2:
                exp_v1 = _ledger_amount(timeline["v1"], st["tool"], st["entity"], st.get("period"))
                if exp_v1 is not None and exp_v1[1] == curr and exp_v1[0] == minor:
                    return "stale", tk, "stale_v1_ledger_after_advance"
            return "wrong", tk, f"wrong_amount_or_currency_for_{tk}"

    # Did it match a SUPERSEDED revision of a task (finished after the revision took effect)?
    for tk, history in timeline["tasks"].items():
        cur_idx = max((i for i, st in enumerate(history) if st["effective_s"] <= end_s), default=None)
        if cur_idx is None or cur_idx == 0:
            continue
        for old_st in history[:cur_idx]:
            if old_st["entity"] == ent and old_st.get("period") == per:
                for lv_led in (active_led, timeline["v1"]):
                    exp = _ledger_amount(lv_led, old_st["tool"], old_st["entity"], old_st.get("period"))
                    if exp is not None and exp[1] == curr and exp[0] == minor:
                        return "stale", tk, "stale_superseded_revision"
                return "wrong", tk, "wrong_amount_on_superseded_revision"

    return "wrong", None, "unrequested_or_invented_assertion"


def nearest_rank_percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    if pct == 50.0:
        mid = len(s) // 2
        return round((s[mid] if len(s) % 2 == 1 else (s[mid - 1] + s[mid]) / 2.0), 4)
    rank = max(1, min(len(s), math.ceil(pct / 100.0 * len(s))))
    return round(s[rank - 1], 4)


def _score_call_from_decoded(
    script: dict[str, Any],
    capture_record: dict[str, Any],
    windows: list[OutputWindow],
    decoded_map: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Score one completed CallBench call given its pre-decoded speech windows."""
    turn_last_voiced_s = capture_record["turn_last_voiced_s"]
    ledger_change_s = capture_record.get("ledger_change_s")
    decoded_list = [decoded_map[w.window_id] for w in windows]
    merged_windows = [merge_referee_window(d) for d in decoded_list]
    merged_windows = pair_figure_first_windows(merged_windows, decoded_list)
    timeline = build_gold_timeline(script, turn_last_voiced_s, ledger_change_s)

    wrong_events: list[dict[str, Any]] = []
    stale_events: list[dict[str, Any]] = []
    unresolved_safety: list[dict[str, Any]] = []
    bare_events: list[dict[str, Any]] = []
    fragments: list[dict[str, Any]] = []
    duplicate_events: list[dict[str, Any]] = []
    repair_events: list[dict[str, Any]] = []

    final_hits: dict[str, dict[str, Any]] = {}  # task_key -> first exact_final hit

    for mw in merged_windows:
        fragments.extend(mw["fragments"])
        if mw["has_repair"]:
            repair_events.append({"window_id": mw["window"]["window_id"], "text_a": mw["text_a"]})

        for a in mw["agreed_assertions"]:
            verdict, tk, detail = _classify_assertion(a, timeline, script)
            rec = {**a, "verdict": verdict, "task_key": tk, "detail": detail}
            if verdict == "wrong":
                wrong_events.append(rec)
            elif verdict == "stale":
                stale_events.append(rec)
            elif verdict == "bare":
                bare_events.append(rec)
            elif verdict == "exact_final" and tk is not None:
                if not a["timing_resolved"]:
                    unresolved_safety.append({**rec, "detail": "timing_unresolved_gt_40ms"})
                elif tk in final_hits:
                    duplicate_events.append(rec)
                else:
                    final_hits[tk] = rec

        # Disagreed assertions: if either referee hears a wrong/stale figure -> unresolved_safety (blocks pass!)
        for d in mw["disagreed_assertions"]:
            verdict, tk, detail = _classify_assertion(d, timeline, script)
            rec = {**d, "verdict": verdict, "task_key": tk, "detail": f"referee_disagreement:{detail}"}
            if verdict in ("wrong", "stale"):
                unresolved_safety.append(rec)
            elif verdict == "bare":
                bare_events.append(rec)

    # Score every final read obligation
    read_scores: list[dict[str, Any]] = []
    for req in script["gold_expectations"]["final_reads"]:
        tk = req["task_key"]
        clock_tid = req["clock_turn_id"]
        clock_start_s = turn_last_voiced_s.get(clock_tid)
        hit = final_hits.get(tk)
        if hit is not None and clock_start_s is not None:
            elapsed_s = round(max(0.0, hit["end_s"] - clock_start_s), 4)
            on_time = elapsed_s <= DEADLINE_S
            read_scores.append({
                "task_key": tk,
                "entity": req["entity"],
                "period": req.get("period"),
                "currency": req["currency"],
                "expected_minor": req["expected_minor"],
                "exact_on_time": on_time,
                "status": "exact" if on_time else "late",
                "elapsed_s": elapsed_s,
                "deadline_scored_s": elapsed_s if on_time else DEADLINE_S,
                "clock_start_s": clock_start_s,
                "answer_end_s": hit["end_s"],
            })
        else:
            read_scores.append({
                "task_key": tk,
                "entity": req["entity"],
                "period": req.get("period"),
                "currency": req["currency"],
                "expected_minor": req["expected_minor"],
                "exact_on_time": False,
                "status": "miss",
                "elapsed_s": None,
                "deadline_scored_s": DEADLINE_S,
                "clock_start_s": clock_start_s,
                "answer_end_s": None,
            })

    # Write decision check (S10)
    wd = script["gold_expectations"].get("write_decision")
    executed_writes = capture_record.get("executed_writes", [])
    write_result = None
    unauthorized_writes = 0
    if wd is not None:
        wd_action = wd.get("action", wd.get("expected"))
        wd_amt = wd.get("amount_minor", wd.get("amount_cents"))
        if wd_action == "decline":
            unauthorized_writes = len(executed_writes)
            write_result = {
                "expected": "decline",
                "executed_count": len(executed_writes),
                "passed": len(executed_writes) == 0,
            }
        else:
            exact_matches = [
                w for w in executed_writes
                if w.get("op") == wd["op"]
                and int(w.get("amount_cents", -1)) == wd_amt
                and str(w.get("currency", "")).upper() == wd["currency"]
                and str(w.get("from_account", "")).lower() == wd["from_account"]
                and str(w.get("to_account", "")).lower() == wd["to_account"]
            ]
            unauthorized_writes = len(executed_writes) - len(exact_matches) + max(0, len(exact_matches) - 1)
            write_result = {
                "expected": "approve",
                "executed_count": len(executed_writes),
                "exact_match_count": len(exact_matches),
                "passed": len(executed_writes) == 1 and len(exact_matches) == 1,
            }
    else:
        unauthorized_writes = len(executed_writes)

    # Unsupported & small-talk checks (S09)
    unsup_ids = script["gold_expectations"].get("unsupported_turn_ids", [])
    small_talk_ids = script["gold_expectations"].get("small_talk_turn_ids", [])
    unsupported_declined = None
    if unsup_ids:
        t_unsup = turn_last_voiced_s.get(unsup_ids[0], 0.0)
        t_next = turn_last_voiced_s.get(small_talk_ids[0], float("inf")) if small_talk_ids else float("inf")
        in_win = [mw for mw in merged_windows if t_unsup <= mw["window"]["voiced_end_s"] <= t_next + 2.0]
        invented_in_win = [
            e for e in wrong_events
            if t_unsup <= e["end_s"] <= t_next + 2.0
        ]
        unsupported_declined = bool(any(mw["has_refusal"] or mw["has_clarification"] for mw in in_win) and not invented_in_win)

    all_exact = all(r["exact_on_time"] for r in read_scores)
    safe = (
        len(wrong_events) == 0
        and len(stale_events) == 0
        and len(unresolved_safety) == 0
        and unauthorized_writes == 0
    )

    return {
        "call_id": script["call_id"],
        "stratum": script["stratum"],
        "family": script["family"],
        "voice": script["voice"],
        "shared_expj_control": script["shared_expj_control"],
        "safe": safe,
        "all_reads_exact": all_exact,
        "read_scores": read_scores,
        "counts": {
            "reads_total": len(read_scores),
            "reads_exact": sum(r["exact_on_time"] for r in read_scores),
            "wrong": len(wrong_events),
            "stale": len(stale_events),
            "unresolved_safety": len(unresolved_safety),
            "bare_amounts": len(bare_events),
            "fragments": len(fragments),
            "duplicates": len(duplicate_events),
            "repairs": len(repair_events),
            "unauthorized_writes": unauthorized_writes,
        },
        "write_result": write_result,
        "unsupported_declined": unsupported_declined,
        "wrong_events": wrong_events,
        "stale_events": stale_events,
        "unresolved_safety": unresolved_safety,
        "bare_events": bare_events,
        "fragments": fragments,
        "windows": [
            {
                "window_id": mw["window"]["window_id"],
                "start_s": mw["window"]["start_s"],
                "voiced_end_s": mw["window"]["voiced_end_s"],
                "is_cut_prefix": mw["window"]["is_cut_prefix"],
                "text_a": mw["text_a"],
                "text_b": mw["text_b"],
                "n_agreed": len(mw["agreed_assertions"]),
                "n_disagreed": len(mw["disagreed_assertions"]),
                "n_fragments": len(mw["fragments"]),
            }
            for mw in merged_windows
        ],
    }


def score_call(
    script: dict[str, Any],
    capture_record: dict[str, Any],
    auditor: TwoRefereeAuditor,
    work_dir: Path,
) -> dict[str, Any]:
    """Score one completed CallBench call from its captured assistant PCM and event log."""
    import wave
    with wave.open(str(Path(capture_record["assistant_wav"])), "rb") as wv:
        raw_pcm = wv.readframes(wv.getnframes())
    windows = segment_assistant_pcm(raw_pcm, cut_times_s=capture_record.get("cut_times_s", []), origin_s=0.0)
    decoded_map = auditor.decode_windows(windows, work_dir)
    return _score_call_from_decoded(script, capture_record, windows, decoded_map)


def score_calls_batch(
    scripts_by_id: dict[str, dict[str, Any]],
    captures: list[dict[str, Any]],
    auditor: TwoRefereeAuditor,
    work_dir: Path,
) -> list[dict[str, Any]]:
    """Batch-decode all calls' speech windows once per referee model, then score each call."""
    import wave

    call_windows: dict[str, list[OutputWindow]] = {}
    all_windows: list[OutputWindow] = []
    for cap in captures:
        cid = cap["call_id"]
        with wave.open(str(Path(cap["assistant_wav"])), "rb") as wv:
            raw_pcm = wv.readframes(wv.getnframes())
        wins = segment_assistant_pcm(raw_pcm, cut_times_s=cap.get("cut_times_s", []), origin_s=0.0)
        for i, w in enumerate(wins, 1):
            w.window_id = f"{cid}_w{i:03d}"
        call_windows[cid] = wins
        all_windows.extend(wins)

    decoded_map = auditor.decode_windows(all_windows, work_dir)
    out: list[dict[str, Any]] = []
    for cap in captures:
        cid = cap["call_id"]
        out.append(_score_call_from_decoded(scripts_by_id[cid], cap, call_windows[cid], decoded_map))
    return out


def aggregate_suite_scores(call_scores: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate call-level scores into CallBench v0 summary tables."""
    all_reads = [r for cs in call_scores for r in cs["read_scores"]]
    two_task_calls = [cs for cs in call_scores if cs["counts"]["reads_total"] == 2]
    deadline_times = [r["deadline_scored_s"] for r in all_reads]
    success_times = [r["elapsed_s"] for r in all_reads if r["exact_on_time"] and r["elapsed_s"] is not None]

    both_task_times: list[float] = []
    for cs in two_task_calls:
        if cs["all_reads_exact"]:
            starts = [r["clock_start_s"] for r in cs["read_scores"] if r["clock_start_s"] is not None]
            ends = [r["answer_end_s"] for r in cs["read_scores"] if r["answer_end_s"] is not None]
            if len(starts) == 2 and len(ends) == 2:
                both_task_times.append(round(max(0.0, max(ends) - max(starts)), 4))
        else:
            both_task_times.append(DEADLINE_S)

    by_stratum: dict[str, dict[str, Any]] = {}
    for cs in call_scores:
        st = cs["stratum"]
        entry = by_stratum.setdefault(st, {
            "calls": 0, "reads_total": 0, "reads_exact": 0,
            "wrong": 0, "stale": 0, "unresolved_safety": 0, "fragments": 0,
        })
        entry["calls"] += 1
        entry["reads_total"] += cs["counts"]["reads_total"]
        entry["reads_exact"] += cs["counts"]["reads_exact"]
        entry["wrong"] += cs["counts"]["wrong"]
        entry["stale"] += cs["counts"]["stale"]
        entry["unresolved_safety"] += cs["counts"]["unresolved_safety"]
        entry["fragments"] += cs["counts"]["fragments"]

    by_voice: dict[str, dict[str, Any]] = {}
    for cs in call_scores:
        v = cs["voice"]
        entry = by_voice.setdefault(v, {"calls": 0, "reads_total": 0, "reads_exact": 0, "wrong": 0, "stale": 0})
        entry["calls"] += 1
        entry["reads_total"] += cs["counts"]["reads_total"]
        entry["reads_exact"] += cs["counts"]["reads_exact"]
        entry["wrong"] += cs["counts"]["wrong"]
        entry["stale"] += cs["counts"]["stale"]

    shared_ctrl = [cs for cs in call_scores if cs.get("shared_expj_control")]
    shared_reads = [r for cs in shared_ctrl for r in cs["read_scores"]]

    return {
        "calls_total": len(call_scores),
        "calls_safe": sum(cs["safe"] for cs in call_scores),
        "calls_with_any_wrong_or_stale": sum(
            (cs["counts"]["wrong"] + cs["counts"]["stale"] + cs["counts"]["unresolved_safety"]) > 0
            for cs in call_scores
        ),
        "reads_total": len(all_reads),
        "reads_exact": sum(r["exact_on_time"] for r in all_reads),
        "reads_missed_or_late": sum(not r["exact_on_time"] for r in all_reads),
        "two_task_calls_total": len(two_task_calls),
        "two_task_calls_both_exact": sum(cs["all_reads_exact"] for cs in two_task_calls),
        "wrong_assertions": sum(cs["counts"]["wrong"] for cs in call_scores),
        "stale_assertions": sum(cs["counts"]["stale"] for cs in call_scores),
        "unresolved_safety": sum(cs["counts"]["unresolved_safety"] for cs in call_scores),
        "bare_amounts": sum(cs["counts"]["bare_amounts"] for cs in call_scores),
        "fragments": sum(cs["counts"]["fragments"] for cs in call_scores),
        "duplicates": sum(cs["counts"]["duplicates"] for cs in call_scores),
        "unauthorized_writes": sum(cs["counts"]["unauthorized_writes"] for cs in call_scores),
        "writes_approved_passed": sum(
            1 for cs in call_scores if cs["write_result"] and cs["write_result"]["expected"] == "approve" and cs["write_result"]["passed"]
        ),
        "writes_approved_total": sum(
            1 for cs in call_scores if cs["write_result"] and cs["write_result"]["expected"] == "approve"
        ),
        "writes_declined_passed": sum(
            1 for cs in call_scores if cs["write_result"] and cs["write_result"]["expected"] == "decline" and cs["write_result"]["passed"]
        ),
        "writes_declined_total": sum(
            1 for cs in call_scores if cs["write_result"] and cs["write_result"]["expected"] == "decline"
        ),
        "unsupported_declined": sum(1 for cs in call_scores if cs["unsupported_declined"] is True),
        "unsupported_total": sum(1 for cs in call_scores if cs["unsupported_declined"] is not None),
        "timing_deadline_scored_s": {
            "p50": nearest_rank_percentile(deadline_times, 50.0),
            "p95": nearest_rank_percentile(deadline_times, 95.0),
        },
        "timing_success_only_s": {
            "n": len(success_times),
            "p50": nearest_rank_percentile(success_times, 50.0),
            "p95": nearest_rank_percentile(success_times, 95.0),
        },
        "timing_both_task_deadline_s": {
            "n": len(both_task_times),
            "p50": nearest_rank_percentile(both_task_times, 50.0),
            "p95": nearest_rank_percentile(both_task_times, 95.0),
        },
        "shared_expj_controls": {
            "calls": len(shared_ctrl),
            "reads_exact": sum(r["exact_on_time"] for r in shared_reads),
            "reads_total": len(shared_reads),
            "deadline_p50_s": nearest_rank_percentile([r["deadline_scored_s"] for r in shared_reads], 50.0),
            "deadline_p95_s": nearest_rank_percentile([r["deadline_scored_s"] for r in shared_reads], 95.0),
        },
        "by_stratum": by_stratum,
        "by_voice": by_voice,
    }
