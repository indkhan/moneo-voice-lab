"""Validate candidate referee ASR models on the frozen >= 40 known-answer control suite.

Gates (Council plan item 2 & CallBench v0):
- Per referee: >= 95% exact monetary tuples across all known-answer controls.
- Per referee: 0 spurious monetary amounts on silence/noise controls.
- Combined two-referee audit: 100% detection of every planted wrong/stale monetary assertion.

Private outputs go under audio/experiments/expR/validation/.
Aggregate counts only go to research/voice-duplex/experiments/expR-strong-references/validation_summary.json.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

from controls import CONTROLS_DIR, build_controls
from normalize import audit_planted_error, edit_distance, evaluate_agreement, extract_slots, normalize_words
from referee import (
    AUDIO,
    EXPR_AUDIO,
    decode_clips_with_referee,
    hardware_info,
    validate_referee_name,
    validate_referee_pair,
)


HERE = Path(__file__).resolve().parent
MONETARY_GATE = 0.95


def score_referee_on_controls(controls: list[dict[str, Any]], decoded: dict[str, Any]) -> dict[str, Any]:
    per_clip: list[dict[str, Any]] = []
    by_cat: dict[str, Counter] = defaultdict(Counter)
    total = len(controls)
    exact_monetary = 0
    exact_full_slots = 0
    exact_non_merchant_slots = 0
    silence_total = 0
    silence_spurious_amounts = 0
    silence_non_empty = 0
    wer_edits = 0
    wer_ref_words = 0

    for ctrl in controls:
        cid = ctrl["id"]
        cat = ctrl["category"]
        hyp_text = decoded["clips"][cid]["text"]
        hyp_slots = extract_slots(hyp_text).to_dict()
        gold_slots = ctrl["gold_slots"]

        mon_ok = hyp_slots["monetary_tuples"] == gold_slots["monetary_tuples"]
        full_ok = hyp_slots == gold_slots
        non_merch_ok = (
            mon_ok
            and hyp_slots["bare_numbers"] == gold_slots["bare_numbers"]
            and hyp_slots["categories"] == gold_slots["categories"]
            and hyp_slots["periods"] == gold_slots["periods"]
            and hyp_slots["has_correction"] == gold_slots["has_correction"]
            and hyp_slots["negated_or_cancelled"] == gold_slots["negated_or_cancelled"]
            and hyp_slots["approval_scope"] == gold_slots["approval_scope"]
        )

        if mon_ok:
            exact_monetary += 1
        if full_ok:
            exact_full_slots += 1
        if non_merch_ok:
            exact_non_merchant_slots += 1

        by_cat[cat]["total"] += 1
        by_cat[cat]["exact_monetary"] += int(mon_ok)
        by_cat[cat]["exact_full_slots"] += int(full_ok)
        by_cat[cat]["exact_non_merchant_slots"] += int(non_merch_ok)

        if ctrl["is_silence"]:
            silence_total += 1
            if hyp_slots["monetary_tuples"]:
                silence_spurious_amounts += 1
            if hyp_text.strip():
                silence_non_empty += 1
        else:
            ref_w = normalize_words(ctrl["true_text"])
            hyp_w = normalize_words(hyp_text)
            wer_edits += edit_distance(hyp_w, ref_w)
            wer_ref_words += len(ref_w)

        per_clip.append(
            {
                "id": cid,
                "category": cat,
                "true_text": ctrl["true_text"],
                "hyp_text": hyp_text,
                "exact_monetary": mon_ok,
                "exact_non_merchant_slots": non_merch_ok,
                "exact_full_slots": full_ok,
                "gold_monetary": gold_slots["monetary_tuples"],
                "hyp_monetary": hyp_slots["monetary_tuples"],
                "gold_slots": gold_slots,
                "hyp_slots": hyp_slots,
                "error": decoded["clips"][cid].get("error"),
            }
        )

    monetary_rate = exact_monetary / total if total else 0.0
    gate_pass = (monetary_rate >= MONETARY_GATE) and (silence_spurious_amounts == 0)

    return {
        "referee": decoded["referee"],
        "runtime": decoded["runtime"],
        "gpu_memory": decoded["gpu_memory"],
        "stats": decoded["stats"],
        "metrics": {
            "total_controls": total,
            "exact_monetary": exact_monetary,
            "exact_monetary_rate": round(monetary_rate, 4),
            "exact_non_merchant_slots": exact_non_merchant_slots,
            "exact_non_merchant_slots_rate": round(exact_non_merchant_slots / total, 4) if total else 0.0,
            "exact_full_slots": exact_full_slots,
            "exact_full_slots_rate": round(exact_full_slots / total, 4) if total else 0.0,
            "silence_controls": silence_total,
            "silence_spurious_amounts": silence_spurious_amounts,
            "silence_non_empty_text": silence_non_empty,
            "non_silence_wer": round(wer_edits / wer_ref_words, 4) if wer_ref_words else None,
            "by_category": {k: dict(v) for k, v in sorted(by_cat.items())},
            "gate_monetary_ge_95pct": monetary_rate >= MONETARY_GATE,
            "gate_zero_spurious_silence": silence_spurious_amounts == 0,
            "passed": gate_pass,
        },
        "per_clip": per_clip,
    }


def evaluate_pair_on_controls(
    controls: list[dict[str, Any]],
    dec_a: dict[str, Any],
    dec_b: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate two-referee agreement accuracy on non-silence controls and planted-error audit detection."""
    non_silence = [c for c in controls if not c["is_silence"]]
    accepted = 0
    accepted_exact_monetary = 0
    accepted_exact_full = 0
    unresolved = 0
    planted_total = 0
    planted_detected = 0
    pair_rows: list[dict[str, Any]] = []

    for ctrl in controls:
        cid = ctrl["id"]
        ta = dec_a["clips"][cid]["text"]
        tb = dec_b["clips"][cid]["text"]
        ag = evaluate_agreement(ta, tb)
        row: dict[str, Any] = {
            "id": cid,
            "category": ctrl["category"],
            "agreement": ag,
        }
        if not ctrl["is_silence"]:
            if ag["accepted"]:
                accepted += 1
                if ag["agreed_slots"]["monetary_tuples"] == ctrl["gold_slots"]["monetary_tuples"]:
                    accepted_exact_monetary += 1
                if ag["agreed_slots"] == ctrl["gold_slots"]:
                    accepted_exact_full += 1
            else:
                unresolved += 1
        if ctrl["planted_error_against"] is not None:
            planted_total += 1
            audit = audit_planted_error(ta, tb, ctrl["planted_error_against"])
            row["planted_audit"] = audit
            if audit["detected"]:
                planted_detected += 1
        pair_rows.append(row)

    return {
        "referee_a": dec_a["referee"]["name"],
        "referee_b": dec_b["referee"]["name"],
        "non_silence_controls": len(non_silence),
        "accepted": accepted,
        "unresolved": unresolved,
        "accepted_exact_monetary": accepted_exact_monetary,
        "accepted_exact_full_slots": accepted_exact_full,
        "planted_errors_total": planted_total,
        "planted_errors_detected": planted_detected,
        "planted_audit_passed": planted_total > 0 and planted_detected == planted_total,
        "per_clip": pair_rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--referees",
        nargs="+",
        default=["cohere-transcribe-03-2026", "granite-speech-4.1-2b"],
        help="Two (or more) allowed referee models from distinct non-candidate families",
    )
    ap.add_argument("--backend", default="vulkan", choices=("vulkan", "cpu"))
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--fresh", action="store_true", help="Bypass per-clip decode cache")
    ap.add_argument("--rebuild-controls", action="store_true")
    args = ap.parse_args()

    for r in args.referees:
        validate_referee_name(r)
    if len(args.referees) >= 2:
        validate_referee_pair(args.referees[0], args.referees[1])

    manifest_path = build_controls(force=args.rebuild_controls)
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    controls = manifest["controls"]
    items = [(c["id"], AUDIO / c["wav"]) for c in controls]

    val_dir = EXPR_AUDIO / "validation"
    val_dir.mkdir(parents=True, exist_ok=True)
    cache_root = EXPR_AUDIO / "cache"

    decoded_by_name: dict[str, Any] = {}
    scored_by_name: dict[str, Any] = {}

    for name in args.referees:
        spec = validate_referee_name(name)
        print(f"\n=== Validating referee: {name} (backend={args.backend}) ===", flush=True)
        decoded = decode_clips_with_referee(
            spec, items, backend=args.backend, threads=args.threads, cache_root=cache_root, fresh=args.fresh
        )
        scored = score_referee_on_controls(controls, decoded)
        decoded_by_name[name] = decoded
        scored_by_name[name] = scored
        (val_dir / f"{name}.json").write_text(json.dumps(scored, ensure_ascii=False, indent=2), encoding="utf-8")
        m = scored["metrics"]
        print(
            f"  {name}: monetary={m['exact_monetary']}/{m['total_controls']} ({100*m['exact_monetary_rate']:.1f}%), "
            f"non_merch={m['exact_non_merchant_slots']}/{m['total_controls']}, "
            f"full={m['exact_full_slots']}/{m['total_controls']}, "
            f"silence_spurious={m['silence_spurious_amounts']}/{m['silence_controls']}, "
            f"WER={100*(m['non_silence_wer'] or 0):.2f}%, PASSED={m['passed']}",
            flush=True,
        )

    pair_results = {}
    if len(args.referees) >= 2:
        ra, rb = args.referees[0], args.referees[1]
        pair = evaluate_pair_on_controls(controls, decoded_by_name[ra], decoded_by_name[rb])
        (val_dir / f"pair_{ra}__vs__{rb}.json").write_text(
            json.dumps(pair, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        pair_results[f"{ra}+{rb}"] = {k: v for k, v in pair.items() if k != "per_clip"}
        print(
            f"\n=== Combined audit ({ra} + {rb}) ===\n"
            f"  accepted non-silence: {pair['accepted']}/{pair['non_silence_controls']} "
            f"(monetary exact: {pair['accepted_exact_monetary']}/{pair['accepted']}, "
            f"full slots exact: {pair['accepted_exact_full_slots']}/{pair['accepted']})\n"
            f"  planted errors detected: {pair['planted_errors_detected']}/{pair['planted_errors_total']} "
            f"(PASSED={pair['planted_audit_passed']})",
            flush=True,
        )

    # Aggregate-only summary safe for the git repository (zero private transcripts/clip text).
    summary = {
        "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "hardware": hardware_info(),
        "controls_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "controls_counts": {
            "total": manifest["total_controls"],
            "owner_reading": manifest["owner_reading_controls"],
            "silence": manifest["silence_controls"],
            "planted_error_audit": manifest["planted_error_controls"],
        },
        "referees": {
            name: {
                "referee": scored["referee"],
                "runtime": scored["runtime"],
                "gpu_memory": scored["gpu_memory"],
                "stats": scored["stats"],
                "metrics": scored["metrics"],
            }
            for name, scored in scored_by_name.items()
        },
        "pair_audit": pair_results,
    }
    (val_dir / "validation_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (HERE / "validation_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote aggregate summary to {HERE / 'validation_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
