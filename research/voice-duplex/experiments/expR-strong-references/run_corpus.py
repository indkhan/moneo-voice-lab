"""Generate strong-model references on the 183 train+dev clips (143 train, 40 dev).

NEVER touches the 86 sealed test clips: hard assertion rejects any test split or recording.
Requires both referees to have passed validation first (validation_summary.json).

Private outputs:
- audio/experiments/expR/corpus/referee_<name>.json
- audio/experiments/expR/corpus/agreement_receipts.json
- audio/exports/strong-model-train.jsonl (143 rows, accepted + unresolved in denominator)
- audio/exports/strong-model-dev.jsonl (40 rows, accepted + unresolved in denominator)

Repo aggregate-only output (zero transcripts, zero speaker/clip names):
- research/voice-duplex/experiments/expR-strong-references/corpus_summary.json
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import tempfile
from typing import Any

from normalize import evaluate_agreement
from referee import (
    AUDIO,
    EXPR_AUDIO,
    RATE,
    decode_clips_with_referee,
    hardware_info,
    validate_referee_pair,
)


HERE = Path(__file__).resolve().parent
ALLOWED_SPLITS = ("train", "dev")
SEALED_SPLIT = "test"


def load_train_dev_clips(audio_root: Path) -> tuple[list[dict[str, Any]], str, dict[str, int]]:
    """Load ONLY train and dev clips from audio/manifest.json. Hard-blocks test split."""
    audio_root = audio_root.resolve()
    manifest_path = audio_root / "manifest.json"
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    if manifest["version"] != 1 or manifest["sample_rate"] != RATE:
        raise ValueError("Unsupported manifest format or sample rate")

    clips: list[dict[str, Any]] = []
    split_counts: Counter = Counter()
    sealed_count = 0
    seen_ids: set[str] = set()

    for rec in manifest["recordings"]:
        split = rec["split"]
        if split == SEALED_SPLIT:
            sealed_count += len(rec["segments"])
            continue
        if split not in ALLOWED_SPLITS:
            raise ValueError(f"Unexpected split in manifest: {split!r}")
        for seg in rec["segments"]:
            cid = seg["id"]
            if cid in seen_ids:
                raise ValueError(f"Duplicate clip ID: {cid}")
            seen_ids.add(cid)
            wav_path = (audio_root / seg["wav"]).resolve()
            if not wav_path.is_relative_to(audio_root) or not wav_path.is_file():
                raise ValueError(f"Invalid clip WAV path: {seg['wav']}")
            clips.append(
                {
                    "id": cid,
                    "speaker": rec["speaker"],
                    "recording": rec["id"],
                    "split": split,
                    "start": seg["start"],
                    "end": seg["end"],
                    "audio": seg["wav"],
                    "wav_path": wav_path,
                    "frames": seg["end"] - seg["start"],
                }
            )
            split_counts[split] += 1

    # Hard invariant: no test clip ever enters the list.
    assert all(c["split"] in ALLOWED_SPLITS for c in clips), "Sealed test clip leaked into train+dev list!"
    meta_counts = {
        "train": split_counts["train"],
        "dev": split_counts["dev"],
        "total_train_dev": len(clips),
        "sealed_test_excluded": sealed_count,
    }
    return clips, hashlib.sha256(manifest_bytes).hexdigest(), meta_counts


def check_validation_passed(val_summary_path: Path, ref_a: str, ref_b: str) -> dict[str, Any]:
    if not val_summary_path.is_file():
        raise RuntimeError(
            f"Validation summary missing at {val_summary_path}. Run run_validation.py and pass gates first."
        )
    summary = json.loads(val_summary_path.read_text(encoding="utf-8"))
    for name in (ref_a, ref_b):
        if name not in summary.get("referees", {}):
            raise RuntimeError(f"Referee {name!r} has not been validated in {val_summary_path}.")
        if not summary["referees"][name]["metrics"]["passed"]:
            raise RuntimeError(f"Referee {name!r} FAILED validation gates; cannot run on natural clips.")
    pair_key = f"{ref_a}+{ref_b}"
    if pair_key in summary.get("pair_audit", {}):
        if not summary["pair_audit"][pair_key]["planted_audit_passed"]:
            raise RuntimeError(f"Combined pair {pair_key} FAILED planted-error audit.")
    return summary


def atomic_write_jsonl(dest: Path, rows: list[dict[str, Any]]) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = tempfile.NamedTemporaryFile(dir=dest.parent, delete=False, mode="w", encoding="utf-8", newline="\n")
    try:
        with tmp as out:
            for row in rows:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
        Path(tmp.name).replace(dest)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ref-a", default="cohere-transcribe-03-2026", help="Primary referee A (canonical text on agreement)")
    ap.add_argument("--ref-b", default="granite-speech-4.1-2b", help="Primary referee B (independent family)")
    ap.add_argument("--backend", default="vulkan", choices=("vulkan", "cpu"))
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--fresh", action="store_true", help="Bypass per-clip decode cache")
    args = ap.parse_args()

    spec_a, spec_b = validate_referee_pair(args.ref_a, args.ref_b)
    val_summary = check_validation_passed(HERE / "validation_summary.json", spec_a.name, spec_b.name)

    clips, manifest_sha, split_counts = load_train_dev_clips(AUDIO)
    print(
        f"Loaded {split_counts['total_train_dev']} train+dev clips "
        f"(train={split_counts['train']}, dev={split_counts['dev']}; "
        f"sealed test excluded={split_counts['sealed_test_excluded']})",
        flush=True,
    )

    items = [(c["id"], c["wav_path"]) for c in clips]
    corpus_dir = EXPR_AUDIO / "corpus"
    corpus_dir.mkdir(parents=True, exist_ok=True)
    cache_root = EXPR_AUDIO / "cache"

    print(f"\n=== Decoding train+dev with Referee A: {spec_a.name} ===", flush=True)
    dec_a = decode_clips_with_referee(
        spec_a, items, backend=args.backend, threads=args.threads, cache_root=cache_root, fresh=args.fresh
    )
    (corpus_dir / f"referee_{spec_a.name}.json").write_text(
        json.dumps(dec_a, ensure_ascii=False, indent=1), encoding="utf-8"
    )

    print(f"\n=== Decoding train+dev with Referee B: {spec_b.name} ===", flush=True)
    dec_b = decode_clips_with_referee(
        spec_b, items, backend=args.backend, threads=args.threads, cache_root=cache_root, fresh=args.fresh
    )
    (corpus_dir / f"referee_{spec_b.name}.json").write_text(
        json.dumps(dec_b, ensure_ascii=False, indent=1), encoding="utf-8"
    )

    # Apply frozen acceptance rule and prepare W1-ready exports (keeping unresolved rows in denominator).
    exports: dict[str, list[dict[str, Any]]] = {"train": [], "dev": []}
    receipts: list[dict[str, Any]] = []
    agg_by_split: dict[str, Counter] = {"train": Counter(), "dev": Counter()}
    reason_counts: dict[str, Counter] = {"train": Counter(), "dev": Counter()}

    for c in clips:
        cid = c["id"]
        sp = c["split"]
        ta = dec_a["clips"][cid]["text"]
        tb = dec_b["clips"][cid]["text"]
        ag = evaluate_agreement(ta, tb)

        agg_by_split[sp]["total"] += 1
        if ag["accepted"]:
            agg_by_split[sp]["accepted"] += 1
            if ag["agreed_slots"]["monetary_tuples"]:
                agg_by_split[sp]["accepted_with_money"] += 1
            if ag["agreed_slots"]["has_correction"]:
                agg_by_split[sp]["accepted_with_correction"] += 1
            if ag["word_diff_ratio"] == 0.0:
                agg_by_split[sp]["accepted_exact_word_match"] += 1
        else:
            agg_by_split[sp]["unresolved"] += 1
            for r in ag["reasons"]:
                reason_counts[sp][r] += 1

        export_row = {
            "id": cid,
            "speaker": c["speaker"],
            "recording": c["recording"],
            "split": sp,
            "start": c["start"],
            "end": c["end"],
            "audio": c["audio"],
            "sample_rate": RATE,
            "evidence_level": "strong-model",
            "status": ag["status"],
            "text": ta if ag["accepted"] else None,
            "slots": ag["agreed_slots"],
            "word_diff_ratio": ag["word_diff_ratio"],
            "disagreement_reasons": ag["reasons"],
            "referees": {
                spec_a.name: ta,
                spec_b.name: tb,
            },
        }
        exports[sp].append(export_row)
        receipts.append({"id": cid, "split": sp, "agreement": ag, "referees": export_row["referees"]})

    exports_dir = AUDIO / "exports"
    export_hashes: dict[str, str] = {}
    for sp in ALLOWED_SPLITS:
        out_path = exports_dir / f"strong-model-{sp}.jsonl"
        atomic_write_jsonl(out_path, exports[sp])
        export_hashes[f"strong-model-{sp}.jsonl"] = hashlib.sha256(out_path.read_bytes()).hexdigest()

    (corpus_dir / "agreement_receipts.json").write_text(
        json.dumps(
            {
                "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "manifest_sha256": manifest_sha,
                "referee_a": spec_a.name,
                "referee_b": spec_b.name,
                "receipts": receipts,
            },
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf-8",
    )

    total_accepted = agg_by_split["train"]["accepted"] + agg_by_split["dev"]["accepted"]
    total_clips = agg_by_split["train"]["total"] + agg_by_split["dev"]["total"]
    dev_accepted = agg_by_split["dev"]["accepted"]
    dev_total = agg_by_split["dev"]["total"]

    summary = {
        "run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "evidence_level": "strong-model",
        "hardware": hardware_info(),
        "manifest_sha256": manifest_sha,
        "validation_controls_manifest_sha256": val_summary["controls_manifest_sha256"],
        "splits": split_counts,
        "referees": {
            "A": {
                "referee": dec_a["referee"],
                "runtime": dec_a["runtime"],
                "gpu_memory": dec_a["gpu_memory"],
                "stats": dec_a["stats"],
            },
            "B": {
                "referee": dec_b["referee"],
                "runtime": dec_b["runtime"],
                "gpu_memory": dec_b["gpu_memory"],
                "stats": dec_b["stats"],
            },
        },
        "acceptance": {
            "overall": {
                "accepted": total_accepted,
                "unresolved": total_clips - total_accepted,
                "total": total_clips,
                "accepted_rate": round(total_accepted / total_clips, 4) if total_clips else 0.0,
                "target_ge_60_of_183": total_accepted >= 60,
            },
            "train": {
                **dict(agg_by_split["train"]),
                "accepted_rate": round(agg_by_split["train"]["accepted"] / agg_by_split["train"]["total"], 4),
                "unresolved_reasons": dict(reason_counts["train"]),
            },
            "dev": {
                **dict(agg_by_split["dev"]),
                "accepted_rate": round(dev_accepted / dev_total, 4),
                "target_ge_30_of_40": dev_accepted >= 30,
                "unresolved_reasons": dict(reason_counts["dev"]),
            },
        },
        "exports_sha256": export_hashes,
    }
    (corpus_dir / "corpus_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (HERE / "corpus_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("\n=== Strong-Model Reference Summary ===", flush=True)
    print(json.dumps(summary["acceptance"], indent=2), flush=True)


if __name__ == "__main__":
    main()
