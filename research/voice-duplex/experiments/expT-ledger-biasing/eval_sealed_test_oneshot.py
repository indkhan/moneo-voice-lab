"""ONE-SHOT sealed evaluation on the 86 real-human unseen-speaker test clips (`audio/manifest.json` split=='test').

STRICT SPLIT HYGIENE:
- Refuses to execute unless `--allow-sealed-one-shot` is explicitly passed.
- Uses ONLY the frozen expR two-referee strong-model pair (`cohere-transcribe-03-2026` +
  `voxtral-mini-4b-realtime-2602`, Vulkan GPU) to build private `audio/exports/strong-model-test.jsonl`.
- Evaluates our frozen multi-family ASR + `ledger_resolver` winners ONCE with all 16 absent
  distractors active, reporting honest aggregate metrics (accepted + unresolved in denominator)
  to `research/voice-duplex/experiments/expT-ledger-biasing/sealed_test_summary.json` (zero PII).
- Keeps ALL transcripts, clip IDs, and speaker mappings strictly under gitignored `audio/`.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

os.environ["GGML_VK_VISIBLE_DEVICES"] = "1"

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
EXPJ_DIR = HERE.parent / "expJ-live-call"
EXPR_DIR = HERE.parent / "expR-strong-references"
EXPS_DIR = HERE.parent / "expS-callbench"

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(EXPJ_DIR))
sys.path.insert(0, str(EXPR_DIR))
sys.path.insert(0, str(EXPS_DIR))

from audio_utils import RATE, read_wav_16k  # noqa: E402
from bench_vulkan_winners import (  # noqa: E402
    DISTRACTOR_LOADED_LEDGER,
    EXPM_DIR,
    HINT_PROMPT,
    MODELS_DIR,
    pct,
    run_vulkan_model,
    score_confirm_check,
    score_split,
)
from ledger_resolver import LedgerResolver  # noqa: E402
from normalize import evaluate_agreement  # noqa: E402
from referee import AUDIO, EXPR_AUDIO, decode_clips_with_referee, hardware_info, validate_referee_pair  # noqa: E402
from run_corpus import atomic_write_jsonl, check_validation_passed  # noqa: E402

PRIV_DIR = REPO / "audio" / "experiments" / "expT"
OUT_PRIV_PATH = PRIV_DIR / "sealed_test_raw.json"
OUT_PUB_PATH = HERE / "sealed_test_summary.json"
NEMOTRON_PATH = MODELS_DIR / "nemotron-3.5-asr-streaming-0.6b" / "nemotron-3.5-asr-streaming-0.6b-Q8_0.gguf"


def load_sealed_test_clips(audio_root: Path) -> tuple[list[dict[str, Any]], str]:
    audio_root = audio_root.resolve()
    manifest_bytes = (audio_root / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    clips: list[dict[str, Any]] = []
    for rec in manifest["recordings"]:
        if rec["split"] != "test":
            continue
        for seg in rec["segments"]:
            wav_path = (audio_root / seg["wav"]).resolve()
            if not wav_path.is_file():
                raise ValueError(f"Missing sealed test wav: {wav_path}")
            clips.append({
                "id": seg["id"],
                "speaker": rec["speaker"],
                "recording": rec["id"],
                "split": "test",
                "start": seg["start"],
                "end": seg["end"],
                "audio": seg["wav"],
                "wav_path": wav_path,
                "frames": seg["end"] - seg["start"],
            })
    assert len(clips) == 86 and all(c["split"] == "test" for c in clips), f"Expected 86 test clips, got {len(clips)}"
    return clips, hashlib.sha256(manifest_bytes).hexdigest()


def run_nemotron_streaming_cpu(clips: list[dict[str, Any]], *, flush_silence_ms: int = 0) -> dict[str, dict[str, Any]]:
    import transcribe_cpp as tc

    model = tc.Model(str(NEMOTRON_PATH), backend="cpu")
    chunk_samples = int(RATE * 0.08)  # 80 ms chunks matching live call
    flush = np.zeros(int(RATE * flush_silence_ms // 1000), dtype=np.float32) if flush_silence_ms > 0 else None
    out: dict[str, dict[str, Any]] = {}
    try:
        for c in clips:
            pcm = c["pcm"]
            t_tot0 = time.perf_counter()
            with model.session(n_threads=4) as sess:
                try:
                    stream = sess.stream(language="en")
                except tc.UnsupportedRequest:
                    stream = sess.stream(language=None)
                with stream:
                    for pos in range(0, len(pcm), chunk_samples):
                        stream.feed(pcm[pos : pos + chunk_samples])
                    t_fin0 = time.perf_counter()
                    if flush is not None:
                        stream.feed(flush)
                    stream.finalize()
                    txt = stream.text().full.strip()
                    fin_ms = (time.perf_counter() - t_fin0) * 1000.0
            tot_ms = (time.perf_counter() - t_tot0) * 1000.0
            out[c["id"]] = {
                "text": txt,
                "decode_ms": round(tot_ms, 1),
                "finalize_ms": round(fin_ms, 1),
                "dur_s": c["dur_s"],
                "rtf": round((tot_ms / 1000.0) / max(c["dur_s"], 0.001), 4),
            }
    finally:
        model.close()
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--allow-sealed-one-shot", action="store_true")
    ap.add_argument("--flush-silence-ms", type=int, default=0)
    args = ap.parse_args()
    if not args.allow_sealed_one_shot:
        raise SystemExit("Refusing to open sealed 86-clip real-human test split without --allow-sealed-one-shot.")

    PRIV_DIR.mkdir(parents=True, exist_ok=True)
    raw_clips, manifest_sha = load_sealed_test_clips(AUDIO)
    print(f"[ONE-SHOT SEALED TEST] Loaded {len(raw_clips)} unseen-speaker real-human test clips.", flush=True)

    # 1. Generate two-referee strong-model references (frozen expR pair)
    spec_a, spec_b = validate_referee_pair("cohere-transcribe-03-2026", "voxtral-mini-4b-realtime-2602")
    check_validation_passed(EXPR_DIR / "validation_summary.json", spec_a.name, spec_b.name)
    items = [(c["id"], c["wav_path"]) for c in raw_clips]
    cache_root = EXPR_AUDIO / "cache_sealed_test"
    print(f"[referee A] {spec_a.name} (Vulkan)...", flush=True)
    dec_a = decode_clips_with_referee(spec_a, items, backend="vulkan", threads=4, cache_root=cache_root, fresh=False)
    print(f"[referee B] {spec_b.name} (Vulkan)...", flush=True)
    dec_b = decode_clips_with_referee(spec_b, items, backend="vulkan", threads=4, cache_root=cache_root, fresh=False)

    export_rows: list[dict[str, Any]] = []
    agg = Counter()
    reasons = Counter()
    scored_clips: list[dict[str, Any]] = []
    for c in raw_clips:
        cid = c["id"]
        ta = dec_a["clips"][cid]["text"]
        tb = dec_b["clips"][cid]["text"]
        ag = evaluate_agreement(ta, tb)
        agg["total"] += 1
        if ag["accepted"]:
            agg["accepted"] += 1
            if ag["agreed_slots"]["monetary_tuples"]:
                agg["accepted_with_money"] += 1
            if ag["agreed_slots"]["has_correction"]:
                agg["accepted_with_correction"] += 1
        else:
            agg["unresolved"] += 1
            for r in ag["reasons"]:
                reasons[r] += 1
        row = {
            "id": cid,
            "speaker": c["speaker"],
            "recording": c["recording"],
            "split": "test",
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
            "referees": {spec_a.name: ta, spec_b.name: tb},
        }
        export_rows.append(row)
        pcm = np.frombuffer(read_wav_16k(c["wav_path"]), dtype="<i2").astype(np.float32) / 32768.0
        scored_clips.append({**row, "wav_path": str(c["wav_path"]), "pcm": pcm, "dur_s": round(len(pcm) / RATE, 3)})

    out_jsonl = AUDIO / "exports" / "strong-model-test.jsonl"
    atomic_write_jsonl(out_jsonl, export_rows)
    test_jsonl_sha = hashlib.sha256(out_jsonl.read_bytes()).hexdigest()
    print(f"[referees] accepted={agg['accepted']}/{agg['total']} ({100.0*agg['accepted']/agg['total']:.1f}%), unresolved={agg['unresolved']}", flush=True)

    # 2. Run frozen streaming incumbent + frozen Vulkan GPU challengers ONCE
    arms_raw: dict[str, dict[str, dict[str, Any]]] = {}
    arms_meta: dict[str, dict[str, Any]] = {}
    gpu_reports: dict[str, dict[str, Any]] = {}

    print("[arm] nemotron_3.5_cpu4 streaming...", flush=True)
    nem_preds = run_nemotron_streaming_cpu(scored_clips, flush_silence_ms=args.flush_silence_ms)
    arms_raw["nemotron_3.5_cpu4"] = nem_preds
    arms_meta["nemotron_3.5_cpu4"] = {"backend": "CPU 4t streaming", "flush_silence_ms": args.flush_silence_ms}
    gpu_reports["nemotron_3.5_cpu4"] = {"passed": True, "peak_dedicated_delta_mib": 0.0, "post_warmup_shared_growth_mib": 0.0}

    jobs = [
        ("parakeet_v3", MODELS_DIR / "parakeet-tdt-0.6b-v3" / "parakeet-tdt-0.6b-v3-Q8_0.gguf", None, False),
        ("parakeet_ultra", MODELS_DIR / "parakeet-ultra" / "parakeet-ultra-Q8_0.gguf", None, False),
        ("parakeet_unified_en", MODELS_DIR / "parakeet-unified-en-0.6b" / "parakeet-unified-en-0.6b-Q8_0.gguf", None, False),
        ("rumble_2_flash_0.5b", EXPM_DIR / "rumble-6a3c0435743af7d01bc2111a1698f4c73b194ab5.gguf", "en", True),
    ]
    for label, path, lang, also_hinted in jobs:
        r_raw, r_hint, meta, grep = run_vulkan_model(label, path, scored_clips, language=lang, also_hinted=also_hinted)
        k_raw = f"{label}_raw_vulkan" if also_hinted else f"{label}_vulkan"
        arms_raw[k_raw] = r_raw
        arms_meta[k_raw] = {**meta, "hint_mode": "none"}
        gpu_reports[k_raw] = grep
        if r_hint is not None:
            k_hint = f"{label}_hinted_vulkan"
            arms_raw[k_hint] = r_hint
            arms_meta[k_hint] = {**meta, "hint_mode": "prompt"}
            gpu_reports[k_hint] = grep

    resolver = LedgerResolver(DISTRACTOR_LOADED_LEDGER)
    leaderboard: dict[str, Any] = {}
    for arm_name, preds in arms_raw.items():
        grep = gpu_reports[arm_name]
        gpu_ok = bool(grep.get("passed", False))
        entry: dict[str, Any] = {
            "meta": arms_meta[arm_name],
            "gpu_budget": {
                k: grep.get(k)
                for k in ("peak_dedicated_mib", "peak_dedicated_delta_mib", "post_warmup_shared_growth_mib", "passed")
            },
            "test_86": score_split(scored_clips, preds, resolver),
        }
        if arm_name != "nemotron_3.5_cpu4":
            entry["confirm_check_raw"] = score_confirm_check(scored_clips, nem_preds, preds, None, gpu_ok)
            entry["confirm_check_resolved"] = score_confirm_check(scored_clips, nem_preds, preds, resolver, gpu_ok)
        leaderboard[arm_name] = entry

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "evidence_level": "strong-model-sealed-test-one-shot",
        "hardware": hardware_info(),
        "manifest_sha256": manifest_sha,
        "strong_model_test_jsonl_sha256": test_jsonl_sha,
        "referee_acceptance": {
            **dict(agg),
            "accepted_rate": round(agg["accepted"] / max(1, agg["total"]), 4),
            "unresolved_reasons": dict(reasons),
        },
        "leaderboard": leaderboard,
    }
    OUT_PRIV_PATH.write_text(json.dumps({**summary, "arms_raw": arms_raw}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    OUT_PUB_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("\n================ ONE-SHOT SEALED 86-CLIP REAL-HUMAN TEST ================")
    for arm_name, r in leaderboard.items():
        t = r["test_86"]
        cc = r.get("confirm_check_resolved")
        cc_s = f" | P7 net={cc['net_reduction']:+d} inv={cc['invented_entities']} add_p95={cc['added_ms_p95']}ms pass={cc['passes_all_plan7_gates']}" if cc else ""
        print(
            f"{arm_name:<30} exact={t['raw_exact_slots']}->{t['res_exact_slots']}/{t['accepted_scored']} "
            f"({t['raw_exact_pct']}%->{t['res_exact_pct']}%) merch={t['raw_merchant_recall']}->{t['res_merchant_recall']} "
            f"inv={t['raw_invented']}->{t['res_invented']} p50={t['decode_ms_p50']}ms p95={t['decode_ms_p95']}ms{cc_s}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
