"""Complete CPU-only (4 threads) multi-family ASR leaderboard (expT).

Benchmarks all remaining distinct non-referee ASR models on disk strictly on CPU
(4 threads, zero GPU usage) across:
  - strong-model-dev.jsonl (40 clips: 27 accepted + 13 unresolved retained in denom)
  - audio/moneo-voice-tests/call2 (26 owner known-text clips, 17 merchant mentions)
NEVER touches the 86 sealed test clips. Never promotes referee families (cohere,
voxtral, granite-5.0) on strong-model-dev.

Evaluates every model BOTH raw AND + ledger_resolver (with all 16 absent
distractors loaded in the ontology).

Checkpoints privately to `audio/experiments/expT/all_asr_matrix_raw.json` after
every single model, and writes clean aggregate-only leaderboard metrics to
`research/voice-duplex/experiments/expT-ledger-biasing/asr_matrix_summary.json`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
EXPS_DIR = HERE.parent / "expS-callbench"
EXPR_DIR = HERE.parent / "expR-strong-references"

DEV_JSONL = REPO / "audio" / "exports" / "strong-model-dev.jsonl"
CALL2_DIR = REPO / "audio" / "moneo-voice-tests" / "call2"
MODELS_DIR = REPO / "audio" / "moneo-voice-tests" / "models"
EXPM_DIR = REPO / "audio" / "experiments" / "expM"
PRIV_DIR = REPO / "audio" / "experiments" / "expT"
PREV_RAW_PATH = PRIV_DIR / "asr_challengers_raw.json"
MATRIX_RAW_PATH = PRIV_DIR / "all_asr_matrix_raw.json"
SUMMARY_OUT_PATH = HERE / "asr_matrix_summary.json"

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(EXPR_DIR))
sys.path.insert(0, str(EXPS_DIR))

from audio_utils import RATE, read_wav_16k  # noqa: E402
from ledger_resolver import LedgerOntology, LedgerResolver  # noqa: E402
from normalize import extract_slots  # noqa: E402

VALID_HINTS = [
    "groceries", "transport", "restaurants", "salary", "coffee", "laundry",
    "subscriptions", "rent", "insurance", "budget", "books", "stocks",
    "Amazon", "Lidl", "Starbucks", "Netflix", "Spotify", "Netto", "Rewe",
    "Uber", "ChatGPT", "N26", "Scalable", "euros", "dollars", "cents",
]
ABSENT_DISTRACTORS = [
    "crypto", "bitcoin", "mortgage", "brokerage", "holiday fund", "petcare",
    "Aldi", "Penny", "Edeka", "Trade Republic", "Commerzbank", "Klarna", "PayPal",
    "Vodafone", "Ikea", "Ryanair",
]
HINT_PROMPT = (
    "Personal finance voice request. Known terms: "
    + ", ".join(VALID_HINTS + ABSENT_DISTRACTORS)
    + "."
)

DISTRACTOR_LOADED_LEDGER = LedgerOntology(
    merchants=(
        "Amazon", "Lidl", "Starbucks", "Netflix", "Spotify",
        "Netto", "Rewe", "Uber", "ChatGPT", "Scalable",
        "Aldi", "Penny", "Edeka", "Trade Republic", "Commerzbank",
        "Klarna", "PayPal", "Vodafone", "Ikea", "Ryanair",
    ),
    categories=(
        "groceries", "transport", "restaurants", "salary", "coffee",
        "laundry", "subscriptions", "rent", "insurance", "books", "stocks", "budget",
        "crypto", "bitcoin", "mortgage", "brokerage", "holiday fund", "petcare",
    ),
    accounts=("N26", "checking", "savings", "wallet", "Trade Republic", "Commerzbank"),
    recurring_payees=("Netflix", "Spotify", "ChatGPT", "Vodafone"),
    periods=("this month", "last month", "this year", "yesterday", "today"),
)

# Hotwords list for sherpa-onnx Parakeet TDT v3 (active ledger merchants/accounts + all 16 absent distractors)
SHERPA_HOTWORDS = [
    "Rewe", "Lidl", "Netto", "Amazon", "Netflix", "Spotify", "Uber",
    "Starbucks", "Scalable", "ChatGPT", "N26",
    "Aldi", "Penny", "Edeka", "Trade Republic", "Commerzbank", "Klarna",
    "PayPal", "Vodafone", "Ikea", "Ryanair",
    "crypto", "bitcoin", "mortgage", "brokerage", "holiday fund", "petcare",
]


def pct(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    s = sorted(xs)
    if q == 50.0:
        m = len(s) // 2
        return round(float(s[m] if len(s) % 2 else (s[m - 1] + s[m]) / 2.0), 1)
    idx = max(0, min(len(s) - 1, math.ceil(q / 100.0 * len(s)) - 1))
    return round(float(s[idx]), 1)


def _slot_key(slots: dict[str, Any]) -> dict[str, Any]:
    mon = sorted(
        (int(m["minor"]), str(m["currency"]).upper())
        for m in slots.get("monetary_tuples", [])
        if m.get("polarity", "asserted") == "asserted"
    )
    return {
        "monetary": mon,
        "categories": sorted(set(slots.get("categories", []))),
        "merchants_accounts": sorted(set(slots.get("merchants_accounts", []))),
        "periods": sorted(set(slots.get("periods", []))),
    }


def _invented_distractors(hyp_text: str, ref_text: str) -> list[str]:
    hyp_low = " " + re.sub(r"[^a-z0-9 ]+", " ", (hyp_text or "").lower()) + " "
    ref_low = " " + re.sub(r"[^a-z0-9 ]+", " ", (ref_text or "").lower()) + " "
    found = []
    for d in ABSENT_DISTRACTORS:
        dl = d.lower()
        if f" {dl} " in hyp_low and f" {dl} " not in ref_low:
            found.append(d)
    return found


def load_dev_clips() -> list[dict[str, Any]]:
    rows = [
        json.loads(line)
        for line in DEV_JSONL.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    out = []
    for r in rows:
        p = REPO / "audio" / "moneo-voice-tests" / r["audio"]
        if not p.is_file():
            p = REPO / "audio" / r["audio"]
        pcm = np.frombuffer(read_wav_16k(p), dtype="<i2").astype(np.float32) / 32768.0
        out.append({**r, "wav_path": str(p), "pcm": pcm, "dur_s": round(len(pcm) / RATE, 3)})
    return out


def load_call2_clips() -> list[dict[str, Any]]:
    truth = json.loads((CALL2_DIR / "truth.json").read_text(encoding="utf-8"))
    out = []
    for fname, ref_text in sorted(truth.items()):
        p = CALL2_DIR / fname
        pcm = np.frombuffer(read_wav_16k(p), dtype="<i2").astype(np.float32) / 32768.0
        out.append({
            "id": fname,
            "status": "accepted",
            "text": ref_text,
            "slots": asdict(extract_slots(ref_text)),
            "wav_path": str(p),
            "pcm": pcm,
            "dur_s": round(len(pcm) / RATE, 3),
        })
    return out


def run_gguf_cpu(
    arm_name: str,
    model_path: Path,
    clips: list[dict[str, Any]],
    *,
    prefer_stream: bool = False,
    language: str | None = "en",
    hint_mode: str | None = None,  # None | "prompt" | "vocabulary"
    chunk_samples: int = 2560,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    import transcribe_cpp as tc

    t_load0 = time.perf_counter()
    model = tc.Model(str(model_path), backend="cpu")
    load_ms = round((time.perf_counter() - t_load0) * 1000.0, 1)
    caps = model.capabilities
    supports_streaming = bool(caps.supports_streaming)
    use_stream = bool(prefer_stream and supports_streaming and hint_mode is None)

    meta = {
        "model_file": model_path.name,
        "size_mb": round(model_path.stat().st_size / (1024 * 1024), 1),
        "backend": "CPU 4t",
        "supports_streaming": supports_streaming,
        "mode": "streaming" if use_stream else "endpoint",
        "hint_mode": hint_mode or "none",
        "load_ms": load_ms,
        "languages_count": len(caps.languages) if caps.languages else 0,
    }

    res: dict[str, dict[str, Any]] = {}
    try:
        # Warmup on 1s silence
        with model.session(n_threads=4) as wsess:
            try:
                if use_stream:
                    try:
                        wst = wsess.stream(language=language)
                    except Exception:
                        wst = wsess.stream(language=None)
                    with wst:
                        wst.feed(np.zeros(RATE, dtype=np.float32))
                        wst.finalize()
                else:
                    try:
                        wsess.run(np.zeros(RATE, dtype=np.float32), language=language, timestamps="none")
                    except Exception:
                        wsess.run(np.zeros(RATE, dtype=np.float32), timestamps="none")
            except Exception:
                pass

        if use_stream:
            for c in clips:
                pcm = c["pcm"]
                with model.session(n_threads=4) as sess:
                    try:
                        st = sess.stream(language=language)
                    except (tc.UnsupportedRequest, tc.InvalidArgument, tc.NotImplementedByModel):
                        st = sess.stream(language=None)
                    with st:
                        t_feed = 0.0
                        for i in range(0, len(pcm), chunk_samples):
                            t0 = time.perf_counter()
                            st.feed(pcm[i : i + chunk_samples])
                            t_feed += (time.perf_counter() - t0) * 1000.0
                        t0 = time.perf_counter()
                        st.finalize()
                        text = st.text().full.strip()
                        fin_ms = (time.perf_counter() - t0) * 1000.0
                total_ms = t_feed + fin_ms
                res[c["id"]] = {
                    "text": text,
                    "feed_ms": round(t_feed, 1),
                    "finalize_ms": round(fin_ms, 1),
                    "decode_ms": round(total_ms, 1),
                    "dur_s": c["dur_s"],
                    "rtf": round((total_ms / 1000.0) / max(c["dur_s"], 0.001), 4),
                }
        else:
            with model.session(n_threads=4) as sess:
                for idx, c in enumerate(clips, 1):
                    pcm = c["pcm"]
                    t0 = time.perf_counter()
                    kwargs: dict[str, Any] = {"timestamps": "none"}
                    if language is not None:
                        kwargs["language"] = language
                    if hint_mode == "prompt":
                        kwargs["prompt"] = HINT_PROMPT
                    elif hint_mode == "vocabulary":
                        kwargs["vocabulary"] = VALID_HINTS + ABSENT_DISTRACTORS
                    try:
                        r = sess.run(pcm, **kwargs)
                    except (tc.UnsupportedRequest, tc.InvalidArgument, tc.NotImplementedByModel):
                        kwargs.pop("language", None)
                        try:
                            r = sess.run(pcm, **kwargs)
                        except (tc.UnsupportedRequest, tc.InvalidArgument, tc.NotImplementedByModel):
                            kwargs.pop("prompt", None)
                            kwargs.pop("vocabulary", None)
                            r = sess.run(pcm, **kwargs)
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    res[c["id"]] = {
                        "text": (r.text or "").strip(),
                        "decode_ms": round(dt_ms, 1),
                        "dur_s": c["dur_s"],
                        "rtf": round((dt_ms / 1000.0) / max(c["dur_s"], 0.001), 4),
                    }
                    if idx % 20 == 0 or idx == len(clips):
                        print(f"  [{arm_name}] {idx}/{len(clips)} p50={pct([v['decode_ms'] for v in res.values()], 50)}ms", flush=True)
    finally:
        model.close()
    return res, meta


def run_sherpa_parakeet_v3_int8(
    clips: list[dict[str, Any]],
    *,
    use_hotwords: bool,
    hotwords_score: float = 2.0,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    import sherpa_onnx

    sd = MODELS_DIR / "sherpa" / "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8"
    bpe_vocab_path = PRIV_DIR / "parakeet_v3_bpe.vocab"
    hw_path = PRIV_DIR / "sherpa_hotwords_with_distractors.txt"

    if use_hotwords:
        vlines = []
        for line in (sd / "tokens.txt").read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) == 2 and not parts[0].startswith("<"):
                vlines.append(f"{parts[0]}\t-{parts[1]}")
        bpe_vocab_path.write_text("\n".join(vlines) + "\n", encoding="utf-8")
        hw_path.write_text("\n".join(SHERPA_HOTWORDS) + "\n", encoding="utf-8")

    t_load0 = time.perf_counter()
    if use_hotwords:
        rec = sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=str(sd / "encoder.int8.onnx"),
            decoder=str(sd / "decoder.int8.onnx"),
            joiner=str(sd / "joiner.int8.onnx"),
            tokens=str(sd / "tokens.txt"),
            num_threads=4,
            model_type="nemo_transducer",
            decoding_method="modified_beam_search",
            max_active_paths=4,
            hotwords_file=str(hw_path),
            hotwords_score=hotwords_score,
            modeling_unit="bpe",
            bpe_vocab=str(bpe_vocab_path),
            provider="cpu",
        )
    else:
        rec = sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=str(sd / "encoder.int8.onnx"),
            decoder=str(sd / "decoder.int8.onnx"),
            joiner=str(sd / "joiner.int8.onnx"),
            tokens=str(sd / "tokens.txt"),
            num_threads=4,
            model_type="nemo_transducer",
            decoding_method="greedy_search",
            provider="cpu",
        )
    load_ms = round((time.perf_counter() - t_load0) * 1000.0, 1)

    # Warmup on 1s silence
    wst = rec.create_stream()
    wst.accept_waveform(RATE, np.zeros(RATE, dtype=np.float32))
    rec.decode_stream(wst)

    res: dict[str, dict[str, Any]] = {}
    for idx, c in enumerate(clips, 1):
        t0 = time.perf_counter()
        st = rec.create_stream()
        st.accept_waveform(RATE, c["pcm"])
        rec.decode_stream(st)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        res[c["id"]] = {
            "text": (st.result.text or "").strip(),
            "decode_ms": round(dt_ms, 1),
            "dur_s": c["dur_s"],
            "rtf": round((dt_ms / 1000.0) / max(c["dur_s"], 0.001), 4),
        }
        if idx % 20 == 0 or idx == len(clips):
            print(f"  [sherpa_v3_int8 {'+hw' if use_hotwords else 'raw'}] {idx}/{len(clips)} p50={pct([v['decode_ms'] for v in res.values()], 50)}ms", flush=True)

    meta = {
        "model_file": "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8",
        "size_mb": round(sum(p.stat().st_size for p in sd.glob("*.onnx")) / (1024 * 1024), 1),
        "backend": "CPU INT8 4t (sherpa-onnx)",
        "supports_streaming": False,
        "mode": "endpoint",
        "hint_mode": f"bpe_hotwords(score={hotwords_score})" if use_hotwords else "none",
        "load_ms": load_ms,
        "languages_count": 25,
    }
    return res, meta


def score_split(
    clips: list[dict[str, Any]],
    preds: dict[str, dict[str, Any]],
    resolver: LedgerResolver,
) -> dict[str, Any]:
    """Score both raw and +ledger_resolver (distractor-loaded) on a dataset split."""
    accepted_n = 0
    unresolved_n = 0
    raw_exact = 0
    res_exact = 0
    raw_merch_hit = 0
    res_merch_hit = 0
    merch_gold = 0
    raw_merch_fp = 0
    res_merch_fp = 0
    raw_inv = 0
    res_inv = 0
    unr_merch_rec = 0

    dec_ms: list[float] = []
    fin_ms: list[float] = []
    tot_audio = 0.0
    tot_compute = 0.0

    for c in clips:
        cid = c["id"]
        if cid not in preds:
            continue
        p = preds[cid]
        raw_txt = p["text"]
        r = resolver.resolve(raw_txt)
        res_txt = r.resolved_text

        dec_ms.append(p["decode_ms"])
        if "finalize_ms" in p:
            fin_ms.append(p["finalize_ms"])
        tot_audio += c["dur_s"]
        tot_compute += p["decode_ms"] / 1000.0

        ref_text = c.get("text") or " ".join((c.get("referees") or {}).values())
        raw_inv += len(_invented_distractors(raw_txt, ref_text))
        res_inv += len(_invented_distractors(res_txt, ref_text))

        if c["status"] != "accepted":
            unresolved_n += 1
            unr_merch_rec += sum(
                1 for e in r.resolutions if e.entity_type in ("merchant", "account", "recurring_payee")
            )
            continue

        accepted_n += 1
        gold_sk = _slot_key(c["slots"])
        raw_sk = _slot_key(asdict(extract_slots(raw_txt)))
        res_sk = _slot_key(asdict(extract_slots(res_txt)))

        if raw_sk == gold_sk:
            raw_exact += 1
        if res_sk == gold_sk:
            res_exact += 1

        gm = set(gold_sk["merchants_accounts"])
        rm = set(raw_sk["merchants_accounts"])
        lm = set(res_sk["merchants_accounts"])
        merch_gold += len(gm)
        raw_merch_hit += len(gm & rm)
        res_merch_hit += len(gm & lm)
        raw_merch_fp += len(rm - gm)
        res_merch_fp += len(lm - gm)

    out: dict[str, Any] = {
        "clips_scored": len(dec_ms),
        "accepted_scored": accepted_n,
        "unresolved_in_denom": unresolved_n,
        "raw_exact_slots": raw_exact,
        "res_exact_slots": res_exact,
        "raw_exact_pct": round(100.0 * raw_exact / max(accepted_n, 1), 1),
        "res_exact_pct": round(100.0 * res_exact / max(accepted_n, 1), 1),
        "raw_merchant_recall": f"{raw_merch_hit}/{merch_gold}",
        "res_merchant_recall": f"{res_merch_hit}/{merch_gold}",
        "raw_merchant_pct": round(100.0 * raw_merch_hit / max(merch_gold, 1), 1),
        "res_merchant_pct": round(100.0 * res_merch_hit / max(merch_gold, 1), 1),
        "raw_merch_fp": raw_merch_fp,
        "res_merch_fp": res_merch_fp,
        "unresolved_merch_recoveries": unr_merch_rec,
        "raw_invented": raw_inv,
        "res_invented": res_inv,
        "decode_ms_p50": pct(dec_ms, 50),
        "decode_ms_p95": pct(dec_ms, 95),
        "rtf_total": round(tot_compute / max(tot_audio, 0.001), 4),
    }
    if fin_ms:
        out["finalize_ms_p50"] = pct(fin_ms, 50)
        out["finalize_ms_p95"] = pct(fin_ms, 95)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None, help="Run only these arm names")
    ap.add_argument("--skip", nargs="*", default=[], help="Skip these arm names")
    ap.add_argument("--force", action="store_true", help="Re-run arms even if checkpointed")
    args = ap.parse_args()

    PRIV_DIR.mkdir(parents=True, exist_ok=True)
    dev_clips = load_dev_clips()
    call2_clips = load_call2_clips()
    all_clips = [
        {**c, "id": f"dev::{c['id']}", "_split": "dev", "_raw_id": c["id"]}
        for c in dev_clips
    ] + [
        {**c, "id": f"call2::{c['id']}", "_split": "call2", "_raw_id": c["id"]}
        for c in call2_clips
    ]
    print(f"Loaded {len(dev_clips)} dev + {len(call2_clips)} call2 clips ({len(all_clips)} total)", flush=True)

    # Load existing checkpoint if present
    if MATRIX_RAW_PATH.is_file():
        state = json.loads(MATRIX_RAW_PATH.read_text(encoding="utf-8"))
    else:
        state = {"models": {}, "meta": {}, "errors": {}}

    # Seed from previous expT benchmark (`asr_challengers_raw.json`) for apples-to-apples leaderboard
    if PREV_RAW_PATH.is_file():
        prev = json.loads(PREV_RAW_PATH.read_text(encoding="utf-8"))
        prev_meta_map = {
            "nemotron_3.5_cpu4": ("nemotron-3.5-asr-streaming-0.6b-Q8_0.gguf", "CPU 4t", True, "streaming"),
            "nemotron_3.5_vulkan": ("nemotron-3.5-asr-streaming-0.6b-Q8_0.gguf", "Vulkan GPU (prev)", True, "streaming"),
            "parakeet_v3_cpu4": ("parakeet-tdt-0.6b-v3-Q8_0.gguf", "CPU 4t", False, "endpoint"),
            "parakeet_v3_vulkan": ("parakeet-tdt-0.6b-v3-Q8_0.gguf", "Vulkan GPU (prev)", False, "endpoint"),
            "moonshine_med_cpu4": ("moonshine-streaming-medium-Q8_0.gguf", "CPU 4t", True, "endpoint"),
        }
        for k, (mfile, bk, supp_st, mode) in prev_meta_map.items():
            if k in prev.get("dev_transcripts", {}) and k not in state["models"]:
                state["models"][k] = {
                    "dev": prev["dev_transcripts"][k],
                    "call2": prev["call2_transcripts"][k],
                }
                state["meta"][k] = {
                    "model_file": mfile,
                    "backend": bk,
                    "supports_streaming": supp_st,
                    "mode": mode,
                    "hint_mode": "none",
                }

    # Ordered from fastest to slowest (CPU 4t only; zero GPU!)
    jobs: list[dict[str, Any]] = [
        {"name": "parakeet_110m_cpu4", "kind": "gguf", "path": MODELS_DIR / "parakeet-tdt_ctc-110m" / "parakeet-tdt_ctc-110m-Q8_0.gguf", "lang": None, "stream": False},
        {"name": "nemotron_en_0.6b_cpu4", "kind": "gguf", "path": MODELS_DIR / "nemotron-speech-streaming-en-0.6b" / "nemotron-speech-streaming-en-0.6b-Q8_0.gguf", "lang": "en", "stream": True},
        {"name": "parakeet_tdt_v2_cpu4", "kind": "gguf", "path": MODELS_DIR / "parakeet-tdt-0.6b-v2" / "parakeet-tdt-0.6b-v2-Q8_0.gguf", "lang": None, "stream": False},
        {"name": "parakeet_unified_en_cpu4", "kind": "gguf", "path": MODELS_DIR / "parakeet-unified-en-0.6b" / "parakeet-unified-en-0.6b-Q8_0.gguf", "lang": None, "stream": False},
        {"name": "parakeet_ultra_cpu4", "kind": "gguf", "path": MODELS_DIR / "parakeet-ultra" / "parakeet-ultra-Q8_0.gguf", "lang": None, "stream": False},
        {"name": "underdog_bark_3.0_cpu4", "kind": "gguf", "path": EXPM_DIR / "underdog-bark-3.0-cee1f12dfe250983ed4987f7b4a95f4577c2cb97.gguf", "lang": None, "stream": False},
        {"name": "sherpa_parakeet_v3_int8_raw", "kind": "sherpa", "hotwords": False},
        {"name": "sherpa_parakeet_v3_int8_hotwords", "kind": "sherpa", "hotwords": True},
        {"name": "canary_180m_flash_cpu4", "kind": "gguf", "path": MODELS_DIR / "canary-180m-flash" / "canary-180m-flash-Q8_0.gguf", "lang": "en", "stream": False},
        {"name": "rumble_2_flash_0.5b_raw_cpu4", "kind": "gguf", "path": EXPM_DIR / "rumble-6a3c0435743af7d01bc2111a1698f4c73b194ab5.gguf", "lang": "en", "stream": False, "hint": None},
        {"name": "rumble_2_flash_0.5b_hinted_cpu4", "kind": "gguf", "path": EXPM_DIR / "rumble-6a3c0435743af7d01bc2111a1698f4c73b194ab5.gguf", "lang": "en", "stream": False, "hint": "prompt"},
        {"name": "canary_1b_v2_cpu4", "kind": "gguf", "path": MODELS_DIR / "canary-1b-v2" / "canary-1b-v2-Q8_0.gguf", "lang": "en", "stream": False},
        {"name": "whisper_base_en_raw_cpu4", "kind": "gguf", "path": MODELS_DIR / "whisper-base.en" / "whisper-base.en-Q8_0.gguf", "lang": "en", "stream": False, "hint": None},
        {"name": "whisper_base_en_hinted_cpu4", "kind": "gguf", "path": MODELS_DIR / "whisper-base.en" / "whisper-base.en-Q8_0.gguf", "lang": "en", "stream": False, "hint": "prompt"},
        {"name": "whisper_v3_turbo_raw_cpu4", "kind": "gguf", "path": MODELS_DIR / "whisper-large-v3-turbo" / "whisper-large-v3-turbo-Q8_0.gguf", "lang": "en", "stream": False, "hint": None},
        {"name": "whisper_v3_turbo_hinted_cpu4", "kind": "gguf", "path": MODELS_DIR / "whisper-large-v3-turbo" / "whisper-large-v3-turbo-Q8_0.gguf", "lang": "en", "stream": False, "hint": "prompt"},
    ]

    for job in jobs:
        name = job["name"]
        if args.only is not None and name not in args.only:
            continue
        if name in args.skip:
            continue
        if name in state["models"] and not args.force:
            print(f"[SKIP cached] {name}", flush=True)
            continue

        print(f"\n>>> Running {name} (CPU 4t)...", flush=True)
        t_start = time.perf_counter()
        try:
            if job["kind"] == "sherpa":
                raw_out, meta = run_sherpa_parakeet_v3_int8(all_clips, use_hotwords=job["hotwords"])
            else:
                if not job["path"].is_file():
                    raise FileNotFoundError(str(job["path"]))
                raw_out, meta = run_gguf_cpu(
                    name,
                    job["path"],
                    all_clips,
                    prefer_stream=job.get("stream", False),
                    language=job.get("lang"),
                    hint_mode=job.get("hint"),
                )
            dev_map = {c["_raw_id"]: raw_out[c["id"]] for c in all_clips if c["_split"] == "dev"}
            call2_map = {c["_raw_id"]: raw_out[c["id"]] for c in all_clips if c["_split"] == "call2"}
            state["models"][name] = {"dev": dev_map, "call2": call2_map}
            state["meta"][name] = meta
            state["errors"].pop(name, None)
            elapsed = round(time.perf_counter() - t_start, 1)
            print(f"<<< Finished {name} in {elapsed}s (mode={meta['mode']}, stream_cap={meta['supports_streaming']})", flush=True)
        except Exception as exc:
            state["errors"][name] = f"{type(exc).__name__}: {exc}"
            print(f"<<< FAILED {name}: {state['errors'][name]}", flush=True)

        # Checkpoint privately after EVERY model
        state["timestamp_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        MATRIX_RAW_PATH.write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Compute full aggregate leaderboard (zero PII / transcripts)
    resolver = LedgerResolver(DISTRACTOR_LOADED_LEDGER)
    leaderboard: dict[str, Any] = {}
    for name, split_maps in state["models"].items():
        dev_sc = score_split(dev_clips, split_maps["dev"], resolver)
        call2_sc = score_split(call2_clips, split_maps["call2"], resolver)
        leaderboard[name] = {
            "meta": state["meta"].get(name, {}),
            "dev": dev_sc,
            "call2": call2_sc,
        }

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dev_clips_total": len(dev_clips),
        "dev_clips_accepted": sum(1 for c in dev_clips if c["status"] == "accepted"),
        "call2_clips_total": len(call2_clips),
        "absent_distractors_count": len(ABSENT_DISTRACTORS),
        "errors": state.get("errors", {}),
        "leaderboard": leaderboard,
    }
    SUMMARY_OUT_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("\n================ UNIFIED MULTI-FAMILY ASR LEADERBOARD (RAW -> +RESOLVER w/ 16 DISTRACTORS) ================")
    print(f"{'Model':<34} {'Mode':<9} {'DevExact':>11} {'DevMrc':>11} {'Unr':>4} {'DevRTF':>7} {'DevP95':>7} | {'C2Exact':>11} {'C2Mrc':>11} {'Inv':>5} {'C2RTF':>7} {'C2P95':>7}")
    for name, row in leaderboard.items():
        m = row["meta"]
        d = row["dev"]
        c = row["call2"]
        inv_tot = f"{d['raw_invented']+c['raw_invented']}->{d['res_invented']+c['res_invented']}"
        print(
            f"{name:<34} {m.get('mode','?'):<9} "
            f"{d['raw_exact_slots']:>2}->{d['res_exact_slots']:<2}/{d['accepted_scored']:<2}   "
            f"{d['raw_merchant_recall']:>5}->{d['res_merchant_recall']:<5} {d['unresolved_merch_recoveries']:>4} "
            f"{d['rtf_total']:>7.3f} {str(d['decode_ms_p95']):>7} | "
            f"{c['raw_exact_slots']:>2}->{c['res_exact_slots']:<2}/{c['accepted_scored']:<2}   "
            f"{c['raw_merchant_recall']:>5}->{c['res_merchant_recall']:<5} {inv_tot:>5} "
            f"{c['rtf_total']:>7.3f} {str(c['decode_ms_p95']):>7}"
        )
    print(f"\nSaved private transcripts to {MATRIX_RAW_PATH}")
    print(f"Saved aggregate leaderboard to {SUMMARY_OUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
