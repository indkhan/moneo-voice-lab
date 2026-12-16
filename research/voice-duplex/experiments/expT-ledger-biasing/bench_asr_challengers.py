"""Fast Multilingual GPU/CPU ASR Challenger Benchmark (expT).

Evaluates on the 40 strong-model-dev clips (`audio/exports/strong-model-dev.jsonl`)
and 26 owner known-text clips (`audio/moneo-voice-tests/call2`) — NEVER touching
any sealed test clips:
  - nemotron-3.5-asr-streaming-0.6b (CPU 4t streaming vs Vulkan GPU streaming)
  - parakeet-tdt-0.6b-v3 (CPU 4t endpoint vs Vulkan GPU endpoint; 25 EU languages incl. DE+EN)
  - moonshine-streaming-medium (CPU 4t streaming)

Saves raw per-clip transcripts and timings privately under `audio/experiments/expT/`.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
EXPJ_DIR = HERE.parent / "expJ-live-call"
EXPR_DIR = HERE.parent / "expR-strong-references"
EXPS_DIR = HERE.parent / "expS-callbench"

DEV_JSONL = REPO / "audio" / "exports" / "strong-model-dev.jsonl"
CALL2_DIR = REPO / "audio" / "moneo-voice-tests" / "call2"
MODELS_DIR = REPO / "audio" / "moneo-voice-tests" / "models"
OUT_DIR = REPO / "audio" / "experiments" / "expT"

NEMOTRON_PATH = MODELS_DIR / "nemotron-3.5-asr-streaming-0.6b" / "nemotron-3.5-asr-streaming-0.6b-Q8_0.gguf"
PARAKEET_V3_PATH = MODELS_DIR / "parakeet-tdt-0.6b-v3" / "parakeet-tdt-0.6b-v3-Q8_0.gguf"
MOONSHINE_MED_PATH = MODELS_DIR / "moonshine-streaming-medium" / "moonshine-streaming-medium-Q8_0.gguf"

sys.path.insert(0, str(EXPJ_DIR))
sys.path.insert(0, str(EXPR_DIR))
sys.path.insert(0, str(EXPS_DIR))

from audio_utils import RATE, read_wav_16k  # noqa: E402
from gpu_budget import GpuBudgetMonitor  # noqa: E402
from normalize import extract_slots  # noqa: E402

ABSENT_DISTRACTORS = [
    "crypto", "bitcoin", "mortgage", "brokerage", "holiday fund", "petcare",
    "Aldi", "Penny", "Edeka", "Trade Republic", "Commerzbank", "Klarna", "PayPal",
    "Vodafone", "Ikea", "Ryanair",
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
        slots = asdict(extract_slots(ref_text))
        out.append({
            "id": fname,
            "status": "accepted",
            "text": ref_text,
            "slots": slots,
            "wav_path": str(p),
            "pcm": pcm,
            "dur_s": round(len(pcm) / RATE, 3),
        })
    return out


def run_streaming_model(
    name: str,
    model_path: Path,
    backend: str,
    clips: list[dict[str, Any]],
    *,
    language: str | None = "en",
    chunk_samples: int = 2560,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any] | None]:
    if backend == "vulkan":
        os.environ["GGML_VK_VISIBLE_DEVICES"] = "1"
    import transcribe_cpp as tc

    gmon = None
    gpu_rep = None
    if backend == "vulkan":
        gmon = GpuBudgetMonitor(check_ollama=False, enforce=False)
        gmon.start()

    t_load0 = time.perf_counter()
    model = tc.Model(str(model_path), backend=backend)
    load_ms = round((time.perf_counter() - t_load0) * 1000.0, 1)

    res: dict[str, dict[str, Any]] = {}
    try:
        # Warmup on 1s silence
        with model.session(n_threads=4) as wsess:
            try:
                wst = wsess.stream(language=language)
            except (tc.UnsupportedRequest, tc.InvalidArgument, tc.NotImplementedByModel):
                wst = wsess.stream(language=None)
            with wst:
                wst.feed(np.zeros(RATE, dtype=np.float32))
                wst.finalize()
        if gmon is not None:
            gmon.mark_warmed()

        for idx, c in enumerate(clips, 1):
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
        print(
            f"[{name} ({backend})] n={len(clips)} load={load_ms}ms "
            f"fin_p50={pct([v['finalize_ms'] for v in res.values()], 50)}ms "
            f"fin_p95={pct([v['finalize_ms'] for v in res.values()], 95)}ms "
            f"tot_p50={pct([v['decode_ms'] for v in res.values()], 50)}ms",
            flush=True,
        )
    finally:
        if gmon is not None:
            gpu_rep = gmon.stop()
            gmon.close()
        model.close()
    return res, gpu_rep


def run_endpoint_model(
    name: str,
    model_path: Path,
    backend: str,
    clips: list[dict[str, Any]],
    *,
    language: str | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any] | None]:
    if backend == "vulkan":
        os.environ["GGML_VK_VISIBLE_DEVICES"] = "1"
    import transcribe_cpp as tc

    gmon = None
    gpu_rep = None
    if backend == "vulkan":
        gmon = GpuBudgetMonitor(check_ollama=False, enforce=False)
        gmon.start()

    t_load0 = time.perf_counter()
    model = tc.Model(str(model_path), backend=backend)
    load_ms = round((time.perf_counter() - t_load0) * 1000.0, 1)

    res: dict[str, dict[str, Any]] = {}
    try:
        with model.session(n_threads=4) as sess:
            # Warmup on 1s silence
            try:
                sess.run(np.zeros(RATE, dtype=np.float32), language=language, timestamps="none")
            except Exception:
                try:
                    sess.run(np.zeros(RATE, dtype=np.float32), timestamps="none")
                except Exception:
                    pass
            if gmon is not None:
                gmon.mark_warmed()

            for c in clips:
                pcm = c["pcm"]
                t0 = time.perf_counter()
                try:
                    r = sess.run(pcm, language=language, timestamps="none")
                except (tc.UnsupportedRequest, tc.InvalidArgument, tc.NotImplementedByModel):
                    r = sess.run(pcm, timestamps="none")
                dt_ms = (time.perf_counter() - t0) * 1000.0
                res[c["id"]] = {
                    "text": (r.text or "").strip(),
                    "decode_ms": round(dt_ms, 1),
                    "dur_s": c["dur_s"],
                    "rtf": round((dt_ms / 1000.0) / max(c["dur_s"], 0.001), 4),
                }
        print(
            f"[{name} ({backend})] n={len(clips)} load={load_ms}ms "
            f"dec_p50={pct([v['decode_ms'] for v in res.values()], 50)}ms "
            f"dec_p95={pct([v['decode_ms'] for v in res.values()], 95)}ms "
            f"rtf_tot={round(sum(v['decode_ms'] for v in res.values()) / 1000.0 / max(sum(v['dur_s'] for v in res.values()), 0.001), 4)}",
            flush=True,
        )
    finally:
        if gmon is not None:
            gpu_rep = gmon.stop()
            gmon.close()
        model.close()
    return res, gpu_rep


def summarize_dataset(
    clips: list[dict[str, Any]],
    outputs: dict[str, dict[str, dict[str, Any]]],
    primary_key: str,
) -> dict[str, Any]:
    primary = outputs[primary_key]
    accepted = [c for c in clips if c["status"] == "accepted"]
    summary: dict[str, Any] = {}
    for arm, preds in outputs.items():
        exact = 0
        wrong = 0
        caught = 0
        uncaught = 0
        needless = 0
        merch_gold = 0
        merch_hit = 0
        added_ms: list[float] = []
        dec_ms: list[float] = []
        fin_ms: list[float] = []
        tot_audio = sum(c["dur_s"] for c in clips)
        tot_compute = sum(preds[c["id"]]["decode_ms"] for c in clips) / 1000.0

        for c in clips:
            cid = c["id"]
            p = preds[cid]
            dec_ms.append(p["decode_ms"])
            if "finalize_ms" in p:
                fin_ms.append(p["finalize_ms"])
            n_fin = primary[cid].get("finalize_ms", primary[cid]["decode_ms"])
            added_ms.append(max(0.0, p["decode_ms"] - n_fin))

        for c in accepted:
            cid = c["id"]
            gold_sk = _slot_key(c["slots"])
            nem_sk = _slot_key(asdict(extract_slots(primary[cid]["text"])))
            arm_sk = _slot_key(asdict(extract_slots(preds[cid]["text"])))
            if arm_sk == gold_sk:
                exact += 1
            else:
                wrong += 1
            for m in gold_sk["merchants_accounts"]:
                merch_gold += 1
                if m in arm_sk["merchants_accounts"]:
                    merch_hit += 1
            if arm != primary_key:
                n_ok = (nem_sk == gold_sk)
                disagree = (nem_sk != arm_sk)
                if disagree:
                    if not n_ok:
                        caught += 1
                    else:
                        needless += 1
                elif not n_ok:
                    uncaught += 1

        row: dict[str, Any] = {
            "clips": len(clips),
            "accepted_scored": len(accepted),
            "exact_slots": exact,
            "wrong_slots": wrong,
            "merchant_recall": f"{merch_hit}/{merch_gold}",
            "decode_ms_p50": pct(dec_ms, 50),
            "decode_ms_p95": pct(dec_ms, 95),
            "rtf_total": round(tot_compute / max(tot_audio, 0.001), 4),
        }
        if fin_ms:
            row["finalize_ms_p50"] = pct(fin_ms, 50)
            row["finalize_ms_p95"] = pct(fin_ms, 95)
        if arm != primary_key:
            base_wrong = summary[primary_key]["wrong_slots"]
            row["confirm_caught"] = caught
            row["confirm_uncaught"] = uncaught
            row["confirm_needless"] = needless
            row["confirm_net_reduction"] = base_wrong - (uncaught + needless)
            row["added_ms_past_nemotron_p50"] = pct(added_ms, 50)
            row["added_ms_past_nemotron_p95"] = pct(added_ms, 95)
            row["passes_added_p95_le_250ms"] = (row["added_ms_past_nemotron_p95"] or 9999) <= 250.0
        summary[arm] = row
    return summary


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dev_clips = load_dev_clips()
    call2_clips = load_call2_clips()
    all_clips = [
        {**c, "id": f"dev::{c['id']}", "_split": "dev", "_raw_id": c["id"]}
        for c in dev_clips
    ] + [
        {**c, "id": f"call2::{c['id']}", "_split": "call2", "_raw_id": c["id"]}
        for c in call2_clips
    ]
    print(f"Loaded {len(dev_clips)} dev clips + {len(call2_clips)} call2 clips ({len(all_clips)} total)", flush=True)

    arms_cfg = [
        ("nemotron_3.5_cpu4", "stream", NEMOTRON_PATH, "cpu", "en"),
        ("nemotron_3.5_vulkan", "stream", NEMOTRON_PATH, "vulkan", "en"),
        ("parakeet_v3_cpu4", "endpoint", PARAKEET_V3_PATH, "cpu", None),
        ("parakeet_v3_vulkan", "endpoint", PARAKEET_V3_PATH, "vulkan", None),
        ("moonshine_med_cpu4", "endpoint", MOONSHINE_MED_PATH, "cpu", "en"),
    ]

    dev_outputs: dict[str, dict[str, dict[str, Any]]] = {}
    call2_outputs: dict[str, dict[str, dict[str, Any]]] = {}
    gpu_reports: dict[str, Any] = {}
    errors: dict[str, str] = {}

    for arm_name, mode, mpath, backend, lang in arms_cfg:
        try:
            if mode == "stream":
                raw, grep = run_streaming_model(arm_name, mpath, backend, all_clips, language=lang)
            else:
                raw, grep = run_endpoint_model(arm_name, mpath, backend, all_clips, language=lang)
            dev_outputs[arm_name] = {
                c["_raw_id"]: raw[c["id"]] for c in all_clips if c["_split"] == "dev"
            }
            call2_outputs[arm_name] = {
                c["_raw_id"]: raw[c["id"]] for c in all_clips if c["_split"] == "call2"
            }
            if grep is not None:
                gpu_reports[arm_name] = grep
        except Exception as exc:
            errors[arm_name] = f"{type(exc).__name__}: {exc}"
            print(f"[{arm_name}] FAILED: {errors[arm_name]}", flush=True)

    dev_summary = summarize_dataset(dev_clips, dev_outputs, "nemotron_3.5_cpu4")
    call2_summary = summarize_dataset(call2_clips, call2_outputs, "nemotron_3.5_cpu4")

    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "errors": errors,
        "gpu_reports": gpu_reports,
        "dev_summary": dev_summary,
        "call2_summary": call2_summary,
        "dev_transcripts": dev_outputs,
        "call2_transcripts": call2_outputs,
    }
    out_file = OUT_DIR / "asr_challengers_raw.json"
    out_file.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n=== DEV (40 clips, 27 accepted) ===")
    for k, v in dev_summary.items():
        print(f"  {k:<22} exact={v['exact_slots']}/{v['accepted_scored']} merch={v['merchant_recall']} "
              f"dec_p50={v['decode_ms_p50']}ms dec_p95={v['decode_ms_p95']}ms "
              f"fin_p95={v.get('finalize_ms_p95')}ms rtf={v['rtf_total']} "
              f"add_p95={v.get('added_ms_past_nemotron_p95')}ms net={v.get('confirm_net_reduction')}")
    print("\n=== CALL2 (26 known-text clips) ===")
    for k, v in call2_summary.items():
        print(f"  {k:<22} exact={v['exact_slots']}/{v['accepted_scored']} merch={v['merchant_recall']} "
              f"dec_p50={v['decode_ms_p50']}ms dec_p95={v['decode_ms_p95']}ms "
              f"fin_p95={v.get('finalize_ms_p95')}ms rtf={v['rtf_total']} "
              f"add_p95={v.get('added_ms_past_nemotron_p95')}ms net={v.get('confirm_net_reduction')}")
    print("\n=== GPU BUDGETS ===")
    for k, rep in gpu_reports.items():
        print(f"  {k}: peak_ded={rep.get('peak_dedicated_mib')}MiB delta={rep.get('peak_dedicated_delta_mib')}MiB "
              f"peak_shared={rep.get('peak_shared_mib')}MiB post_warm_shared_growth={rep.get('post_warmup_shared_growth_mib')}MiB "
              f"passed={rep.get('passed')} failures={rep.get('failures')}")
    print(f"\nSaved private outputs to {out_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
