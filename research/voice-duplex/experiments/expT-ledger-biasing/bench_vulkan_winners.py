"""Fast Vulkan GPU shootout for top multi-family ASR winners (expT).

Evaluates on `strong-model-dev` (40 clips: 27 accepted + 13 unresolved) and
`call2` (26 owner known-text clips, 17 merchant mentions), with all 16 absent
distractors active — NEVER touching any sealed test clips:
  1. rumble_2_flash_0.5b (Vulkan GPU, raw AND hinted with ledger + 16 distractors)
  2. parakeet_ultra (Vulkan GPU, raw + ledger_resolver)
  3. parakeet_unified_en_0.6b (Vulkan GPU, raw + ledger_resolver)
  4. canary_1b_v2 (Vulkan GPU, raw + ledger_resolver)

Also compares against previously measured `parakeet_v3_vulkan` and scores every
arm on Plan item 7 confirm-check gates vs `nemotron_3.5_cpu4`.

Saves private per-clip transcripts to `audio/experiments/expT/vulkan_winners_raw.json`
and aggregate-only leaderboard to `research/voice-duplex/experiments/expT-ledger-biasing/vulkan_winners_summary.json`.
"""

from __future__ import annotations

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

os.environ["GGML_VK_VISIBLE_DEVICES"] = "1"

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
EXPJ_DIR = HERE.parent / "expJ-live-call"
EXPR_DIR = HERE.parent / "expR-strong-references"
EXPS_DIR = HERE.parent / "expS-callbench"

DEV_JSONL = REPO / "audio" / "exports" / "strong-model-dev.jsonl"
CALL2_DIR = REPO / "audio" / "moneo-voice-tests" / "call2"
MODELS_DIR = REPO / "audio" / "moneo-voice-tests" / "models"
EXPM_DIR = REPO / "audio" / "experiments" / "expM"
PRIV_DIR = REPO / "audio" / "experiments" / "expT"
PREV_RAW_PATH = PRIV_DIR / "asr_challengers_raw.json"
OUT_PRIV_PATH = PRIV_DIR / "vulkan_winners_raw.json"
OUT_PUB_PATH = HERE / "vulkan_winners_summary.json"

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(EXPJ_DIR))
sys.path.insert(0, str(EXPR_DIR))
sys.path.insert(0, str(EXPS_DIR))

from audio_utils import RATE, read_wav_16k  # noqa: E402
from gpu_budget import GpuBudgetMonitor  # noqa: E402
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


def run_vulkan_model(
    label: str,
    model_path: Path,
    clips: list[dict[str, Any]],
    *,
    language: str | None = None,
    also_hinted: bool = False,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]] | None, dict[str, Any], dict[str, Any]]:
    import transcribe_cpp as tc

    gmon = GpuBudgetMonitor(check_ollama=False, enforce=False)
    gmon.start()

    t_load0 = time.perf_counter()
    model = tc.Model(str(model_path), backend="vulkan")
    load_ms = round((time.perf_counter() - t_load0) * 1000.0, 1)
    caps = model.capabilities

    raw_res: dict[str, dict[str, Any]] = {}
    hint_res: dict[str, dict[str, Any]] | None = {} if also_hinted else None

    try:
        with model.session(n_threads=4) as sess:
            # Warmup on 1s silence (two runs to stabilize Vulkan shaders/pipelines)
            for _ in range(2):
                try:
                    sess.run(np.zeros(RATE, dtype=np.float32), language=language, timestamps="none")
                except Exception:
                    try:
                        sess.run(np.zeros(RATE, dtype=np.float32), timestamps="none")
                    except Exception:
                        pass
            gmon.mark_warmed()

            for c in clips:
                pcm = c["pcm"]
                t0 = time.perf_counter()
                try:
                    r0 = sess.run(pcm, language=language, timestamps="none")
                except (tc.UnsupportedRequest, tc.InvalidArgument, tc.NotImplementedByModel):
                    r0 = sess.run(pcm, timestamps="none")
                dt0 = (time.perf_counter() - t0) * 1000.0
                raw_res[c["id"]] = {
                    "text": (r0.text or "").strip(),
                    "decode_ms": round(dt0, 1),
                    "dur_s": c["dur_s"],
                    "rtf": round((dt0 / 1000.0) / max(c["dur_s"], 0.001), 4),
                }

                if hint_res is not None:
                    t1 = time.perf_counter()
                    try:
                        r1 = sess.run(pcm, language=language, timestamps="none", prompt=HINT_PROMPT)
                    except (tc.UnsupportedRequest, tc.InvalidArgument, tc.NotImplementedByModel):
                        r1 = sess.run(pcm, timestamps="none", prompt=HINT_PROMPT)
                    dt1 = (time.perf_counter() - t1) * 1000.0
                    hint_res[c["id"]] = {
                        "text": (r1.text or "").strip(),
                        "decode_ms": round(dt1, 1),
                        "dur_s": c["dur_s"],
                        "rtf": round((dt1 / 1000.0) / max(c["dur_s"], 0.001), 4),
                    }
    finally:
        gpu_rep = gmon.stop()
        gmon.close()
        model.close()

    meta = {
        "model_file": model_path.name,
        "size_mb": round(model_path.stat().st_size / (1024 * 1024), 1),
        "backend": "Vulkan GPU (RTX 3050)",
        "supports_streaming": bool(caps.supports_streaming),
        "mode": "endpoint",
        "load_ms": load_ms,
        "languages_count": len(caps.languages) if caps.languages else 0,
    }
    print(
        f"[{label}] load={load_ms}ms raw_p50={pct([v['decode_ms'] for v in raw_res.values()], 50)}ms "
        f"raw_p95={pct([v['decode_ms'] for v in raw_res.values()], 95)}ms "
        + (
            f"hint_p50={pct([v['decode_ms'] for v in hint_res.values()], 50)}ms "
            f"hint_p95={pct([v['decode_ms'] for v in hint_res.values()], 95)}ms "
            if hint_res is not None else ""
        )
        + f"vram_peak={gpu_rep.get('peak_dedicated_mib')}MiB delta={gpu_rep.get('peak_dedicated_delta_mib')}MiB "
        + f"spill={gpu_rep.get('post_warmup_shared_growth_mib')}MiB ok={gpu_rep.get('passed')}",
        flush=True,
    )
    return raw_res, hint_res, meta, gpu_rep


def score_split(
    clips: list[dict[str, Any]],
    preds: dict[str, dict[str, Any]],
    resolver: LedgerResolver,
) -> dict[str, Any]:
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
    tot_audio = 0.0
    tot_compute = 0.0

    for c in clips:
        cid = c["id"]
        p = preds[cid]
        raw_txt = p["text"]
        r = resolver.resolve(raw_txt)
        res_txt = r.resolved_text

        dec_ms.append(p["decode_ms"])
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

    return {
        "clips_scored": len(dec_ms),
        "accepted_scored": accepted_n,
        "unresolved_in_denom": unresolved_n,
        "raw_exact_slots": raw_exact,
        "res_exact_slots": res_exact,
        "raw_exact_pct": round(100.0 * raw_exact / max(accepted_n, 1), 1),
        "res_exact_pct": round(100.0 * res_exact / max(accepted_n, 1), 1),
        "raw_merchant_recall": f"{raw_merch_hit}/{merch_gold}",
        "res_merchant_recall": f"{res_merch_hit}/{merch_gold}",
        "raw_merch_fp": raw_merch_fp,
        "res_merch_fp": res_merch_fp,
        "unresolved_merch_recoveries": unr_merch_rec,
        "raw_invented": raw_inv,
        "res_invented": res_inv,
        "decode_ms_p50": pct(dec_ms, 50),
        "decode_ms_p95": pct(dec_ms, 95),
        "rtf_total": round(tot_compute / max(tot_audio, 0.001), 4),
    }


def score_confirm_check(
    clips: list[dict[str, Any]],
    nem_txts: dict[str, dict[str, Any]],
    sec_txts: dict[str, dict[str, Any]],
    resolver: LedgerResolver | None,
    gpu_passed: bool,
) -> dict[str, Any]:
    accepted_n = 0
    nem_wrong = 0
    caught = 0
    uncaught = 0
    needless = 0
    invented = 0
    added_ms: list[float] = []
    sec_dec_ms: list[float] = []

    for c in clips:
        cid = c["id"]
        n_txt = nem_txts[cid]["text"]
        s_txt = sec_txts[cid]["text"]
        res_ms = 0.0
        if resolver is not None:
            t0 = time.perf_counter()
            n_txt = resolver.resolve(n_txt).resolved_text
            s_txt = resolver.resolve(s_txt).resolved_text
            res_ms = (time.perf_counter() - t0) * 1000.0

        n_fin = nem_txts[cid].get("finalize_ms", nem_txts[cid]["decode_ms"])
        s_dec = sec_txts[cid]["decode_ms"] + res_ms
        sec_dec_ms.append(s_dec)
        added_ms.append(max(0.0, s_dec - n_fin))

        ref_text = c.get("text") or " ".join((c.get("referees") or {}).values())
        invented += len(_invented_distractors(s_txt, ref_text))
        invented += len(_invented_distractors(n_txt, ref_text))

        if c["status"] != "accepted":
            continue
        accepted_n += 1
        gold_sk = _slot_key(c["slots"])
        nem_sk = _slot_key(asdict(extract_slots(n_txt)))
        sec_sk = _slot_key(asdict(extract_slots(s_txt)))

        n_ok = (nem_sk == gold_sk)
        disagree = (nem_sk != sec_sk)
        if not n_ok:
            nem_wrong += 1
        if disagree:
            if not n_ok:
                caught += 1
            else:
                needless += 1
        elif not n_ok:
            uncaught += 1

    net_red = nem_wrong - (uncaught + needless)
    p95_add = pct(added_ms, 95)
    p95_dec = pct(sec_dec_ms, 95)
    return {
        "accepted_scored": accepted_n,
        "nem_wrong": nem_wrong,
        "caught": caught,
        "uncaught": uncaught,
        "needless": needless,
        "net_reduction": net_red,
        "invented_entities": invented,
        "sec_decode_p50_ms": pct(sec_dec_ms, 50),
        "sec_decode_p95_ms": p95_dec,
        "added_ms_p50": pct(added_ms, 50),
        "added_ms_p95": p95_add,
        "gpu_budget_passed": gpu_passed,
        "gate_net_reduction": net_red > 0,
        "gate_zero_invented": invented == 0,
        "gate_added_p95_le_250ms": (p95_add is not None) and (p95_add <= 250.0),
        "passes_all_plan7_gates": bool(
            net_red > 0 and invented == 0 and (p95_add is not None) and p95_add <= 250.0 and gpu_passed
        ),
    }


def main() -> int:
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

    prev = json.loads(PREV_RAW_PATH.read_text(encoding="utf-8"))
    nem_dev = prev["dev_transcripts"]["nemotron_3.5_cpu4"]
    nem_call2 = prev["call2_transcripts"]["nemotron_3.5_cpu4"]

    jobs = [
        ("rumble_2_flash_0.5b", EXPM_DIR / "rumble-6a3c0435743af7d01bc2111a1698f4c73b194ab5.gguf", "en", True),
        ("parakeet_ultra", MODELS_DIR / "parakeet-ultra" / "parakeet-ultra-Q8_0.gguf", None, False),
        ("parakeet_unified_en", MODELS_DIR / "parakeet-unified-en-0.6b" / "parakeet-unified-en-0.6b-Q8_0.gguf", None, False),
        ("canary_1b_v2", MODELS_DIR / "canary-1b-v2" / "canary-1b-v2-Q8_0.gguf", "en", False),
    ]

    arms_raw: dict[str, dict[str, dict[str, Any]]] = {}
    arms_meta: dict[str, dict[str, Any]] = {}
    gpu_reports: dict[str, dict[str, Any]] = {}
    errors: dict[str, str] = {}

    # Seed parakeet_v3_vulkan from previous run for direct comparison
    arms_raw["parakeet_v3_vulkan"] = {
        "dev": prev["dev_transcripts"]["parakeet_v3_vulkan"],
        "call2": prev["call2_transcripts"]["parakeet_v3_vulkan"],
    }
    arms_meta["parakeet_v3_vulkan"] = {
        "model_file": "parakeet-tdt-0.6b-v3-Q8_0.gguf",
        "backend": "Vulkan GPU (prev ref)",
        "mode": "endpoint",
        "hint_mode": "none",
    }
    gpu_reports["parakeet_v3_vulkan"] = prev["gpu_reports"]["parakeet_v3_vulkan"]

    for label, path, lang, also_hinted in jobs:
        try:
            r_raw, r_hint, meta, grep = run_vulkan_model(label, path, all_clips, language=lang, also_hinted=also_hinted)
            k_raw = f"{label}_raw_vulkan" if also_hinted else f"{label}_vulkan"
            arms_raw[k_raw] = {
                "dev": {c["_raw_id"]: r_raw[c["id"]] for c in all_clips if c["_split"] == "dev"},
                "call2": {c["_raw_id"]: r_raw[c["id"]] for c in all_clips if c["_split"] == "call2"},
            }
            arms_meta[k_raw] = {**meta, "hint_mode": "none"}
            gpu_reports[k_raw] = grep

            if r_hint is not None:
                k_hint = f"{label}_hinted_vulkan"
                arms_raw[k_hint] = {
                    "dev": {c["_raw_id"]: r_hint[c["id"]] for c in all_clips if c["_split"] == "dev"},
                    "call2": {c["_raw_id"]: r_hint[c["id"]] for c in all_clips if c["_split"] == "call2"},
                }
                arms_meta[k_hint] = {**meta, "hint_mode": "prompt"}
                gpu_reports[k_hint] = grep
        except Exception as exc:
            errors[label] = f"{type(exc).__name__}: {exc}"
            print(f"[{label}] FAILED: {errors[label]}", flush=True)

    resolver = LedgerResolver(DISTRACTOR_LOADED_LEDGER)
    leaderboard: dict[str, Any] = {}
    for arm_name, split_maps in arms_raw.items():
        grep = gpu_reports.get(arm_name, {})
        gpu_ok = bool(grep.get("passed", False))
        leaderboard[arm_name] = {
            "meta": arms_meta[arm_name],
            "gpu_budget": {
                fld: grep.get(fld)
                for fld in (
                    "desktop_dedicated_p95_mib", "session_budget_mib",
                    "peak_dedicated_mib", "peak_dedicated_delta_mib",
                    "peak_shared_mib", "post_warmup_shared_growth_mib",
                    "passed", "failures",
                )
            },
            "dev": score_split(dev_clips, split_maps["dev"], resolver),
            "call2": score_split(call2_clips, split_maps["call2"], resolver),
            "confirm_check_dev_raw": score_confirm_check(dev_clips, nem_dev, split_maps["dev"], None, gpu_ok),
            "confirm_check_dev_resolved": score_confirm_check(dev_clips, nem_dev, split_maps["dev"], resolver, gpu_ok),
            "confirm_check_call2_raw": score_confirm_check(call2_clips, nem_call2, split_maps["call2"], None, gpu_ok),
            "confirm_check_call2_resolved": score_confirm_check(call2_clips, nem_call2, split_maps["call2"], resolver, gpu_ok),
        }

    # Save private raw transcripts
    OUT_PRIV_PATH.write_text(
        json.dumps(
            {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "errors": errors,
                "gpu_reports": gpu_reports,
                "arms_raw": arms_raw,
                "leaderboard": leaderboard,
            },
            indent=2,
            ensure_ascii=False,
        ) + "\n",
        encoding="utf-8",
    )

    # Save clean aggregate summary (zero transcripts/PII)
    OUT_PUB_PATH.write_text(
        json.dumps(
            {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "errors": errors,
                "leaderboard": leaderboard,
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )

    print("\n================ VULKAN GPU WINNERS SHOOTOUT (RTX 3050 6GB) ================")
    print(f"{'Arm':<32} {'DevEx':>9} {'Unr':>4} {'DevP50':>7} {'DevP95':>7} {'DevRTF':>7} | {'C2Ex':>9} {'C2Mrc':>10} {'C2P50':>7} {'C2P95':>7} {'C2RTF':>7} | {'VRAM+':>7} {'Spill':>5} {'P7Dev':>6} {'P7C2':>6}")
    for arm_name, r in leaderboard.items():
        d, c, g = r["dev"], r["call2"], r["gpu_budget"]
        p7d = r["confirm_check_dev_resolved"]
        p7c = r["confirm_check_call2_resolved"]
        print(
            f"{arm_name:<32} {d['raw_exact_slots']:>2}->{d['res_exact_slots']:<2}/27 {d['unresolved_merch_recoveries']:>4} "
            f"{d['decode_ms_p50']:>7.1f} {d['decode_ms_p95']:>7.1f} {d['rtf_total']:>7.4f} | "
            f"{c['raw_exact_slots']:>2}->{c['res_exact_slots']:<2}/26 {c['raw_merchant_recall']:>4}->{c['res_merchant_recall']:<5} "
            f"{c['decode_ms_p50']:>7.1f} {c['decode_ms_p95']:>7.1f} {c['rtf_total']:>7.4f} | "
            f"{str(g.get('peak_dedicated_delta_mib')):>7} {str(g.get('post_warmup_shared_growth_mib')):>5} "
            f"{'PASS' if p7d['passes_all_plan7_gates'] else 'FAIL':>6} {'PASS' if p7c['passes_all_plan7_gates'] else 'FAIL':>6}"
        )
    print("\n--- PLAN ITEM 7 CONFIRM-CHECK (+ ledger_resolver) ---")
    for arm_name, r in leaderboard.items():
        for sp, k in (("dev", "confirm_check_dev_resolved"), ("call2", "confirm_check_call2_resolved")):
            cc = r[k]
            print(f"  {arm_name:<30} [{sp:<5}] nemWr={cc['nem_wrong']} cgt={cc['caught']} unc={cc['uncaught']} ndl={cc['needless']} net={cc['net_reduction']:+d} inv={cc['invented_entities']} add_p50={cc['added_ms_p50']}ms add_p95={cc['added_ms_p95']}ms pass={cc['passes_all_plan7_gates']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
