"""Plan item 7: Recognizer confirm-check at endpoint (Qwen3-ASR 1.7B GPU vs Redux CPU).

Evaluates endpoint confirm-check on the 40 strong-model-referenced dev clips
(`audio/exports/strong-model-dev.jsonl`: 27 accepted strong-model references + 13 unresolved
retained in the denominator), with absent-hint distractors.

Policy (PLAN.md Decision & Item 7):
  - Primary recognizer: streaming Nemotron 3.5 0.6B Q8_0 (CPU, 4 threads).
  - Secondary confirm-check (Qwen3-ASR 1.7B Q4_K_M on RTX 3050 Vulkan GPU — both unhinted
    and with financial hints + absent-hint distractors; plus Parakeet Redux on WSL CPU as
    the no-GPU fallback) runs in parallel from the endpoint.
  - Safety rule: secondary may ONLY trigger a spoken confirmation when its extracted
    financial slots disagree with Nemotron; it NEVER overrides Nemotron silently.

Gates (PLAN.md item 7):
  - No net rise (and net reduction to adopt) in (wrong financial slots + needless confirms)
  - >= equal coverage
  - 0 invented entities (zero absent-hint distractors hallucinated)
  - <= 250 ms p95 added latency past Nemotron's final when run in parallel from endpoint
  - Within per-session GPU budget with zero shared-memory spill
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
EXPR_DIR = HERE.parent / "expR-strong-references"
EXPS_DIR = HERE.parent / "expS-callbench"
OUT_DIR = REPO / "audio" / "experiments" / "expJ" / "confirm-check-dev"
DEV_JSONL = REPO / "audio" / "exports" / "strong-model-dev.jsonl"
NEMOTRON_PATH = REPO / "audio" / "moneo-voice-tests" / "models" / "nemotron-3.5-asr-streaming-0.6b" / "nemotron-3.5-asr-streaming-0.6b-Q8_0.gguf"
QWEN_ASR_PATH = REPO / "audio" / "moneo-voice-tests" / "models" / "qwen3-asr-1.7b" / "Qwen3-ASR-1.7B-Q4_K_M.gguf"
REDUX_SERIES = REPO / "audio" / "experiments" / "expM" / "streaming-asr" / "series" / "redux_endpoint.json"

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(EXPR_DIR))
sys.path.insert(0, str(EXPS_DIR))

from audio_utils import RATE, read_wav_16k  # noqa: E402
from gpu_budget import GpuBudgetMonitor  # noqa: E402
from dataclasses import asdict
from normalize import extract_slots  # noqa: E402

# Realistic financial hints + ABSENT-HINT DISTRACTORS (entities/merchants never spoken in dev!)
VALID_HINTS = [
    "groceries", "transport", "restaurants", "salary", "coffee", "laundry",
    "subscriptions", "rent", "insurance", "Amazon", "Lidl", "Starbucks",
    "Netflix", "Spotify", "Netto", "Rewe", "Uber", "ChatGPT", "N26", "Scalable",
    "euros", "dollars", "cents",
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
    """Canonical comparable financial slot bundle (amounts, categories, merchants/accounts, periods)."""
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


def _has_invented_distractor(hyp_text: str, ref_text: str) -> list[str]:
    hyp_low = " " + re.sub(r"[^a-z0-9 ]+", " ", hyp_text.lower()) + " "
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


def run_nemotron(clips: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Run streaming Nemotron 3.5 (CPU, 4 threads) and measure exact post-endpoint finalize_ms."""
    import transcribe_cpp as tc

    model = tc.Model(str(NEMOTRON_PATH), backend="cpu")
    res: dict[str, dict[str, Any]] = {}
    try:
        for idx, c in enumerate(clips, 1):
            pcm = c["pcm"]
            with model.session(n_threads=4) as sess:
                try:
                    st = sess.stream(language="en")
                except tc.UnsupportedRequest:
                    st = sess.stream(language=None)
                with st:
                    t_feed = 0.0
                    for i in range(0, len(pcm), 2560):
                        t0 = time.perf_counter()
                        st.feed(pcm[i : i + 2560])
                        t_feed += (time.perf_counter() - t0) * 1000.0
                    t0 = time.perf_counter()
                    st.finalize()
                    text = st.text().full.strip()
                    fin_ms = (time.perf_counter() - t0) * 1000.0
            res[c["id"]] = {
                "text": text,
                "feed_ms": round(t_feed, 1),
                "finalize_ms": round(fin_ms, 1),
            }
            if idx % 20 == 0 or idx == len(clips):
                print(f"[nemotron] {idx}/{len(clips)} finalize_p50={pct([v['finalize_ms'] for v in res.values()], 50)}ms", flush=True)
    finally:
        model.close()
    return res


def run_qwen_asr_gpu(clips: list[dict[str, Any]]) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], dict[str, Any]]:
    """Run Qwen3-ASR 1.7B Q4_K_M on RTX 3050 Vulkan GPU (unhinted + hinted with distractors)."""
    os.environ["GGML_VK_VISIBLE_DEVICES"] = "1"
    import transcribe_cpp as tc

    gmon = GpuBudgetMonitor(check_ollama=False, enforce=False)
    gmon.start()

    model = tc.Model(str(QWEN_ASR_PATH), backend="vulkan")
    unhinted: dict[str, dict[str, Any]] = {}
    hinted: dict[str, dict[str, Any]] = {}
    try:
        with model.session(n_threads=4) as sess:
            # Warmup on 1 s silence
            try:
                sess.run(np.zeros(RATE, dtype=np.float32), language="en", timestamps="none")
            except Exception:
                pass
            gmon.mark_warmed()

            for idx, c in enumerate(clips, 1):
                pcm = c["pcm"]
                # Unhinted
                t0 = time.perf_counter()
                r0 = sess.run(pcm, language="en", timestamps="none")
                dt0 = (time.perf_counter() - t0) * 1000.0
                unhinted[c["id"]] = {"text": (r0.text or "").strip(), "decode_ms": round(dt0, 1)}

                # Hinted with absent distractors
                t1 = time.perf_counter()
                try:
                    r1 = sess.run(pcm, language="en", timestamps="none", prompt=HINT_PROMPT)
                    hint_mode = "prompt"
                except (tc.UnsupportedRequest, tc.InvalidArgument, tc.NotImplementedByModel):
                    r1 = sess.run(pcm, language="en", timestamps="none", vocabulary=VALID_HINTS + ABSENT_DISTRACTORS)
                    hint_mode = "vocabulary"
                dt1 = (time.perf_counter() - t1) * 1000.0
                hinted[c["id"]] = {"text": (r1.text or "").strip(), "decode_ms": round(dt1, 1), "hint_mode": hint_mode}

                if idx % 20 == 0 or idx == len(clips):
                    print(
                        f"[qwen3-asr-1.7b GPU] {idx}/{len(clips)} "
                        f"unhinted_p50={pct([v['decode_ms'] for v in unhinted.values()], 50)}ms "
                        f"hinted_p50={pct([v['decode_ms'] for v in hinted.values()], 50)}ms",
                        flush=True,
                    )
    finally:
        gpu_rep = gmon.stop()
        gmon.close()
        model.close()
    return unhinted, hinted, gpu_rep


def load_redux_cpu(clips: list[dict[str, Any]]) -> tuple[dict[str, dict[str, Any]], str]:
    """Load Redux CPU endpoint transcripts on dev clips (runs WSL Redux if available, else cached series)."""
    cached = json.loads(REDUX_SERIES.read_text(encoding="utf-8"))["rows"] if REDUX_SERIES.is_file() else {}
    out: dict[str, dict[str, Any]] = {}
    missing = []
    for c in clips:
        if c["id"] in cached:
            row = cached[c["id"]]
            out[c["id"]] = {
                "text": (row.get("final") or "").strip(),
                "decode_ms": round(float(row.get("compute_s", 0.0)) * 1000.0, 1),
                "source": "expM_wsl_cache",
            }
        else:
            missing.append(c)

    # Try running missing dev clips via WSL uv + cached moondream/parakeet-redux
    if missing:
        jobs = [
            {
                "id": c["id"],
                "wav_wsl": "/mnt/c/" + str(Path(c["wav_path"]).resolve())[3:].replace("\\", "/"),
            }
            for c in missing
        ]
        jobs_file = OUT_DIR / "redux_jobs.json"
        res_file = OUT_DIR / "redux_missing_out.json"
        jobs_file.write_text(json.dumps(jobs), encoding="utf-8")
        jobs_wsl = "/mnt/c/" + str(jobs_file.resolve())[3:].replace("\\", "/")
        res_wsl = "/mnt/c/" + str(res_file.resolve())[3:].replace("\\", "/")
        wsl_script = (
            "import json, time, moondream; "
            f"jobs=json.load(open('{jobs_wsl}')); "
            "out={}; "
            "with moondream.photon('moondream/parakeet-redux', device='cpu') as m: "
            "  for j in jobs: "
            "    t0=time.perf_counter(); txt=m.transcribe(audio=j['wav_wsl'])['text'].strip(); "
            "    out[j['id']]={'text': txt, 'decode_ms': round((time.perf_counter()-t0)*1000.0, 1), 'source': 'wsl_cpu_live'}; "
            f"json.dump(out, open('{res_wsl}', 'w'), indent=2)"
        )
        try:
            proc = subprocess.run(
                [
                    "wsl", "-d", "Ubuntu-24.04", "--",
                    "bash", "-lc",
                    f"OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 /root/.local/bin/uv run --offline --with moondream==2.6.1 --python 3.12 python -c \"{wsl_script}\"",
                ],
                capture_output=True,
                text=True,
                timeout=240,
            )
            if proc.returncode == 0 and res_file.is_file():
                extra = json.loads(res_file.read_text(encoding="utf-8"))
                out.update(extra)
                return out, f"wsl_cpu_all_{len(out)}_clips"
            else:
                print(f"[redux] WSL offline run unavailable ({proc.returncode}): {proc.stderr[-250:]}", flush=True)
        except Exception as exc:
            print(f"[redux] WSL live run skipped: {exc}", flush=True)
    return out, f"expM_wsl_cache_{len(out)}_of_{len(clips)}_clips"


def score_confirm_arm(
    name: str,
    clips: list[dict[str, Any]],
    nem: dict[str, dict[str, Any]],
    sec: dict[str, dict[str, Any]],
    *,
    is_gpu: bool,
) -> dict[str, Any]:
    """Score confirm-check arm strictly against PLAN item 7 gates."""
    accepted_scored = 0
    unresolved_count = 0
    nem_exact = 0
    nem_wrong = 0
    sec_exact = 0
    caught_wrong = 0
    uncaught_wrong = 0
    needless_confirms = 0
    total_confirms = 0
    invented_entities = 0
    invented_examples: list[dict[str, Any]] = []
    added_lat_ms: list[float] = []
    sec_lat_ms: list[float] = []
    nem_fin_ms: list[float] = []
    cases: list[dict[str, Any]] = []

    for c in clips:
        cid = c["id"]
        if cid not in sec:
            continue
        n_txt = nem[cid]["text"]
        s_txt = sec[cid]["text"]
        n_fin = nem[cid]["finalize_ms"]
        s_dec = sec[cid]["decode_ms"]
        add_ms = max(0.0, s_dec - n_fin)
        added_lat_ms.append(add_ms)
        sec_lat_ms.append(s_dec)
        nem_fin_ms.append(n_fin)

        ref_text = c.get("text") or " ".join((c.get("referees") or {}).values())
        inv = _has_invented_distractor(s_txt, ref_text)
        if inv:
            invented_entities += len(inv)
            invented_examples.append({"id": cid, "invented": inv, "hyp": s_txt})

        if c["status"] != "accepted":
            unresolved_count += 1
            continue
        accepted_scored += 1

        gold_sk = _slot_key(c["slots"])
        nem_sk = _slot_key(asdict(extract_slots(n_txt)))
        sec_sk = _slot_key(asdict(extract_slots(s_txt)))

        n_ok = (nem_sk == gold_sk)
        s_ok = (sec_sk == gold_sk)
        disagree = (nem_sk != sec_sk)

        if n_ok:
            nem_exact += 1
        else:
            nem_wrong += 1
        if s_ok:
            sec_exact += 1
        if disagree:
            total_confirms += 1
            if not n_ok:
                caught_wrong += 1
            else:
                needless_confirms += 1
                cases.append({"id": cid, "kind": "needless_confirm", "gold": gold_sk, "nem": nem_sk, "sec": sec_sk, "n_txt": n_txt, "s_txt": s_txt})
        else:
            if not n_ok:
                uncaught_wrong += 1
                cases.append({"id": cid, "kind": "uncaught_wrong", "gold": gold_sk, "nem": nem_sk, "sec": sec_sk, "n_txt": n_txt, "s_txt": s_txt})

    baseline_cost = nem_wrong
    confirm_cost = uncaught_wrong + needless_confirms
    net_reduction = baseline_cost - confirm_cost
    p95_added = pct(added_lat_ms, 95)

    return {
        "arm": name,
        "device": "GPU" if is_gpu else "CPU (WSL)",
        "accepted_scored": accepted_scored,
        "unresolved_in_denom": unresolved_count,
        "nemotron_exact_slots": nem_exact,
        "nemotron_wrong_slots": nem_wrong,
        "secondary_exact_slots": sec_exact,
        "caught_wrong_slots": caught_wrong,
        "uncaught_wrong_slots": uncaught_wrong,
        "needless_confirms": needless_confirms,
        "total_confirms": total_confirms,
        "baseline_wrong_alone": baseline_cost,
        "confirm_uncaught_plus_needless": confirm_cost,
        "net_reduction": net_reduction,
        "invented_distractor_entities": invented_entities,
        "invented_examples": invented_examples[:5],
        "nem_finalize_ms_p50": pct(nem_fin_ms, 50),
        "nem_finalize_ms_p95": pct(nem_fin_ms, 95),
        "sec_decode_ms_p50": pct(sec_lat_ms, 50),
        "sec_decode_ms_p95": pct(sec_lat_ms, 95),
        "added_ms_past_nemotron_p50": pct(added_lat_ms, 50),
        "added_ms_past_nemotron_p95": p95_added,
        "gate_no_net_rise": net_reduction >= 0,
        "gate_net_reduction": net_reduction > 0,
        "gate_zero_invented": invented_entities == 0,
        "gate_added_p95_le_250ms": (p95_added is not None) and (p95_added <= 250.0),
        "sample_cases": cases[:8],
    }


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    clips = load_dev_clips()
    print(f"Loaded {len(clips)} strong-model-dev clips ({sum(1 for c in clips if c['status']=='accepted')} accepted, {sum(1 for c in clips if c['status']!='accepted')} unresolved)", flush=True)

    nem = run_nemotron(clips)
    q_unhint, q_hint, gpu_rep = run_qwen_asr_gpu(clips)
    redux, redux_note = load_redux_cpu(clips)

    arms = [
        score_confirm_arm("qwen3_asr_1.7b_gpu_unhinted", clips, nem, q_unhint, is_gpu=True),
        score_confirm_arm("qwen3_asr_1.7b_gpu_hinted_distractors", clips, nem, q_hint, is_gpu=True),
        score_confirm_arm("redux_cpu_fallback", clips, nem, redux, is_gpu=False),
    ]
    for a in arms:
        if a["device"] == "GPU":
            a["gpu_budget_passed"] = bool(gpu_rep["passed"])
            a["passes_adopt_gate"] = (
                a["gate_net_reduction"]
                and a["gate_zero_invented"]
                and a["gate_added_p95_le_250ms"]
                and a["gpu_budget_passed"]
            )
        else:
            a["redux_source"] = redux_note
            a["gpu_budget_passed"] = True
            a["passes_adopt_gate"] = (
                a["gate_net_reduction"]
                and a["gate_zero_invented"]
                and a["gate_added_p95_le_250ms"]
            )

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dev_clips_total": len(clips),
        "dev_clips_accepted": sum(1 for c in clips if c["status"] == "accepted"),
        "dev_clips_unresolved": sum(1 for c in clips if c["status"] != "accepted"),
        "valid_hints_count": len(VALID_HINTS),
        "absent_distractors": ABSENT_DISTRACTORS,
        "gpu_budget": gpu_rep,
        "arms": arms,
    }
    (OUT_DIR / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print("\n=== PLAN ITEM 7: RECOGNIZER CONFIRM-CHECK AT ENDPOINT (strong-model-dev) ===")
    print(f"{'Arm':<38} {'N_acc':>5} {'NemWr':>5} {'Caught':>6} {'Uncgt':>5} {'Needls':>6} {'NetRed':>6} {'InvEnt':>6} {'AddP50':>7} {'AddP95':>7} {'Adopt':>5}")
    for a in arms:
        print(
            f"{a['arm']:<38} {a['accepted_scored']:>5} {a['nemotron_wrong_slots']:>5} {a['caught_wrong_slots']:>6} "
            f"{a['uncaught_wrong_slots']:>5} {a['needless_confirms']:>6} {a['net_reduction']:>+6} "
            f"{a['invented_distractor_entities']:>6} {str(a['added_ms_past_nemotron_p50']):>7} "
            f"{str(a['added_ms_past_nemotron_p95']):>7} {'PASS' if a['passes_adopt_gate'] else 'DROP':>5}"
        )
    print("GPU budget (Qwen3-ASR 1.7B):", {k: gpu_rep.get(k) for k in ("desktop_dedicated_p95_mib", "session_budget_mib", "peak_dedicated_mib", "peak_shared_mib", "post_warmup_shared_growth_mib", "passed", "failures")})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
