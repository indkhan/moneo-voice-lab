"""W2 expV Turn-End & Semantic Endpointing paired benchmark (CPU-only, 0 MiB GPU).

Reproduces the head-to-head causal 20 ms frame replay across:
  - Suite 1 (Frozen 80-timeline dev benchmark from LOG 52, `audio/experiments/expJ/turn-end-dev/`):
      40 within-request pauses (20 real human `strong-model-dev` + 20 CallBench dev)
      + 40 real turn boundaries (20 real human + 20 CallBench dev).
  - Suite 2 (CallBench F3 diagnostic failure cases, Plan item 7b):
      6 unseen-voice `S07_F3_01..06` pause controls (360 / 600 / 850 ms on `pocket_marius`,
      `pocket_cosette`) + 4 inter-turn gap transitions from `S01_F3_02` (600 ms),
      `S02_F3_03` (400 ms), `S03_F3_01` (400 ms x 2), using `call.py`-faithful Nemotron
      partial streaming holdback (`RETAIN_QUIET_FRAMES = 4`).

Arms compared causally:
  1. `energy_360ms` (incumbent fast control)
  2. `energy_700ms` (slow control)
  3. `sava_default` (LOG 55 `expJ/turn_end.py`: thr=0.45, min_quiet=240, dangling=750, <=5 words)
  4. `sava_log52` (LOG 52 `turn_end_eval.py`: thr=0.55, min_quiet=260, dangling=750)
  5. `smart_turn_v3_cpu_periodic` (standalone Smart Turn v3 checked at 200 ms then every 120 ms)
  6. `smart_turn_v3_cpu_capped` (standalone Smart Turn v3 capped at 200 / 320 ms)
  7. `smart_turn_v3_sava_periodic` (hybrid SAVA + Smart Turn v3 periodic 120 ms ablation)
  8. `smart_turn_v3_sava_hybrid` (WINNER: SAVA + capped-tail 200/320 ms Smart Turn v3, 900 ms veto hold, 0 partial lag)
  9. `smart_turn_v3_sava_shortlex` (ablation: hybrid + short-utterance <1.4s lexical guard)

Saves full receipts to `audio/experiments/expV/results.json`.
"""

from __future__ import annotations

import argparse
import ctypes
from ctypes import wintypes
from datetime import datetime, timezone
import hashlib
import json
import math
import os
import platform
import re
import subprocess
import sys
import time
import wave
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
EXPJ_DIR = HERE.parent / "expJ-live-call"
EXPM_SITE = REPO / "audio" / "experiments" / "expM" / "venv" / "Lib" / "site-packages"
SUITE1_DIR = REPO / "audio" / "experiments" / "expJ" / "turn-end-dev"
F3_CALLS_DIR = REPO / "audio" / "experiments" / "expS" / "sealed" / "calls"
OUT_DIR = REPO / "audio" / "experiments" / "expV"
NEMOTRON_PATH = (
    REPO
    / "audio"
    / "moneo-voice-tests"
    / "models"
    / "nemotron-3.5-asr-streaming-0.6b"
    / "nemotron-3.5-asr-streaming-0.6b-Q8_0.gguf"
)

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(EXPJ_DIR))
if EXPM_SITE.is_dir():
    sys.path.append(str(EXPM_SITE))

from call import RETAIN_QUIET_FRAMES, START_FRAMES, STREAM_FRAMES, voiced  # noqa: E402
from smart_turn_v3 import (  # noqa: E402
    DEFAULT_MODEL_PATH,
    FRAME_MS,
    FRAME_SAMPLES,
    HARD_INCOMPLETE_WORDS,
    MAX_WINDOW_FRAMES,
    MODEL_FILENAME,
    MODEL_REPO,
    MODEL_REVISION,
    MODEL_SHA256,
    RATE,
    SmartTurnV3Model,
    ends_with_dangling_word,
    ensure_smart_turn_model,
    find_sava_weights,
    fuse_turn_end_decision,
)

VAD_THRESHOLD = 0.009
BACKSTOP_MS = 1400
ST_CHECK_QUIET_MS = tuple(range(160, 1001, 40))


def _rss_mib() -> float | None:
    """Return current process Working Set RSS in MiB on Windows without psutil."""
    if os.name != "nt":
        return None
    class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]
    pmc = PROCESS_MEMORY_COUNTERS()
    pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESS_MEMORY_COUNTERS), wintypes.DWORD]
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
    hproc = k32.GetCurrentProcess()
    if psapi.GetProcessMemoryInfo(hproc, ctypes.byref(pmc), pmc.cb):
        return round(pmc.WorkingSetSize / (1024.0 * 1024.0), 2)
    return None


def _git_head() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=str(REPO), text=True
        ).strip()
    except Exception:
        return "unknown"


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_wav_i16(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        assert wf.getframerate() == RATE and wf.getnchannels() == 1 and wf.getsampwidth() == 2
        return np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2").copy()


def write_wav_i16(path: Path, pcm: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(RATE)
        wf.writeframes(np.asarray(pcm, dtype="<i2").tobytes())


def pct(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    s = sorted(xs)
    if q == 50.0:
        m = len(s) // 2
        return round(float(s[m] if len(s) % 2 else (s[m - 1] + s[m]) / 2.0), 1)
    idx = max(0, min(len(s) - 1, math.ceil(q / 100.0 * len(s)) - 1))
    return round(float(s[idx]), 1)


def dangling_log52(partial: str) -> bool:
    words = re.findall(r"[a-z]+", (partial or "").lower())
    return bool(words) and words[-1] in HARD_INCOMPLETE_WORDS


def extract_smart_turn_for_clip(
    pcm: np.ndarray,
    vad: list[bool],
    model: SmartTurnV3Model,
    stop_frame: int,
) -> tuple[dict[str, dict[str, float]], list[float], list[float]]:
    in_utt = False
    streak = 0
    quiet = 0
    utt_start_k = 0
    scores: dict[str, dict[str, float]] = {}
    tot_ms_list: list[float] = []
    onnx_ms_list: list[float] = []
    check_set = set(ST_CHECK_QUIET_MS)

    n = min(len(vad), stop_frame)
    for k in range(n):
        v = vad[k]
        if v:
            quiet = 0
        else:
            quiet += 1
        if not in_utt:
            if v:
                streak += 1
                if streak >= START_FRAMES:
                    in_utt = True
                    utt_start_k = max(0, k - 5)
            else:
                streak = 0
            continue

        q_ms = quiet * FRAME_MS
        if q_ms in check_set:
            win_start_k = max(utt_start_k, (k + 1) - MAX_WINDOW_FRAMES)
            seg = pcm[win_start_k * FRAME_SAMPLES : (k + 1) * FRAME_SAMPLES]
            prob, tot_ms, onnx_ms = model.predict_pcm(seg.tobytes())
            scores[str(k)] = {
                "prob": round(prob, 5),
                "total_ms": round(tot_ms, 2),
                "onnx_ms": round(onnx_ms, 2),
                "quiet_ms": q_ms,
            }
            tot_ms_list.append(tot_ms)
            onnx_ms_list.append(onnx_ms)

    return scores, tot_ms_list, onnx_ms_list


def load_suite1(model: SmartTurnV3Model | None = None) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, Any]]:
    manifest = json.loads((SUITE1_DIR / "manifest.json").read_text(encoding="utf-8"))["items"]
    base_bundle = json.loads((SUITE1_DIR / "traces.json").read_text(encoding="utf-8"))
    base_traces = base_bundle["clips"]

    st_path = OUT_DIR / "suite1_smart_turn_traces.json"
    if st_path.is_file():
        st_bundle = json.loads(st_path.read_text(encoding="utf-8"))
    else:
        assert model is not None
        clips: dict[str, Any] = {}
        all_tot: list[float] = []
        all_onnx: list[float] = []
        for idx, it in enumerate(manifest, 1):
            cid = it["id"]
            pcm = read_wav_i16(Path(it["wav"]))
            stop_k = (
                int(round(it["resume_s"] * 1000 / FRAME_MS))
                if it["label"] == "pause"
                else int(round(it["next_turn_s"] * 1000 / FRAME_MS)) + START_FRAMES
            )
            sc, tots, onxs = extract_smart_turn_for_clip(pcm, base_traces[cid]["vad"], model, stop_k)
            clips[cid] = sc
            all_tot.extend(tots)
            all_onnx.extend(onxs)
            if idx % 20 == 0 or idx == len(manifest):
                print(f"[suite1] extracted {idx}/{len(manifest)} Smart Turn traces", flush=True)
        st_bundle = {
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "model": Path(model.model_path).name,
            "threads": model.threads,
            "_timing": {
                "checks": len(all_tot),
                "total_ms_p50": pct(all_tot, 50),
                "total_ms_p95": pct(all_tot, 95),
                "onnx_ms_p50": pct(all_onnx, 50),
                "onnx_ms_p95": pct(all_onnx, 95),
            },
            "clips": clips,
        }
        st_path.parent.mkdir(parents=True, exist_ok=True)
        st_path.write_text(json.dumps(st_bundle), encoding="utf-8")

    merged = {cid: {**base_traces[cid], "smart_turn": st_bundle["clips"][cid]} for cid in base_traces}
    return manifest, merged, {"base": base_bundle.get("_timing"), "smart_turn": st_bundle.get("_timing")}


def load_suite2(model: SmartTurnV3Model | None = None) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, Any]]:
    manifest_path = OUT_DIR / "suite2_f3_manifest.json"
    traces_path = OUT_DIR / "suite2_f3_traces.json"
    callpy_path = OUT_DIR / "suite2_f3_partials_callpy.json"

    if manifest_path.is_file() and traces_path.is_file() and callpy_path.is_file():
        items = json.loads(manifest_path.read_text(encoding="utf-8"))["items"]
        tr_bundle = json.loads(traces_path.read_text(encoding="utf-8"))
        callpy_partials = json.loads(callpy_path.read_text(encoding="utf-8"))
        traces = {cid: {**tr_bundle["clips"][cid], "partials": callpy_partials[cid]} for cid in tr_bundle["clips"]}
        return items, traces, tr_bundle.get("_timing", {})

    assert model is not None
    wav_dir = OUT_DIR / "suite2_wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)
    lead_sil = np.zeros(int(0.20 * RATE), dtype="<i2")
    tail_sil = np.zeros(int(1.60 * RATE), dtype="<i2")

    items: list[dict[str, Any]] = []
    for cid in ("S07_F3_01", "S07_F3_02", "S07_F3_03", "S07_F3_04", "S07_F3_05", "S07_F3_06"):
        cdir = F3_CALLS_DIR / cid
        script = json.loads((cdir / "script.json").read_text(encoding="utf-8"))
        t1 = script["turns"][0]
        pcm = read_wav_i16(cdir / t1["wav"])
        n_fr = len(pcm) // FRAME_SAMPLES
        act = [voiced(pcm[k * FRAME_SAMPLES : (k + 1) * FRAME_SAMPLES].tobytes(), VAD_THRESHOLD) for k in range(n_fr)]
        best = (0, 0)
        cur = None
        for k, a in enumerate(act):
            if not a:
                if cur is None:
                    cur = k
            else:
                if cur is not None and (k - cur) > (best[1] - best[0]):
                    best = (cur, k)
                cur = None
        full = np.concatenate([lead_sil, pcm, tail_sil])
        wp = wav_dir / f"{cid}.wav"
        write_wav_i16(wp, full)
        items.append({
            "id": cid,
            "label": "pause",
            "source": "callbench_f3_s07",
            "voice": script["voice"],
            "full_text": t1["full_text"],
            "prefix_text": t1["segments"][0]["text"],
            "pause_ms": int(t1["segments"][0]["pause_after_ms"]),
            "pause_start_s": round((len(lead_sil) / RATE) + best[0] * FRAME_MS / 1000.0, 4),
            "resume_s": round((len(lead_sil) / RATE) + best[1] * FRAME_MS / 1000.0, 4),
            "wav": str(wp),
        })

    for cid, tid_a, tid_b, gap_ms in (
        ("S01_F3_02", "t1", "t2", 600),
        ("S02_F3_03", "t2", "t3", 400),
        ("S03_F3_01", "t1", "t2", 400),
        ("S03_F3_01", "t2", "t3", 400),
    ):
        cdir = F3_CALLS_DIR / cid
        script = json.loads((cdir / "script.json").read_text(encoding="utf-8"))
        ta = next(t for t in script["turns"] if t["turn_id"] == tid_a)
        tb = next(t for t in script["turns"] if t["turn_id"] == tid_b)
        pa = read_wav_i16(cdir / ta["wav"])
        pb = read_wav_i16(cdir / tb["wav"])
        gap = np.zeros(int(round(gap_ms / 1000.0 * RATE)), dtype="<i2")
        full = np.concatenate([lead_sil, pa, gap, pb, tail_sil])
        item_id = f"{cid}_{tid_a}_{tid_b}"
        wp = wav_dir / f"{item_id}.wav"
        write_wav_i16(wp, full)
        n_a = len(pa) // FRAME_SAMPLES
        last_v = n_a - 1
        for k in range(n_a - 1, -1, -1):
            if voiced(pa[k * FRAME_SAMPLES : (k + 1) * FRAME_SAMPLES].tobytes(), VAD_THRESHOLD):
                last_v = k
                break
        items.append({
            "id": item_id,
            "label": "boundary",
            "source": "callbench_f3_boundary",
            "voice": script["voice"],
            "full_text": ta["full_text"],
            "next_text": tb["full_text"],
            "gap_ms": gap_ms,
            "boundary_s": round((len(lead_sil) / RATE) + (last_v + 1) * FRAME_MS / 1000.0, 4),
            "next_turn_s": round((len(lead_sil) + len(pa) + len(gap)) / RATE, 4),
            "wav": str(wp),
        })

    import torch
    import transcribe_cpp as tc
    from inworld import sava

    torch.set_num_threads(2)
    sava_w = find_sava_weights()
    assert sava_w is not None
    sava_model = sava.load(str(sava_w))
    nem = tc.Model(str(NEMOTRON_PATH), backend="cpu")

    clips: dict[str, Any] = {}
    callpy_partials: dict[str, list[str]] = {}
    sava_ms_all: list[float] = []
    st_tot_all: list[float] = []
    st_onnx_all: list[float] = []

    try:
        for it in items:
            pcm = read_wav_i16(Path(it["wav"]))
            n_frames = len(pcm) // FRAME_SAMPLES
            event_t = it["resume_s"] if it["label"] == "pause" else it["next_turn_s"]
            max_frames = min(n_frames, int(round((event_t + 0.6) * 1000 / FRAME_MS)))

            vad = [
                bool(voiced(pcm[k * FRAME_SAMPLES : (k + 1) * FRAME_SAMPLES].tobytes(), VAD_THRESHOLD))
                for k in range(max_frames)
            ]

            sess = sava.Session(sava_model)
            sava_speech: list[float] = []
            sava_turn: list[float] = []
            for k in range(0, max_frames, 2):
                chunk = pcm[k * FRAME_SAMPLES : min(max_frames, k + 2) * FRAME_SAMPLES].astype(np.float32) / 32768.0
                if len(chunk) < 640:
                    chunk = np.pad(chunk, (0, 640 - len(chunk)))
                t0 = time.perf_counter()
                fr = sess.push(chunk)
                sava_ms_all.append((time.perf_counter() - t0) * 1000.0)
                sp = float(fr.speech[-1]) if len(fr.speech) else (sava_speech[-1] if sava_speech else 0.0)
                tp = float(fr.turn[-1]) if len(fr.turn) else (sava_turn[-1] if sava_turn else 0.0)
                sava_speech.extend([round(sp, 4), round(sp, 4)])
                sava_turn.extend([round(tp, 4), round(tp, 4)])
            sava_speech = sava_speech[:max_frames]
            sava_turn = sava_turn[:max_frames]

            # call.py-faithful streaming Nemotron partials (starts at start_turn, holds silence > 80ms)
            partials = [""] * max_frames
            with nem.session(n_threads=4) as ns:
                with ns.stream(language=None) as st:
                    in_utt = False
                    streak = 0
                    quiet = 0
                    pre_roll: list[np.ndarray] = []
                    utt_frames: list[np.ndarray] = []
                    stream_sent = 0
                    cur_txt = ""
                    for k in range(max_frames):
                        fr_pcm = pcm[k * FRAME_SAMPLES : (k + 1) * FRAME_SAMPLES]
                        v = vad[k]
                        if v:
                            quiet = 0
                        else:
                            quiet += 1
                        if not in_utt:
                            pre_roll.append(fr_pcm)
                            if len(pre_roll) > 6:
                                pre_roll.pop(0)
                            if v:
                                streak += 1
                                if streak >= START_FRAMES:
                                    in_utt = True
                                    utt_frames = list(pre_roll)
                                    stream_sent = 0
                            else:
                                streak = 0
                            continue
                        utt_frames.append(fr_pcm)
                        stop = len(utt_frames) - max(0, quiet - RETAIN_QUIET_FRAMES)
                        while stream_sent + STREAM_FRAMES <= stop:
                            chunk = np.concatenate(utt_frames[stream_sent : stream_sent + STREAM_FRAMES]).astype(np.float32) / 32768.0
                            st.feed(chunk)
                            cur_txt = st.text().full.strip()
                            stream_sent += STREAM_FRAMES
                        partials[k] = cur_txt

            stop_k = (
                int(round(it["resume_s"] * 1000 / FRAME_MS))
                if it["label"] == "pause"
                else int(round(it["next_turn_s"] * 1000 / FRAME_MS)) + START_FRAMES
            )
            st_scores, tots, onxs = extract_smart_turn_for_clip(pcm, vad, model, stop_k)
            st_tot_all.extend(tots)
            st_onnx_all.extend(onxs)

            clips[it["id"]] = {
                "n_frames": max_frames,
                "vad": vad,
                "sava_speech": sava_speech,
                "sava_turn": sava_turn,
                "partials": partials,
                "smart_turn": st_scores,
            }
            callpy_partials[it["id"]] = partials
    finally:
        nem.close()

    manifest_path.write_text(
        json.dumps(
            {
                "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "n_pause": sum(1 for x in items if x["label"] == "pause"),
                "n_boundary": sum(1 for x in items if x["label"] == "boundary"),
                "items": items,
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    timing = {
        "sava_40ms_step_ms_p50": pct(sava_ms_all, 50),
        "sava_40ms_step_ms_p95": pct(sava_ms_all, 95),
        "smart_turn_total_ms_p50": pct(st_tot_all, 50),
        "smart_turn_total_ms_p95": pct(st_tot_all, 95),
        "smart_turn_onnx_ms_p50": pct(st_onnx_all, 50),
        "smart_turn_onnx_ms_p95": pct(st_onnx_all, 95),
    }
    traces_path.write_text(json.dumps({"_timing": timing, "clips": clips}), encoding="utf-8")
    callpy_path.write_text(json.dumps(callpy_partials), encoding="utf-8")
    return items, clips, timing


def simulate_arm(
    name: str,
    items: list[dict[str, Any]],
    traces: dict[str, dict[str, Any]],
    decide_fn,
) -> dict[str, Any]:
    cuts = 0
    merges = 0
    n_pause = 0
    n_boundary = 0
    latencies_ms: list[float] = []
    pause_failures: list[dict[str, Any]] = []
    boundary_failures: list[dict[str, Any]] = []
    by_source = {
        "human_pause_cuts": 0,
        "synth_pause_cuts": 0,
        "human_boundary_merges": 0,
        "synth_boundary_merges": 0,
    }

    for it in items:
        tr = traces[it["id"]]
        vad = tr["vad"]
        sava_turn = tr["sava_turn"]
        sava_speech = tr["sava_speech"]
        partials = tr["partials"]
        st_map = tr["smart_turn"]
        n = tr["n_frames"]

        in_utt = False
        streak = 0
        quiet = 0
        last_voiced_k = -1
        onset_k = -1
        state: dict[str, Any] = {}

        if it["label"] == "pause":
            n_pause += 1
            p_start_k = int(round(it["pause_start_s"] * 1000 / FRAME_MS))
            p_resume_k = int(round(it["resume_s"] * 1000 / FRAME_MS))
            cut_at = None
            for k in range(min(n, p_resume_k)):
                v = vad[k]
                if v:
                    last_voiced_k = k
                    quiet = 0
                else:
                    quiet += 1
                if not in_utt:
                    if v:
                        streak += 1
                        if streak >= START_FRAMES:
                            in_utt = True
                            onset_k = k - START_FRAMES + 1
                    else:
                        streak = 0
                    continue
                if quiet == 0:
                    for key in ("st_prob", "st_q", "st_ms"):
                        state.pop(key, None)
                ended, compute_ms = decide_fn(
                    k=k,
                    onset_k=onset_k,
                    last_voiced_k=last_voiced_k,
                    quiet=quiet,
                    sava_turn=sava_turn[k],
                    sava_speech=sava_speech[k],
                    partial=partials[k],
                    st_entry=st_map.get(str(k)),
                    state=state,
                )
                if ended and k >= p_start_k - 2:
                    cut_at = (k, quiet * FRAME_MS, compute_ms, partials[k], sava_turn[k], state.get("st_prob"))
                    break
            if cut_at is not None:
                cuts += 1
                if it["source"] == "strong_model_dev_human":
                    by_source["human_pause_cuts"] += 1
                else:
                    by_source["synth_pause_cuts"] += 1
                pause_failures.append({
                    "id": it["id"],
                    "pause_ms": it["pause_ms"],
                    "cut_quiet_ms": cut_at[1],
                    "sava_turn": round(cut_at[4], 4),
                    "smart_turn": None if cut_at[5] is None else round(cut_at[5], 4),
                    "partial": cut_at[3],
                    "prefix": it.get("prefix_text", ""),
                })
        else:
            n_boundary += 1
            b_k = int(round(it["boundary_s"] * 1000 / FRAME_MS))
            nxt_k = int(round(it["next_turn_s"] * 1000 / FRAME_MS)) + START_FRAMES
            fired = None
            for k in range(min(n, nxt_k)):
                v = vad[k]
                if v:
                    last_voiced_k = k
                    quiet = 0
                else:
                    quiet += 1
                if not in_utt:
                    if v:
                        streak += 1
                        if streak >= START_FRAMES:
                            in_utt = True
                            onset_k = k - START_FRAMES + 1
                    else:
                        streak = 0
                    continue
                if quiet == 0:
                    for key in ("st_prob", "st_q", "st_ms"):
                        state.pop(key, None)
                ended, compute_ms = decide_fn(
                    k=k,
                    onset_k=onset_k,
                    last_voiced_k=last_voiced_k,
                    quiet=quiet,
                    sava_turn=sava_turn[k],
                    sava_speech=sava_speech[k],
                    partial=partials[k],
                    st_entry=st_map.get(str(k)),
                    state=state,
                )
                if ended and k >= b_k - 5:
                    lat_ms = max(0.0, (k - last_voiced_k) * FRAME_MS + compute_ms)
                    fired = (k, lat_ms)
                    break
            if fired is None:
                merges += 1
                if it["source"] == "strong_model_dev_human":
                    by_source["human_boundary_merges"] += 1
                else:
                    by_source["synth_boundary_merges"] += 1
                boundary_failures.append({
                    "id": it["id"],
                    "gap_ms": it["gap_ms"],
                    "sava_turn_max": round(max(sava_turn[max(0, b_k - 2) : min(n, nxt_k)]), 4),
                    "smart_turn_last": None if state.get("st_prob") is None else round(state["st_prob"], 4),
                    "partial_at_end": partials[min(n - 1, nxt_k - 1)],
                    "text": it["full_text"],
                })
            else:
                latencies_ms.append(fired[1])

    return {
        "arm": name,
        "premature_cuts": cuts,
        "premature_denom": n_pause,
        "merges": merges,
        "merges_denom": n_boundary,
        "latency_ms_p50": pct(latencies_ms, 50),
        "latency_ms_p95": pct(latencies_ms, 95),
        "latency_ms_max": round(max(latencies_ms), 1) if latencies_ms else None,
        "by_source": by_source,
        "pause_failures": pause_failures,
        "boundary_failures": boundary_failures,
    }


def _update_st(st_entry, q_ms: int, state: dict, *, check_start: int, interval: int, max_q: int | None) -> None:
    if st_entry is None or q_ms < check_start:
        return
    if max_q is not None and q_ms > max_q:
        return
    last_q = state.get("st_q", -9999)
    if last_q < 0 or (q_ms - last_q) >= interval:
        state["st_prob"] = st_entry["prob"]
        state["st_q"] = q_ms
        state["st_ms"] = st_entry["total_ms"]


def _st_wait_ms(q_ms: int, state: dict) -> float:
    if "st_q" not in state:
        return 0.0
    return max(0.0, state["st_q"] + state["st_ms"] - q_ms)


def benchmark_cpu_and_ram() -> dict[str, Any]:
    """Measure isolated Smart Turn v3 CPU step latency (2 & 4 threads), RSS RAM, and 0 MiB GPU."""
    rss_before = _rss_mib()
    rng = np.random.default_rng(1234)
    sample_2s = (rng.standard_normal(RATE * 2) * 0.08).astype(np.float32)

    per_thread: dict[str, Any] = {}
    providers: list[str] = []
    rss_after_load = None
    for thr in (2, 4):
        m = SmartTurnV3Model(DEFAULT_MODEL_PATH, threads=thr)
        if thr == 2:
            rss_after_load = _rss_mib()
            providers = m.providers
        tots: list[float] = []
        onxs: list[float] = []
        for _ in range(30):
            _, t_ms, o_ms = m.predict_float(sample_2s)
            tots.append(t_ms)
            onxs.append(o_ms)
        per_thread[f"threads_{thr}"] = {
            "total_ms_p50": pct(tots, 50),
            "total_ms_p95": pct(tots, 95),
            "onnx_ms_p50": pct(onxs, 50),
            "onnx_ms_p95": pct(onxs, 95),
            "feature_ms_p50": pct([a - b for a, b in zip(tots, onxs)], 50),
        }
    rss_peak = _rss_mib()
    return {
        "providers": providers,
        "gpu_mib": 0.0,
        "rss_before_load_mib": rss_before,
        "rss_after_load_mib": rss_after_load,
        "rss_after_bench_mib": rss_peak,
        "rss_delta_mib": None if (rss_before is None or rss_after_load is None) else round(rss_after_load - rss_before, 2),
        "microbench_2s_audio": per_thread,
    }


def build_arms() -> list[tuple[str, Any]]:
    def energy_360(**kw):
        return kw["quiet"] >= 18, 0.0

    def energy_700(**kw):
        return kw["quiet"] >= 35, 0.0

    def sava_default(**kw):
        q = kw["quiet"] * FRAME_MS
        if q >= BACKSTOP_MS:
            return True, 4.0
        if q >= 240 and kw["sava_turn"] >= 0.45:
            if not ends_with_dangling_word(kw["partial"]) or q >= 750:
                return True, 4.0
        return False, 0.0

    def sava_log52(**kw):
        q = kw["quiet"] * FRAME_MS
        if q >= BACKSTOP_MS:
            return True, 4.0
        if q >= 260 and kw["sava_turn"] >= 0.55:
            if not dangling_log52(kw["partial"]) or q >= 750:
                return True, 4.0
        return False, 0.0

    def st_periodic(**kw):
        q = kw["quiet"] * FRAME_MS
        if q >= BACKSTOP_MS:
            return True, 0.0
        _update_st(kw["st_entry"], q, kw["state"], check_start=200, interval=120, max_q=None)
        p = kw["state"].get("st_prob")
        if q >= 240 and p is not None and p >= 0.50:
            return True, _st_wait_ms(q, kw["state"])
        return False, 0.0

    def st_capped(**kw):
        q = kw["quiet"] * FRAME_MS
        if q >= BACKSTOP_MS:
            return True, 0.0
        _update_st(kw["st_entry"], q, kw["state"], check_start=200, interval=120, max_q=320)
        p = kw["state"].get("st_prob")
        if q >= 240 and p is not None and p >= 0.50:
            return True, _st_wait_ms(q, kw["state"])
        return False, 0.0

    def hybrid_periodic(**kw):
        q = kw["quiet"] * FRAME_MS
        if q >= BACKSTOP_MS:
            return True, 4.0
        _update_st(kw["st_entry"], q, kw["state"], check_start=200, interval=120, max_q=None)
        p = kw["state"].get("st_prob")
        if fuse_turn_end_decision(q_ms=q, sava_prob=kw["sava_turn"], smart_turn_prob=p):
            return True, max(4.0, _st_wait_ms(q, kw["state"]))
        return False, 0.0

    def hybrid_capped(**kw):
        q = kw["quiet"] * FRAME_MS
        if q >= BACKSTOP_MS:
            return True, 4.0
        _update_st(kw["st_entry"], q, kw["state"], check_start=200, interval=120, max_q=320)
        p = kw["state"].get("st_prob")
        if fuse_turn_end_decision(q_ms=q, sava_prob=kw["sava_turn"], smart_turn_prob=p):
            return True, max(4.0, _st_wait_ms(q, kw["state"]))
        return False, 0.0

    def hybrid_capped_shortlex(**kw):
        q = kw["quiet"] * FRAME_MS
        if q >= BACKSTOP_MS:
            return True, 4.0
        _update_st(kw["st_entry"], q, kw["state"], check_start=200, interval=120, max_q=320)
        p = kw["state"].get("st_prob")
        if fuse_turn_end_decision(q_ms=q, sava_prob=kw["sava_turn"], smart_turn_prob=p):
            spoken_ms = (kw["last_voiced_k"] - kw["onset_k"] + 1) * FRAME_MS
            if spoken_ms < 1400 and ends_with_dangling_word(kw["partial"]) and q < 750:
                return False, 0.0
            return True, max(4.0, _st_wait_ms(q, kw["state"]))
        return False, 0.0

    return [
        ("energy_360ms", energy_360),
        ("energy_700ms", energy_700),
        ("sava_default", sava_default),
        ("sava_log52", sava_log52),
        ("smart_turn_v3_cpu_periodic", st_periodic),
        ("smart_turn_v3_cpu_capped", st_capped),
        ("smart_turn_v3_sava_periodic", hybrid_periodic),
        ("smart_turn_v3_sava_hybrid", hybrid_capped),
        ("smart_turn_v3_sava_shortlex", hybrid_capped_shortlex),
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-bench", action="store_true", help="Skip isolated CPU/RAM microbenchmark.")
    args = parser.parse_args()

    model_path = ensure_smart_turn_model()
    need_model = not (
        (OUT_DIR / "suite1_smart_turn_traces.json").is_file()
        and (OUT_DIR / "suite2_f3_traces.json").is_file()
        and (OUT_DIR / "suite2_f3_partials_callpy.json").is_file()
    )
    model = SmartTurnV3Model(model_path, threads=4) if need_model else None

    s1_items, s1_traces, s1_timing = load_suite1(model)
    s2_items, s2_traces, s2_timing = load_suite2(model)

    arms = build_arms()
    s1_results = [simulate_arm(name, s1_items, s1_traces, fn) for name, fn in arms]
    s2_results = [simulate_arm(name, s2_items, s2_traces, fn) for name, fn in arms]

    fast_p95 = s1_results[0]["latency_ms_p95"] or 360.0
    p95_ceiling = round(fast_p95 + 250.0, 1)
    for r in s1_results:
        r["gate_premature"] = r["premature_cuts"] <= 2
        r["gate_merges"] = r["merges"] <= 2
        r["gate_p95"] = (r["latency_ms_p95"] is not None) and (r["latency_ms_p95"] <= p95_ceiling)
        r["passes_all_gates"] = r["gate_premature"] and r["gate_merges"] and r["gate_p95"]

    bench = None if args.skip_bench else benchmark_cpu_and_ram()

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_head": _git_head(),
        "eval_type": "causal_20ms_software_replay_cpu_only",
        "model": {
            "repo": MODEL_REPO,
            "revision": MODEL_REVISION,
            "filename": MODEL_FILENAME,
            "sha256": _file_sha256(model_path),
            "expected_sha256": MODEL_SHA256,
            "size_bytes": model_path.stat().st_size,
            "license": "BSD-2-Clause",
        },
        "runtime": {
            "python": platform.python_version(),
            "onnxruntime": ort.__version__,
            "numpy": np.__version__,
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
        },
        "reproduction_command": (
            "research/voice-duplex/experiments/expJ-live-call/.venv/Scripts/python.exe "
            "research/voice-duplex/experiments/expV-turn-end/eval_turn_end.py"
        ),
        "suite1_gate_p95_ceiling_ms": p95_ceiling,
        "suite1_timing": s1_timing,
        "suite2_timing": s2_timing,
        "cpu_ram_microbench": bench,
        "suite1_results": s1_results,
        "suite2_results": s2_results,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_json = OUT_DIR / "results.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"\n=== SUITE 1 (80 dev timelines: 40 pauses + 40 boundaries; p95 <= {p95_ceiling} ms) | SUITE 2 (CallBench F3: 6 pauses + 4 boundaries) ===")
    print(f"{'Arm':<28} | {'S1 Cut':>6} {'S1 Mrg':>6} {'S1 p50':>6} {'S1 p95':>6} {'Gate':>4} | {'S2 Cut':>6} {'S2 Mrg':>6} {'S2 p50':>6} {'S2 p95':>6}")
    print("-" * 106)
    for r1, r2 in zip(s1_results, s2_results):
        print(
            f"{r1['arm']:<28} | {r1['premature_cuts']:>3}/40 {r1['merges']:>3}/40 "
            f"{str(r1['latency_ms_p50']):>6} {str(r1['latency_ms_p95']):>6} "
            f"{'PASS' if r1['passes_all_gates'] else 'FAIL':>4} | "
            f"{r2['premature_cuts']:>3}/6  {r2['merges']:>3}/4  "
            f"{str(r2['latency_ms_p50']):>6} {str(r2['latency_ms_p95']):>6}"
        )

    if bench:
        print("\n=== CPU / RAM / GPU MICROBENCH (2s audio, 30 runs) ===")
        print(json.dumps(bench, indent=2))
    print(f"\nSaved receipt -> {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
