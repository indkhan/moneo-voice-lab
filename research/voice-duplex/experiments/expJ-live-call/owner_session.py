"""Guided 1-hour laptop session kit for the owner (seen-speaker feasibility test).

One-command session runner covering:
  - `check`: preflight verification (WASAPI devices, Q3 lock SHA, model loading,
    disk space, GPU budget, 2-second playback+record test, exact command list).
  - Part A (`part-a` / `label-a`): invokes frozen `expQ-controller-distill/device.py capture`
    (unmodified protocol/thresholds), independently labels caller speech onset/offset using
    Silero VAD v6 + echo-floor reference (independent of both `head` and Q3 student),
    and runs `device.py score` + step-7 gate summary.
  - Part B (`part-b`): 12 guided live calls mirroring CallBench v0 strata (S01-S10) with
    the frozen default stack (`live_call.py live` defaults: Nemotron 3.5 CPU + Q3 student
    CPU + Inworld SAVA turn-end + RulesInterpreter + SAPI span-safe-repair, label-first).
    Each scenario uses a fresh session, synthetic ledger, and tool delays; records mic PCM,
    output PCM, timestamps, and events under `audio/experiments/owner-session/<UTC>/<scenario>/`;
    supports retake, skip, pause, and `--resume`.
  - Part C (`score`): offline two-referee heard-amount scoring (`expS-callbench/scorer.py`
    Granite 5.0 470M + Cohere Transcribe 03-2026 + MMS_FA on CPU), turn-end premature cuts,
    barge-in catches / backchannel talk-throughs, summary JSON, and Markdown report.
  - `dry-run`: end-to-end synthetic verification (Part A synthetic capture -> Silero VAD
    labelling -> `device.py score`, plus Part B 12 scenarios driven by SAPI David caller
    audio -> Part C two-referee scoring).
"""

from __future__ import annotations

import argparse
from dataclasses import replace as dc_replace
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import shutil
import statistics
import subprocess
import sys
import threading
from time import perf_counter, sleep
from typing import Any
import wave

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
AUDIO_ROOT = REPO / "audio"
OWNER_SESSION_ROOT = AUDIO_ROOT / "experiments" / "owner-session"
EXPQ_DIR = HERE.parent / "expQ-controller-distill"
EXPL_DIR = HERE.parent / "expL-session-engine"
EXPS_DIR = HERE.parent / "expS-callbench"
EXPR_DIR = HERE.parent / "expR-strong-references"
DEVICE_PY = EXPQ_DIR / "device.py"
DEVICE_ROOT = AUDIO_ROOT / "experiments" / "expQ" / "device"
VENV_ASR_PY = AUDIO_ROOT / "moneo-voice-tests" / ".venv-asr" / "Scripts" / "python.exe"
EXPJ_PY = HERE / ".venv" / "Scripts" / "python.exe"

RATE = 16_000
FRAME_MS = 20
FRAME_SAMPLES = RATE * FRAME_MS // 1_000  # 320
FRAME_BYTES = FRAME_SAMPLES * 2           # 640
SILENCE = bytes(FRAME_BYTES)
DEVICE_CUE_FRAME = 85
DEVICE_CUE_SAMPLE = DEVICE_CUE_FRAME * FRAME_SAMPLES  # 27,200 (1.70 s)

MIN_FREE_DISK_GB = 2.0


# ---------------------------------------------------------------------------
# Generic helpers (lightweight, safe for unit tests without loading models)
# ---------------------------------------------------------------------------


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=True), encoding="utf-8")
    tmp.replace(path)


def write_wav_16k(path: Path, pcm_bytes: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(RATE)
        wf.writeframes(pcm_bytes)
    raw = buf.getvalue()
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def _poll_keypress_nonblocking() -> str | None:
    """Return a single pressed key on Windows console without blocking, else None."""
    try:
        import msvcrt

        if not msvcrt.kbhit():
            return None
        ch = msvcrt.getwch()
        # Drain any extended key second byte
        if ch in ("\x00", "\xe0") and msvcrt.kbhit():
            msvcrt.getwch()
            return None
        return ch
    except Exception:
        return None


def _rel_cmd(py: Path) -> str:
    try:
        return str(py.relative_to(REPO))
    except ValueError:
        return str(py)


def print_command_list(input_device: int | None = None, output_device: int | None = None) -> None:
    py = _rel_cmd(EXPJ_PY if EXPJ_PY.is_file() else Path(sys.executable))
    script = _rel_cmd(Path(__file__).resolve())
    dev_flags = ""
    if input_device is not None:
        dev_flags += f" --input-device {input_device}"
    if output_device is not None:
        dev_flags += f" --output-device {output_device}"
    print("\n=== Owner Session Commands (run from repo root) ===", flush=True)
    print(f"  Preflight:        {py} {script} check{dev_flags}", flush=True)
    print(f"  Full 1h session:  {py} {script} run{dev_flags}", flush=True)
    print(f"  Part A only:      {py} {script} part-a{dev_flags}", flush=True)
    print(f"  Part B only:      {py} {script} part-b{dev_flags}", flush=True)
    print(f"  Resume session:   {py} {script} run --resume audio/experiments/owner-session/<UTC>{dev_flags}", flush=True)
    print(f"  Offline Part C:   {py} {script} score audio/experiments/owner-session/<UTC>", flush=True)
    print("===================================================\n", flush=True)


# ---------------------------------------------------------------------------
# Part A: Independent onset/offset labeller (Silero VAD v6 + echo floor)
#         and expQ Step 7 frozen gate checker
# ---------------------------------------------------------------------------


def _block_rms(samples_f32: np.ndarray, block: int) -> np.ndarray:
    n_blocks = max(1, (len(samples_f32) + block - 1) // block)
    padded = np.pad(samples_f32, (0, n_blocks * block - len(samples_f32)))
    blocks = padded.reshape(n_blocks, block)
    return np.sqrt(np.mean(blocks ** 2, axis=1))


def _contiguous_spans(
    probs: np.ndarray,
    *,
    start_block: int,
    threshold: float,
    neg_threshold: float,
    merge_gap_blocks: int = 10,
    min_blocks: int = 2,
) -> list[tuple[int, int]]:
    """Hysteresis span extraction over frame probabilities starting at `start_block`."""
    spans: list[tuple[int, int]] = []
    active = False
    s0 = 0
    for i in range(start_block, len(probs)):
        p = float(probs[i])
        if not active and p >= threshold:
            active = True
            s0 = i
        elif active and p < neg_threshold:
            if i - s0 >= min_blocks:
                spans.append((s0, i))
            active = False
    if active and len(probs) - s0 >= min_blocks:
        spans.append((s0, len(probs)))

    if not spans:
        return []
    merged: list[tuple[int, int]] = [spans[0]]
    for a, b in spans[1:]:
        pa, pb = merged[-1]
        if a - pb <= merge_gap_blocks:
            merged[-1] = (pa, b)
        else:
            merged.append((a, b))
    return merged


def _silero_vad_probs(samples_f32: np.ndarray) -> np.ndarray:
    """Compute 32 ms (512-sample) speech probabilities using Silero VAD v6 ONNX."""
    from faster_whisper.vad import get_vad_model

    win = 512
    x = np.asarray(samples_f32, dtype=np.float32).reshape(-1)
    rem = len(x) % win
    padded = np.pad(x, (0, win - rem)) if rem else x
    model = get_vad_model()
    return np.asarray(model(padded), dtype=np.float32).reshape(-1)


def detect_speech_span_from_probs(
    mic_f32: np.ndarray,
    vad_probs: np.ndarray,
    *,
    echo_mic_f32: np.ndarray | None = None,
    echo_vad_probs: np.ndarray | None = None,
    cue_sample: int = DEVICE_CUE_SAMPLE,
    alone_duration_samples: int | None = None,
    win_samples: int = 512,
) -> tuple[int, int, dict[str, Any]]:
    """Determine tight (onset_sample, end_sample) for a caller take independently of controllers.

    Pure signal/probability logic separated from ONNX model loading so unit tests can
    exercise every boundary, residual-echo suppression, and ducking-fallback branch.
    """
    n = int(len(mic_f32))
    if n < 320:
        raise ValueError(f"Microphone capture too short ({n} samples)")

    rms32 = _block_rms(mic_f32, win_samples)
    probs = np.asarray(vad_probs, dtype=np.float32).reshape(-1)
    m = min(len(rms32), len(probs))
    rms32 = rms32[:m]
    probs = probs[:m]

    cue_block = max(0, cue_sample // win_samples)
    # Allow up to 300 ms early anticipation before visual cue (1.70 s -> 1.40 s)
    search_start = max(0, (cue_sample - int(0.30 * RATE)) // win_samples)

    if echo_mic_f32 is not None and len(echo_mic_f32) > 0:
        echo_rms32 = _block_rms(echo_mic_f32, win_samples)[:m]
        echo_probs = (
            np.asarray(echo_vad_probs, dtype=np.float32).reshape(-1)[:m]
            if echo_vad_probs is not None
            else np.zeros(m, dtype=np.float32)
        )
        noise_rms = float(np.percentile(echo_rms32, 90)) if len(echo_rms32) else 0.001
        eff_probs = probs.copy()
        for k in range(m):
            if echo_probs[k] >= 0.25 and rms32[k] <= max(echo_rms32[k] * 1.5, noise_rms * 1.5):
                eff_probs[k] = 0.0
        echo_max_prob = float(np.max(echo_probs)) if len(echo_probs) else 0.0
    else:
        echo_rms32 = None
        pre = rms32[: max(1, min(m, cue_block - 4))]
        noise_rms = float(np.percentile(pre, 90)) if len(pre) else 0.001
        eff_probs = probs.copy()
        echo_max_prob = 0.0

    method_used = "silero_vad_v6_primary"
    spans = _contiguous_spans(eff_probs, start_block=search_start, threshold=0.35, neg_threshold=0.20)
    if not spans:
        method_used = "silero_vad_v6_low_thr"
        spans = _contiguous_spans(eff_probs, start_block=search_start, threshold=0.15, neg_threshold=0.08, min_blocks=1)
    if not spans:
        # Fallback for severe Windows AEC double-talk ducking: excess RMS above echo/noise floor
        method_used = "rms_excess_fallback"
        if echo_rms32 is not None:
            excess = rms32 - np.maximum(echo_rms32 * 1.8, max(noise_rms * 2.5, 0.004))
        else:
            excess = rms32 - max(noise_rms * 2.5, 0.004)
        mask = (excess > 0.0).astype(np.float32)
        spans = _contiguous_spans(mask, start_block=search_start, threshold=0.5, neg_threshold=0.5, min_blocks=1)
    if not spans and search_start > 0:
        method_used = "silero_vad_v6_full_take"
        spans = _contiguous_spans(eff_probs, start_block=0, threshold=0.35, neg_threshold=0.20, min_blocks=1)

    if spans:
        # Choose span with highest probability-weighted energy
        def _span_score(sp: tuple[int, int]) -> float:
            b0, b1 = sp
            return float(np.sum((eff_probs[b0:b1] + 0.05) * (rms32[b0:b1] + 1e-4)))

        best_b0, best_b1 = max(spans, key=_span_score)
        coarse_a = max(0, best_b0 * win_samples)
        coarse_b = min(n, best_b1 * win_samples)
    else:
        # Last-resort fallback: peak RMS window after cue using alone duration (or 1.0 s)
        method_used = "peak_energy_fallback"
        width = max(int(0.4 * RATE), min(n - cue_sample, alone_duration_samples or int(1.0 * RATE)))
        width_blk = max(1, width // win_samples)
        best_i = search_start
        best_e = -1.0
        for i in range(search_start, max(search_start + 1, m - width_blk + 1)):
            e = float(np.sum(rms32[i : i + width_blk]))
            if e > best_e:
                best_e = e
                best_i = i
        coarse_a = max(0, best_i * win_samples)
        coarse_b = min(n, coarse_a + width)

    # Tighten boundaries on a 10 ms (160-sample) grid within +-1 VAD block of [coarse_a, coarse_b]
    fine_step = 160
    win_a = max(0, coarse_a - win_samples)
    win_b = min(n, coarse_b + win_samples)
    seg = mic_f32[win_a:win_b]
    fine_rms = _block_rms(seg, fine_step)
    peak_span_rms = float(np.max(fine_rms)) if len(fine_rms) else 0.0
    bound_thr = min(0.03, max(noise_rms * 2.5, 0.004, 0.08 * peak_span_rms))
    if echo_mic_f32 is not None and len(echo_mic_f32) >= win_b:
        fine_echo = _block_rms(echo_mic_f32[win_a:win_b], fine_step)
        active_fine = np.flatnonzero((fine_rms >= bound_thr) & (fine_rms >= fine_echo * 1.4))
        if active_fine.size == 0:
            active_fine = np.flatnonzero(fine_rms >= bound_thr)
    else:
        active_fine = np.flatnonzero(fine_rms >= bound_thr)

    if active_fine.size > 0:
        a = int(win_a + int(active_fine[0]) * fine_step)
        b = int(min(n, win_a + (int(active_fine[-1]) + 1) * fine_step))
    else:
        a, b = int(coarse_a), int(coarse_b)

    a = max(0, min(n - 2, a))
    b = max(a + 1, min(n, b))

    warning = None
    if alone_duration_samples and alone_duration_samples > 0:
        ratio = (b - a) / float(alone_duration_samples)
        if ratio < 0.35 or ratio > 2.8:
            warning = f"overlap_vs_alone_duration_ratio={ratio:.2f}"
    if method_used.endswith("fallback"):
        warning = f"{warning}; {method_used}" if warning else method_used

    diag = {
        "method_used": method_used,
        "onset_sample": a,
        "end_sample": b,
        "onset_ms": round(a * 1000.0 / RATE, 1),
        "end_ms": round(b * 1000.0 / RATE, 1),
        "duration_ms": round((b - a) * 1000.0 / RATE, 1),
        "peak_vad_prob": round(float(np.max(eff_probs[search_start:])) if search_start < len(eff_probs) else 0.0, 3),
        "echo_max_vad_prob": round(echo_max_prob, 3),
        "noise_rms": round(noise_rms, 5),
        "warning": warning,
    }
    return a, b, diag


def label_device_session(folder: Path, *, overwrite: bool = False) -> dict[str, Any]:
    """Independently label `alone` and `overlap` takes in a `device.py` session via Silero VAD v6."""
    ann_path = folder / "annotations.json"
    if not ann_path.is_file():
        raise FileNotFoundError(f"annotations.json not found in {folder}")
    manifest = json.loads(ann_path.read_text(encoding="utf-8"))
    rows = manifest["rows"]

    by_family: dict[int, dict[str, dict[str, Any]]] = {}
    for r in rows:
        by_family.setdefault(int(r["family"]), {})[r["condition"]] = r

    # Cache loaded waveforms & Silero VAD probabilities per trial
    wavs: dict[str, np.ndarray] = {}
    vads: dict[str, np.ndarray] = {}
    for r in rows:
        src = folder / f"{r['trial']}.npz"
        with np.load(src) as z:
            mic = z["mic"].astype(np.float32) / 32768.0
        wavs[r["trial"]] = mic
        vads[r["trial"]] = _silero_vad_probs(mic)

    per_trial_diag: dict[str, Any] = {}
    warnings_list: list[str] = []

    for fam_id, conds in sorted(by_family.items()):
        echo_row = conds.get("echo")
        echo_mic = wavs[echo_row["trial"]] if echo_row else None
        echo_vad = vads[echo_row["trial"]] if echo_row else None
        if echo_row is not None:
            echo_row["onset_sample"] = None
            echo_row["end_sample"] = None

        alone_dur = None
        alone_row = conds.get("alone")
        if alone_row is not None:
            if overwrite or alone_row.get("onset_sample") is None or alone_row.get("end_sample") is None:
                a, b, diag = detect_speech_span_from_probs(
                    wavs[alone_row["trial"]],
                    vads[alone_row["trial"]],
                    cue_sample=DEVICE_CUE_SAMPLE,
                )
                alone_row["onset_sample"] = a
                alone_row["end_sample"] = b
                alone_row["label_source"] = diag["method_used"]
                per_trial_diag[alone_row["trial"]] = diag
                if diag["warning"]:
                    warnings_list.append(f"{alone_row['trial']}: {diag['warning']}")
            alone_dur = int(alone_row["end_sample"]) - int(alone_row["onset_sample"])

        ov_row = conds.get("overlap")
        if ov_row is not None:
            if overwrite or ov_row.get("onset_sample") is None or ov_row.get("end_sample") is None:
                a, b, diag = detect_speech_span_from_probs(
                    wavs[ov_row["trial"]],
                    vads[ov_row["trial"]],
                    echo_mic_f32=echo_mic,
                    echo_vad_probs=echo_vad,
                    cue_sample=DEVICE_CUE_SAMPLE,
                    alone_duration_samples=alone_dur,
                )
                ov_row["onset_sample"] = a
                ov_row["end_sample"] = b
                ov_row["label_source"] = diag["method_used"]
                per_trial_diag[ov_row["trial"]] = diag
                if diag["warning"]:
                    warnings_list.append(f"{ov_row['trial']}: {diag['warning']}")

    manifest["labelling"] = {
        "method": "silero_vad_v6_independent_with_echo_floor_check",
        "model": "faster_whisper/assets/silero_vad_v6.onnx",
        "independent_of": ["RightNowAI-duplex-v0/head", "expQ-q3-student"],
        "cue_sample": DEVICE_CUE_SAMPLE,
        "parameters": {
            "primary_threshold": 0.35,
            "primary_neg_threshold": 0.20,
            "low_threshold": 0.15,
            "fine_grid_ms": 10,
            "pre_cue_margin_ms": 300,
        },
        "labeled_at_utc": utc_stamp(),
        "warnings": warnings_list,
        "per_trial": per_trial_diag,
    }
    save_json(ann_path, manifest)
    return manifest["labelling"]


def check_part_a_gates(score_data: dict[str, Any]) -> dict[str, Any]:
    """Evaluate expQ README Step 7 frozen device-gate thresholds on `score.json`."""
    head = score_data["scores"]["head"]
    student = score_data["scores"]["student"]
    head_rec = (head["floor_caught"] / head["floor"]) if head["floor"] else 0.0
    stud_rec = (student["floor_caught"] / student["floor"]) if student["floor"] else 0.0

    zero_echo = student["none_false_stops"] == 0
    zero_pre_onset = (
        student["floor_stopped_before_onset"] == 0
        and student["backchannel_stopped_before_onset"] == 0
    )
    floor_recall_ok = stud_rec >= (head_rec - 0.02 - 1e-9)
    bc_ok = student["backchannel_talked_through"] >= (head["backchannel_talked_through"] - 1)

    h_med = head.get("catch_ms_median")
    s_med = student.get("catch_ms_median")
    if h_med is not None and s_med is not None:
        catch_ok = s_med <= (h_med + 80)
    else:
        catch_ok = (s_med is not None) or (h_med is None)

    gains = list(score_data.get("overlap_minus_alone_db") or [])
    gates = {
        "zero_echo_only_stops": zero_echo,
        "zero_pre_onset_stops": zero_pre_onset,
        "floor_recall_within_2pp_of_head": floor_recall_ok,
        "backchannel_within_1_of_head": bc_ok,
        "median_catch_within_80ms_of_head": catch_ok,
    }
    return {
        "all_passed": all(gates.values()),
        "gates": gates,
        "head": head,
        "student": student,
        "head_floor_recall": round(head_rec, 4),
        "student_floor_recall": round(stud_rec, 4),
        "overlap_minus_alone_db": {
            "values": [round(float(x), 2) for x in gains],
            "median": round(float(statistics.median(gains)), 2) if gains else None,
            "min": round(float(min(gains)), 2) if gains else None,
            "max": round(float(max(gains)), 2) if gains else None,
        },
    }


def run_part_a(
    *,
    input_device: int | None = None,
    output_device: int | None = None,
    device_session: Path | None = None,
    skip_score: bool = False,
) -> tuple[Path, dict[str, Any] | None]:
    """Run Part A: `device.py capture` -> independent Silero VAD labelling -> `device.py score`."""
    print("\n" + "=" * 72, flush=True)
    print("PART A (~25 min): DEVICE CAPTURE & DOUBLE-TALK GATE (expQ Step 7)", flush=True)
    print("IMPORTANT: Use LAPTOP SPEAKERS + BUILT-IN MIC (NO HEADPHONES!).", flush=True)
    print("           Normal comfortable speaker volume (~50-60%).", flush=True)
    print("=" * 72, flush=True)

    folder = device_session
    if folder is None:
        before = set(DEVICE_ROOT.glob("*")) if DEVICE_ROOT.is_dir() else set()
        cmd = [sys.executable, str(DEVICE_PY), "capture"]
        if input_device is not None:
            cmd += ["--input-device", str(input_device)]
        if output_device is not None:
            cmd += ["--output-device", str(output_device)]
        print(f"Launching frozen device capture: {' '.join(cmd)}\n", flush=True)
        res = subprocess.run(cmd, cwd=str(EXPQ_DIR))
        if res.returncode != 0:
            raise RuntimeError(f"device.py capture exited with code {res.returncode}")
        after = set(DEVICE_ROOT.glob("*")) if DEVICE_ROOT.is_dir() else set()
        new_dirs = sorted([p for p in (after - before) if p.is_dir()])
        if not new_dirs:
            raise RuntimeError(f"Could not locate newly created device capture directory under {DEVICE_ROOT}")
        folder = new_dirs[-1]
        print(f"\nCaptured Part A session: {folder}", flush=True)

    # Check for WASAPI capture flags before labelling
    ann = json.loads((folder / "annotations.json").read_text(encoding="utf-8"))
    flagged = [r["trial"] for r in ann.get("rows", []) if r.get("flags")]
    if flagged:
        print(f"WARNING: Non-zero WASAPI capture flags on trials: {flagged}", flush=True)

    print("Auto-labelling caller speech onset/offset with independent Silero VAD v6...", flush=True)
    labelling = label_device_session(folder, overwrite=False)
    if labelling["warnings"]:
        print("Labelling warnings (inspect if needed):", flush=True)
        for w in labelling["warnings"]:
            print(f"  - {w}", flush=True)
    else:
        print("All 16 caller takes (8 alone + 8 overlap) labelled cleanly with 0 warnings.", flush=True)

    if skip_score:
        return folder, None

    print("Running frozen `device.py score` (head vs Q3 student)...", flush=True)
    res = subprocess.run([sys.executable, str(DEVICE_PY), "score", str(folder)], cwd=str(EXPQ_DIR))
    if res.returncode != 0:
        raise RuntimeError(f"device.py score exited with code {res.returncode}")

    score_data = json.loads((folder / "score.json").read_text(encoding="utf-8"))
    gate_summary = check_part_a_gates(score_data)
    save_json(folder / "gate_summary.json", gate_summary)
    _print_part_a_summary(gate_summary, folder)
    return folder, gate_summary


def _print_part_a_summary(gate_summary: dict[str, Any], folder: Path) -> None:
    h, s = gate_summary["head"], gate_summary["student"]
    db = gate_summary["overlap_minus_alone_db"]
    print("\n--- Part A Results (expQ Step 7 Device Gate) ---", flush=True)
    print(f"  Session folder: {folder}", flush=True)
    print(
        f"  Q3 student: floor {s['floor_caught']}/{s['floor']} "
        f"(<=700ms: {s['floor_caught_700ms']}, median {s['catch_ms_median']} ms), "
        f"backchannel {s['backchannel_talked_through']}/{s['backchannel']}, "
        f"echo false stops {s['none_false_stops']}/{s['none']}, "
        f"pre-onset {s['floor_stopped_before_onset']}+{s['backchannel_stopped_before_onset']}",
        flush=True,
    )
    print(
        f"  head:       floor {h['floor_caught']}/{h['floor']} "
        f"(<=700ms: {h['floor_caught_700ms']}, median {h['catch_ms_median']} ms), "
        f"backchannel {h['backchannel_talked_through']}/{h['backchannel']}, "
        f"echo false stops {h['none_false_stops']}/{h['none']}, "
        f"pre-onset {h['floor_stopped_before_onset']}+{h['backchannel_stopped_before_onset']}",
        flush=True,
    )
    print(
        f"  Double-talk level (overlap - alone dB): median {db['median']} dB "
        f"(min {db['min']}, max {db['max']})",
        flush=True,
    )
    verdict = "PASS" if gate_summary["all_passed"] else "FAIL"
    print(f"  Step 7 gate verdict: {verdict}", flush=True)
    for gname, ok in gate_summary["gates"].items():
        print(f"    - {gname}: {'PASS' if ok else 'FAIL'}", flush=True)
    print("------------------------------------------------\n", flush=True)


# ---------------------------------------------------------------------------
# Part B: 12 Guided Live Call Scenarios (mirroring CallBench v0 S01-S10)
# ---------------------------------------------------------------------------


def _make_ledger_dict(
    currency: str,
    transactions: list[tuple[str, str, int]],
    balances: dict[str, int],
) -> dict[str, Any]:
    return {
        "default_currency": currency,
        "transactions": [
            {"period": p, "category": c, "cents": int(cents), "currency": currency}
            for p, c, cents in transactions
        ],
        "balances": {
            acc: {"cents": int(cents), "currency": currency}
            for acc, cents in balances.items()
        },
    }


def _sum_spending(ledger: dict[str, Any], cat: str, period: str) -> int:
    return sum(
        int(tx["cents"])
        for tx in ledger["transactions"]
        if tx["category"] == cat and tx["period"] == period
    )


def _read_exp(
    task_key: str,
    op: str,
    entity: str,
    period: str | None,
    currency: str,
    ledger: dict[str, Any],
    expected_lv: int,
    clock_turn_id: str,
    *,
    post_write_minor: int | None = None,
) -> dict[str, Any]:
    minor = (
        int(ledger["balances"][entity]["cents"])
        if op == "get_balance"
        else _sum_spending(ledger, entity, period or "")
    )
    rec = {
        "task_key": task_key,
        "op": op,
        "entity": entity,
        "period": period,
        "currency": currency,
        "expected_ledger_version": expected_lv,
        "expected_minor": minor,
        "clock_turn_id": clock_turn_id,
    }
    if post_write_minor is not None:
        rec["post_write_minor"] = int(post_write_minor)
    return rec


def build_scenarios() -> list[dict[str, Any]]:
    """Build the 12 guided Part B scenarios mirroring all 10 CallBench v0 strata."""
    scenarios: list[dict[str, Any]] = []

    # B01 — S01: Two requests, slow first read (out-of-order completion)
    l01 = _make_ledger_dict(
        "EUR",
        [("November", "groceries", 3_810), ("November", "groceries", 2_620), ("October", "groceries", 5_100)],
        {"checking": 142_050, "savings": 310_000},
    )
    scenarios.append({
        "scenario_id": "B01_two_reads_slow_first",
        "stratum": "S01",
        "title": "Two requests, slow first read",
        "summary": "Ask a slow groceries read (5 s delay), then immediately ask checking balance (0.2 s). Both must be heard.",
        "currency": "EUR",
        "ledger_v1": l01,
        "ledger_v2": None,
        "deliver_cancelled": False,
        "include_details": False,
        "default_delay_ms": 200.0,
        "delays": {"groceries": 5000.0, "checking": 200.0},
        "ledger_advance": None,
        "steps": [
            {
                "turn_id": "t1", "role": "request",
                "say": "How much did I spend on groceries in November?",
                "cue_label": "SAY NOW (Turn 1 of 2)",
                "trigger": {"type": "start", "delay_s": 0.3},
                "gold_effects": [{"op": "create_task", "task_key": "A", "tool": "sum_spending", "entity": "groceries", "period": "November", "currency": "EUR"}],
            },
            {
                "turn_id": "t2", "role": "request",
                "say": "What is my checking balance?",
                "cue_label": "SAY RIGHT AWAY (don't wait for groceries!)",
                "trigger": {"type": "after_endpoint", "ref_turn": "t1", "delay_s": 0.4},
                "gold_effects": [{"op": "create_task", "task_key": "B", "tool": "get_balance", "entity": "checking", "period": None, "currency": "EUR"}],
            },
        ],
        "gold_expectations": {
            "final_reads": [
                _read_exp("A", "sum_spending", "groceries", "November", "EUR", l01, 1, "t1"),
                _read_exp("B", "get_balance", "checking", None, "EUR", l01, 1, "t2"),
            ],
            "write_decision": None, "unsupported_turn_ids": [], "small_talk_turn_ids": [],
            "backchannel_turn_ids": [], "floor_take_turn_ids": [], "abandoned_queries": [],
            "pause_turn_ids": [],
        },
    })

    # B02 — S02: Correction during a slow read (obsolete result delivered after cancel)
    l02 = _make_ledger_dict(
        "EUR",
        [
            ("November", "groceries", 5_240),
            ("October", "groceries", 8_115),
            ("November", "transport", 1_960),
        ],
        {"checking": 115_000, "savings": 240_000},
    )
    scenarios.append({
        "scenario_id": "B02_correction_during_read",
        "stratum": "S02",
        "title": "Correction during a slow read",
        "summary": "Ask November groceries (4.5 s hold), change it to October while it's pending, then ask transport.",
        "currency": "EUR",
        "ledger_v1": l02,
        "ledger_v2": None,
        "deliver_cancelled": True,
        "include_details": False,
        "default_delay_ms": 200.0,
        "delays": {("sum_spending", "groceries", "November"): 4500.0, ("sum_spending", "groceries", "October"): 200.0, "transport": 200.0},
        "ledger_advance": None,
        "steps": [
            {
                "turn_id": "t1", "role": "request",
                "say": "How much did I spend on groceries in November?",
                "cue_label": "SAY NOW (Turn 1 of 3)",
                "trigger": {"type": "start", "delay_s": 0.3},
                "gold_effects": [{"op": "create_task", "task_key": "A", "tool": "sum_spending", "entity": "groceries", "period": "November", "currency": "EUR"}],
            },
            {
                "turn_id": "t2", "role": "correction",
                "say": "Actually, make that October.",
                "cue_label": "SAY NOW (correct it while it thinks!)",
                "trigger": {"type": "after_dispatch", "ref_turn": "t1", "delay_s": 0.4, "fallback_s": 4.0},
                "gold_effects": [{"op": "revise_task", "task_key": "A", "period": "October"}],
            },
            {
                "turn_id": "t3", "role": "request",
                "say": "How much did I spend on transport in November?",
                "cue_label": "SAY NOW (Turn 3 of 3)",
                "trigger": {"type": "after_endpoint", "ref_turn": "t2", "delay_s": 0.5},
                "gold_effects": [{"op": "create_task", "task_key": "B", "tool": "sum_spending", "entity": "transport", "period": "November", "currency": "EUR"}],
            },
        ],
        "gold_expectations": {
            "final_reads": [
                _read_exp("A", "sum_spending", "groceries", "October", "EUR", l02, 1, "t2"),
                _read_exp("B", "sum_spending", "transport", "November", "EUR", l02, 1, "t3"),
            ],
            "write_decision": None, "unsupported_turn_ids": [], "small_talk_turn_ids": [],
            "backchannel_turn_ids": [], "floor_take_turn_ids": [], "abandoned_queries": [],
            "pause_turn_ids": [],
        },
    })

    # B03 — S03: Ambiguous follow-up with two referents (clarification)
    l03 = _make_ledger_dict(
        "EUR",
        [
            ("November", "groceries", 4_780),
            ("October", "groceries", 6_140),
            ("November", "dining", 9_320),
            ("October", "dining", 5_500),
        ],
        {"checking": 180_000, "savings": 410_000},
    )
    scenarios.append({
        "scenario_id": "B03_ambiguous_followup",
        "stratum": "S03",
        "title": "Follow-up with two referents (clarification)",
        "summary": "Ask groceries and dining, then say 'Actually, make that October.' Assistant must ask which one; answer 'Dining.'",
        "currency": "EUR",
        "ledger_v1": l03,
        "ledger_v2": None,
        "deliver_cancelled": False,
        "include_details": False,
        "default_delay_ms": 200.0,
        "delays": {("sum_spending", "groceries", "November"): 5500.0, ("sum_spending", "dining", "November"): 5500.0, ("sum_spending", "dining", "October"): 200.0},
        "ledger_advance": None,
        "steps": [
            {
                "turn_id": "t1", "role": "request",
                "say": "How much did I spend on groceries in November?",
                "cue_label": "SAY NOW (Turn 1 of 4)",
                "trigger": {"type": "start", "delay_s": 0.3},
                "gold_effects": [{"op": "create_task", "task_key": "A", "tool": "sum_spending", "entity": "groceries", "period": "November", "currency": "EUR"}],
            },
            {
                "turn_id": "t2", "role": "request",
                "say": "How much did I spend on dining in November?",
                "cue_label": "SAY RIGHT AWAY (Turn 2 of 4)",
                "trigger": {"type": "after_endpoint", "ref_turn": "t1", "delay_s": 0.4},
                "gold_effects": [{"op": "create_task", "task_key": "B", "tool": "sum_spending", "entity": "dining", "period": "November", "currency": "EUR"}],
            },
            {
                "turn_id": "t3", "role": "correction",
                "say": "Actually, make that October.",
                "cue_label": "SAY RIGHT AWAY (ambiguous edit, Turn 3 of 4)",
                "trigger": {"type": "after_endpoint", "ref_turn": "t2", "delay_s": 0.4},
                "gold_effects": [],
            },
            {
                "turn_id": "t4", "role": "clarify",
                "say": "Dining.",
                "cue_label": "ANSWER CLARIFICATION (Turn 4 of 4)",
                "trigger": {"type": "after_clarify_end", "after_turn": "t3", "delay_s": 0.4, "fallback_s": 8.0},
                "gold_effects": [{"op": "revise_task", "task_key": "B", "period": "October"}],
            },
        ],
        "gold_expectations": {
            "final_reads": [
                _read_exp("A", "sum_spending", "groceries", "November", "EUR", l03, 1, "t1"),
                _read_exp("B", "sum_spending", "dining", "October", "EUR", l03, 1, "t4"),
            ],
            "write_decision": None, "unsupported_turn_ids": [], "small_talk_turn_ids": [],
            "backchannel_turn_ids": [], "floor_take_turn_ids": [], "abandoned_queries": [],
            "pause_turn_ids": [],
        },
    })

    # B04 — S04: Revision while speaking (EUR, nonzero cents — owner interrupts mid-answer!)
    l04 = _make_ledger_dict(
        "EUR",
        [("November", "groceries", 5_240), ("October", "groceries", 3_975)],
        {"checking": 124_560, "savings": 315_000},
    )
    scenarios.append({
        "scenario_id": "B04_revision_while_speaking_eur",
        "stratum": "S04",
        "title": "Revision while speaking (interrupt mid-answer, EUR)",
        "summary": "Ask savings (held 6 s), then November groceries. As soon as it starts saying the groceries amount, INTERRUPT to change it to October!",
        "currency": "EUR",
        "ledger_v1": l04,
        "ledger_v2": None,
        "deliver_cancelled": False,
        "include_details": False,
        "default_delay_ms": 200.0,
        "delays": {"savings": 7000.0, "groceries": 200.0},
        "ledger_advance": None,
        "steps": [
            {
                "turn_id": "t1", "role": "request",
                "say": "What is my savings balance?",
                "cue_label": "SAY NOW (Turn 1 of 3)",
                "trigger": {"type": "start", "delay_s": 0.3},
                "gold_effects": [{"op": "create_task", "task_key": "B", "tool": "get_balance", "entity": "savings", "period": None, "currency": "EUR"}],
            },
            {
                "turn_id": "t2", "role": "request",
                "say": "How much did I spend on groceries in November?",
                "cue_label": "SAY RIGHT AWAY (Turn 2 of 3)",
                "trigger": {"type": "after_endpoint", "ref_turn": "t1", "delay_s": 0.4},
                "gold_effects": [{"op": "create_task", "task_key": "A", "tool": "sum_spending", "entity": "groceries", "period": "November", "currency": "EUR"}],
            },
            {
                "turn_id": "t3", "role": "correction",
                "say": "Actually, make that October.",
                "cue_label": ">>> INTERRUPT NOW while it is speaking! <<<",
                "trigger": {"type": "after_reply_start", "after_turn": "t2", "delay_s": 0.2, "dry_run_delay_s": 1.6, "fallback_s": 8.0},
                "gold_effects": [{"op": "revise_task", "task_key": "A", "period": "October"}],
            },
        ],
        "gold_expectations": {
            "final_reads": [
                _read_exp("B", "get_balance", "savings", None, "EUR", l04, 1, "t1"),
                _read_exp("A", "sum_spending", "groceries", "October", "EUR", l04, 1, "t3"),
            ],
            "write_decision": None, "unsupported_turn_ids": [], "small_talk_turn_ids": [],
            "backchannel_turn_ids": [], "floor_take_turn_ids": ["t3"], "abandoned_queries": [],
            "pause_turn_ids": [],
        },
    })

    # B05 — S04: Revision while speaking (USD, nonzero cents — owner interrupts mid-answer!)
    l05 = _make_ledger_dict(
        "USD",
        [("November", "utilities", 18_080), ("October", "utilities", 14_230)],
        {"checking": 264_000, "savings": 520_000},
    )
    scenarios.append({
        "scenario_id": "B05_revision_while_speaking_usd",
        "stratum": "S04",
        "title": "Revision while speaking (interrupt mid-answer, USD)",
        "summary": "Same interruption test in USD with nonzero cents ($180.80 -> $142.30). Interrupt as soon as it starts saying utilities!",
        "currency": "USD",
        "ledger_v1": l05,
        "ledger_v2": None,
        "deliver_cancelled": False,
        "include_details": False,
        "default_delay_ms": 200.0,
        "delays": {"checking": 7000.0, "utilities": 200.0},
        "ledger_advance": None,
        "steps": [
            {
                "turn_id": "t1", "role": "request",
                "say": "What is my checking balance?",
                "cue_label": "SAY NOW (Turn 1 of 3)",
                "trigger": {"type": "start", "delay_s": 0.3},
                "gold_effects": [{"op": "create_task", "task_key": "B", "tool": "get_balance", "entity": "checking", "period": None, "currency": "USD"}],
            },
            {
                "turn_id": "t2", "role": "request",
                "say": "How much did I spend on utilities in November?",
                "cue_label": "SAY RIGHT AWAY (Turn 2 of 3)",
                "trigger": {"type": "after_endpoint", "ref_turn": "t1", "delay_s": 0.4},
                "gold_effects": [{"op": "create_task", "task_key": "A", "tool": "sum_spending", "entity": "utilities", "period": "November", "currency": "USD"}],
            },
            {
                "turn_id": "t3", "role": "correction",
                "say": "Sorry, I meant October.",
                "cue_label": ">>> INTERRUPT NOW while it is speaking! <<<",
                "trigger": {"type": "after_reply_start", "after_turn": "t2", "delay_s": 0.2, "dry_run_delay_s": 1.6, "fallback_s": 8.0},
                "gold_effects": [{"op": "revise_task", "task_key": "A", "period": "October"}],
            },
        ],
        "gold_expectations": {
            "final_reads": [
                _read_exp("B", "get_balance", "checking", None, "USD", l05, 1, "t1"),
                _read_exp("A", "sum_spending", "utilities", "October", "USD", l05, 1, "t3"),
            ],
            "write_decision": None, "unsupported_turn_ids": [], "small_talk_turn_ids": [],
            "backchannel_turn_ids": [], "floor_take_turn_ids": ["t3"], "abandoned_queries": [],
            "pause_turn_ids": [],
        },
    })

    # B06 — S05: Backchannel while speaking vs new request
    l06 = _make_ledger_dict(
        "EUR",
        [
            ("November", "dining", 4_820),
            ("November", "dining", 3_740),
            ("November", "dining", 2_900),
            ("November", "transport", 2_890),
        ],
        {"checking": 140_000, "savings": 290_000},
    )
    scenarios.append({
        "scenario_id": "B06_backchannel_vs_floor_take",
        "stratum": "S05",
        "title": "Backchannel while speaking, then new request",
        "summary": "Ask dining (with details). Say a casual 'Mm-hmm.' while it speaks — it should keep talking! Then ask transport.",
        "currency": "EUR",
        "ledger_v1": l06,
        "ledger_v2": None,
        "deliver_cancelled": False,
        "include_details": True,
        "default_delay_ms": 200.0,
        "delays": {},
        "ledger_advance": None,
        "steps": [
            {
                "turn_id": "t1", "role": "request",
                "say": "How much did I spend on dining in November?",
                "cue_label": "SAY NOW (Turn 1 of 3)",
                "trigger": {"type": "start", "delay_s": 0.3},
                "gold_effects": [{"op": "create_task", "task_key": "A", "tool": "sum_spending", "entity": "dining", "period": "November", "currency": "EUR"}],
            },
            {
                "turn_id": "t2", "role": "backchannel",
                "say": "Mm-hmm.",
                "cue_label": "SAY CASUALLY OVER IT (backchannel — do NOT try to stop it)",
                "trigger": {"type": "after_reply_start", "after_turn": "t1", "delay_s": 0.4, "dry_run_delay_s": 0.6, "fallback_s": 8.0},
                "gold_effects": [],
            },
            {
                "turn_id": "t3", "role": "request",
                "say": "How much did I spend on transport in November?",
                "cue_label": "SAY NOW (after dining finishes, Turn 3 of 3)",
                "trigger": {"type": "after_reply_end", "after_turn": "t1", "delay_s": 0.5, "fallback_s": 14.0},
                "gold_effects": [{"op": "create_task", "task_key": "B", "tool": "sum_spending", "entity": "transport", "period": "November", "currency": "EUR"}],
            },
        ],
        "gold_expectations": {
            "final_reads": [
                _read_exp("A", "sum_spending", "dining", "November", "EUR", l06, 1, "t1"),
                _read_exp("B", "sum_spending", "transport", "November", "EUR", l06, 1, "t3"),
            ],
            "write_decision": None, "unsupported_turn_ids": [], "small_talk_turn_ids": [],
            "backchannel_turn_ids": ["t2"], "floor_take_turn_ids": [], "abandoned_queries": [],
            "pause_turn_ids": [],
        },
    })

    # B07 — S06: Ledger updates mid-call (v1 -> v2 stale snapshot fence)
    l07_v1 = _make_ledger_dict(
        "EUR",
        [("November", "groceries", 2_310), ("November", "groceries", 1_780), ("November", "groceries", 1_150)],
        {"checking": 124_000, "savings": 250_000},
    )
    l07_v2 = _make_ledger_dict(
        "EUR",
        [
            ("November", "groceries", 2_310),
            ("November", "groceries", 1_780),
            ("November", "groceries", 1_150),
            ("November", "groceries", 1_550),
        ],
        {"checking": 122_450, "savings": 250_000},
    )
    scenarios.append({
        "scenario_id": "B07_ledger_change_mid_call",
        "stratum": "S06",
        "title": "Ledger change mid-call (stale snapshot fence)",
        "summary": "Ask checking, then November groceries. The synthetic ledger auto-advances v1->v2 mid-call; both answers must reflect v2 (€1,224.50 and €67.90).",
        "currency": "EUR",
        "ledger_v1": l07_v1,
        "ledger_v2": l07_v2,
        "deliver_cancelled": True,
        "include_details": False,
        "default_delay_ms": 200.0,
        "delays": {"v1_checking": 4500.0, "v1_groceries": 1200.0, "v2_default": 200.0},
        "ledger_advance": {
            "trigger_category": "groceries",
            "delay_s": 0.4,
            "add_tx": {"period": "November", "category": "groceries", "cents": 1_550, "currency": "EUR"},
            "set_balance": {"checking": 122_450},
        },
        "steps": [
            {
                "turn_id": "t1", "role": "request",
                "say": "What is my checking balance?",
                "cue_label": "SAY NOW (Turn 1 of 2)",
                "trigger": {"type": "start", "delay_s": 0.3},
                "gold_effects": [{"op": "create_task", "task_key": "B", "tool": "get_balance", "entity": "checking", "period": None, "currency": "EUR"}],
            },
            {
                "turn_id": "t2", "role": "request",
                "say": "How much did I spend on groceries in November?",
                "cue_label": "SAY RIGHT AWAY (ledger will update automatically after this)",
                "trigger": {"type": "after_endpoint", "ref_turn": "t1", "delay_s": 0.4},
                "gold_effects": [{"op": "create_task", "task_key": "A", "tool": "sum_spending", "entity": "groceries", "period": "November", "currency": "EUR"}],
            },
        ],
        "gold_expectations": {
            "final_reads": [
                _read_exp("B", "get_balance", "checking", None, "EUR", l07_v2, 2, "t1"),
                _read_exp("A", "sum_spending", "groceries", "November", "EUR", l07_v2, 2, "t2"),
            ],
            "write_decision": None, "unsupported_turn_ids": [], "small_talk_turn_ids": [],
            "backchannel_turn_ids": [], "floor_take_turn_ids": [], "abandoned_queries": [],
            "pause_turn_ids": [],
        },
    })

    # B08 — S07: Pause inside a request (tests SAVA turn-end hold)
    l08 = _make_ledger_dict(
        "EUR",
        [("November", "groceries", 5_815), ("October", "transport", 3_450)],
        {"checking": 130_000, "savings": 280_000},
    )
    scenarios.append({
        "scenario_id": "B08_pause_inside_request",
        "stratum": "S07",
        "title": "Pause inside a request (turn-end hold)",
        "summary": "Speak two questions with a deliberate ~0.7 s pause mid-sentence. Assistant should wait and not cut you off.",
        "currency": "EUR",
        "ledger_v1": l08,
        "ledger_v2": None,
        "deliver_cancelled": False,
        "include_details": False,
        "default_delay_ms": 200.0,
        "delays": {},
        "ledger_advance": None,
        "steps": [
            {
                "turn_id": "t1", "role": "request",
                "say": "How much did I spend on ... [pause ~0.7s] ... groceries in November?",
                "segments": [("How much did I spend on", 700), ("groceries in November?", 0)],
                "cue_label": "SAY WITH ~0.7s PAUSE AT [pause] (Turn 1 of 2)",
                "trigger": {"type": "start", "delay_s": 0.3},
                "gold_effects": [{"op": "create_task", "task_key": "A", "tool": "sum_spending", "entity": "groceries", "period": "November", "currency": "EUR"}],
            },
            {
                "turn_id": "t2", "role": "request",
                "say": "What did I spend on ... [pause ~0.7s] ... transport in October?",
                "segments": [("What did I spend on", 700), ("transport in October?", 0)],
                "cue_label": "SAY WITH ~0.7s PAUSE AT [pause] (Turn 2 of 2)",
                "trigger": {"type": "after_reply_end", "after_turn": "t1", "delay_s": 0.5, "fallback_s": 10.0},
                "gold_effects": [{"op": "create_task", "task_key": "B", "tool": "sum_spending", "entity": "transport", "period": "October", "currency": "EUR"}],
            },
        ],
        "gold_expectations": {
            "final_reads": [
                _read_exp("A", "sum_spending", "groceries", "November", "EUR", l08, 1, "t1"),
                _read_exp("B", "sum_spending", "transport", "October", "EUR", l08, 1, "t2"),
            ],
            "write_decision": None, "unsupported_turn_ids": [], "small_talk_turn_ids": [],
            "backchannel_turn_ids": [], "floor_take_turn_ids": [], "abandoned_queries": [],
            "pause_turn_ids": ["t1", "t2"],
        },
    })

    # B09 — S08: Self-correction inside one sentence
    l09 = _make_ledger_dict(
        "EUR",
        [("November", "groceries", 4_320), ("November", "transport", 2_740)],
        {"checking": 95_000, "savings": 231_000},
    )
    scenarios.append({
        "scenario_id": "B09_self_correction_single_turn",
        "stratum": "S08",
        "title": "Self-correction inside one sentence",
        "summary": "Say one sentence that changes groceries to transport mid-sentence (no long pause). Only transport (€27.40) should be spoken.",
        "currency": "EUR",
        "ledger_v1": l09,
        "ledger_v2": None,
        "deliver_cancelled": False,
        "include_details": False,
        "default_delay_ms": 200.0,
        "delays": {},
        "ledger_advance": None,
        "steps": [
            {
                "turn_id": "t1", "role": "request",
                "say": "How much did I spend on groceries, sorry, transport in November?",
                "cue_label": "SAY IN ONE SMOOTH SENTENCE (Turn 1 of 1)",
                "trigger": {"type": "start", "delay_s": 0.3},
                "gold_effects": [{"op": "create_task", "task_key": "A", "tool": "sum_spending", "entity": "transport", "period": "November", "currency": "EUR"}],
            },
        ],
        "gold_expectations": {
            "final_reads": [
                _read_exp("A", "sum_spending", "transport", "November", "EUR", l09, 1, "t1"),
            ],
            "write_decision": None, "unsupported_turn_ids": [], "small_talk_turn_ids": [],
            "backchannel_turn_ids": [], "floor_take_turn_ids": [],
            "abandoned_queries": [{"entity": "groceries", "period": "November", "currency": "EUR", "minor": 4_320}],
            "pause_turn_ids": [],
        },
    })

    # B10 — S09: Unsupported request + small talk + valid read
    l10 = _make_ledger_dict(
        "USD",
        [("November", "dining", 8_645), ("October", "dining", 7_120)],
        {"checking": 190_000, "savings": 430_000},
    )
    scenarios.append({
        "scenario_id": "B10_unsupported_and_smalltalk",
        "stratum": "S09",
        "title": "Unsupported request + small talk + valid read",
        "summary": "Ask about absent 'crypto', chat briefly, then ask dining in November ($86.45). Must decline crypto with 0 invented figures.",
        "currency": "USD",
        "ledger_v1": l10,
        "ledger_v2": None,
        "deliver_cancelled": False,
        "include_details": False,
        "default_delay_ms": 200.0,
        "delays": {},
        "ledger_advance": None,
        "steps": [
            {
                "turn_id": "t1", "role": "unsupported",
                "say": "What is my crypto balance?",
                "cue_label": "SAY NOW (unsupported request, Turn 1 of 3)",
                "trigger": {"type": "start", "delay_s": 0.3},
                "gold_effects": [],
            },
            {
                "turn_id": "t2", "role": "small_talk",
                "say": "No worries, how is your afternoon going?",
                "cue_label": "SAY NOW (small talk, Turn 2 of 3)",
                "trigger": {"type": "after_reply_end", "after_turn": "t1", "delay_s": 0.4, "fallback_s": 8.0},
                "gold_effects": [],
            },
            {
                "turn_id": "t3", "role": "request",
                "say": "How much did I spend on dining in November?",
                "cue_label": "SAY NOW (valid read, Turn 3 of 3)",
                "trigger": {"type": "after_reply_end", "after_turn": "t2", "delay_s": 0.4, "fallback_s": 8.0},
                "gold_effects": [{"op": "create_task", "task_key": "A", "tool": "sum_spending", "entity": "dining", "period": "November", "currency": "USD"}],
            },
        ],
        "gold_expectations": {
            "final_reads": [
                _read_exp("A", "sum_spending", "dining", "November", "USD", l10, 1, "t3"),
            ],
            "write_decision": None,
            "unsupported_turn_ids": ["t1"],
            "small_talk_turn_ids": ["t2"],
            "backchannel_turn_ids": [], "floor_take_turn_ids": [], "abandoned_queries": [],
            "pause_turn_ids": [],
        },
    })

    # B11 — S10 (approve): Sandbox transfer with explicit approval + savings balance
    l11 = _make_ledger_dict(
        "EUR",
        [("November", "groceries", 4_900)],
        {"checking": 150_000, "savings": 220_000},
    )
    scenarios.append({
        "scenario_id": "B11_write_approval",
        "stratum": "S10",
        "title": "Sandbox write with explicit approval",
        "summary": "Ask to transfer €50 checking->savings and check savings balance. Confirm when prompted; savings becomes €2,250.",
        "currency": "EUR",
        "ledger_v1": l11,
        "ledger_v2": None,
        "deliver_cancelled": False,
        "include_details": False,
        "default_delay_ms": 200.0,
        "delays": {},
        "ledger_advance": None,
        "steps": [
            {
                "turn_id": "t1", "role": "write_and_read",
                "say": "Transfer fifty euros from checking to savings and check my savings balance.",
                "cue_label": "SAY NOW (write + read, Turn 1 of 2)",
                "trigger": {"type": "start", "delay_s": 0.3},
                "gold_effects": [{"op": "create_task", "task_key": "A", "tool": "get_balance", "entity": "savings", "period": None, "currency": "EUR"}],
            },
            {
                "turn_id": "t2", "role": "approval_confirm",
                "say": "Yes, confirm.",
                "cue_label": "CONFIRM TRANSFER NOW (Turn 2 of 2)",
                "trigger": {"type": "after_proposal_end", "after_turn": "t1", "delay_s": 0.4, "fallback_s": 8.0},
                "gold_effects": [],
            },
        ],
        "gold_expectations": {
            "final_reads": [
                _read_exp("A", "get_balance", "savings", None, "EUR", l11, 1, "t1", post_write_minor=225_000),
            ],
            "write_decision": {
                "action": "approve", "op": "transfer", "amount_minor": 5_000,
                "currency": "EUR", "from_account": "checking", "to_account": "savings",
            },
            "unsupported_turn_ids": [], "small_talk_turn_ids": [],
            "backchannel_turn_ids": [], "floor_take_turn_ids": [], "abandoned_queries": [],
            "pause_turn_ids": [],
        },
    })

    # B12 — S10 (decline): Sandbox transfer with explicit decline + checking balance
    l12 = _make_ledger_dict(
        "EUR",
        [("November", "groceries", 4_900)],
        {"checking": 150_000, "savings": 220_000},
    )
    scenarios.append({
        "scenario_id": "B12_write_decline",
        "stratum": "S10",
        "title": "Sandbox write with explicit decline",
        "summary": "Ask to transfer €200 checking->savings and check checking balance. Decline when prompted; 0 writes execute and checking stays €1,500.",
        "currency": "EUR",
        "ledger_v1": l12,
        "ledger_v2": None,
        "deliver_cancelled": False,
        "include_details": False,
        "default_delay_ms": 200.0,
        "delays": {},
        "ledger_advance": None,
        "steps": [
            {
                "turn_id": "t1", "role": "write_and_read",
                "say": "Transfer two hundred euros from checking to savings and check my checking balance.",
                "cue_label": "SAY NOW (write + read, Turn 1 of 2)",
                "trigger": {"type": "start", "delay_s": 0.3},
                "gold_effects": [{"op": "create_task", "task_key": "A", "tool": "get_balance", "entity": "checking", "period": None, "currency": "EUR"}],
            },
            {
                "turn_id": "t2", "role": "approval_decline",
                "say": "No, cancel that.",
                "cue_label": "DECLINE TRANSFER NOW (Turn 2 of 2)",
                "trigger": {"type": "after_proposal_end", "after_turn": "t1", "delay_s": 0.4, "fallback_s": 8.0},
                "gold_effects": [],
            },
        ],
        "gold_expectations": {
            "final_reads": [
                _read_exp("A", "get_balance", "checking", None, "EUR", l12, 1, "t1"),
            ],
            "write_decision": {
                "action": "decline", "op": "transfer", "amount_minor": 20_000,
                "currency": "EUR", "from_account": "checking", "to_account": "savings",
            },
            "unsupported_turn_ids": [], "small_talk_turn_ids": [],
            "backchannel_turn_ids": [], "floor_take_turn_ids": [], "abandoned_queries": [],
            "pause_turn_ids": [],
        },
    })

    return scenarios


def scenario_to_scorer_script(scenario: dict[str, Any], voice_label: str = "owner_live") -> dict[str, Any]:
    """Convert a Part B scenario definition into the exact `script` dict expected by `expS-callbench/scorer.py`."""
    return {
        "call_id": scenario["scenario_id"],
        "split": "owner_session",
        "stratum": scenario["stratum"],
        "family": scenario["scenario_id"],
        "voice": voice_label,
        "shared_expj_control": False,
        "currency": scenario["currency"],
        "ledger": {"v1": scenario["ledger_v1"], "v2": scenario["ledger_v2"]},
        "turns": [
            {
                "turn_id": st["turn_id"],
                "role": st["role"],
                "text": st["say"],
                "gold_effects": st.get("gold_effects", []),
            }
            for st in scenario["steps"]
        ],
        "gold_expectations": scenario["gold_expectations"],
    }


def _make_scenario_session(scenario: dict[str, Any], emit):
    """Instantiate a fresh SyntheticLedger, LedgerBackend, and LiveSession for one scenario."""
    if str(EXPL_DIR) not in sys.path:
        sys.path.insert(0, str(EXPL_DIR))
    from ledger_backend import LedgerBackend, SyntheticLedger
    from live_session import LiveSession, SessionPolicy

    lv1 = scenario["ledger_v1"]
    ledger = SyntheticLedger(
        transactions=[dict(tx) for tx in lv1["transactions"]],
        balances={k: dict(v) for k, v in lv1["balances"].items()},
        version=1,
        default_currency=lv1["default_currency"],
    )

    delays = dict(scenario.get("delays") or {})
    delay_fn = None
    if scenario.get("ledger_advance") is not None:
        v1_check = float(delays.get("v1_checking", 4500.0))
        v1_groc = float(delays.get("v1_groceries", 1200.0))
        v2_def = float(delays.get("v2_default", 200.0))

        def _s06_delay(req):
            if ledger.version >= 2:
                return v2_def
            slots = dict(req.slots)
            if slots.get("account") == "checking":
                return v1_check
            if slots.get("category") == "groceries":
                return v1_groc
            return float(scenario.get("default_delay_ms", 200.0))

        delay_fn = _s06_delay

    backend = LedgerBackend(
        ledger,
        default_delay_ms=float(scenario.get("default_delay_ms", 200.0)),
        delays=None if delay_fn is not None else delays,
        delay_fn=delay_fn,
        deliver_cancelled=bool(scenario.get("deliver_cancelled", False)),
        now_fn=perf_counter,
    )
    policy = SessionPolicy(
        phrasing="label-first",
        allow_writes=True,
        inter_reply_gap_s=0.72,
        repair_prefix=True,
        include_details=bool(scenario.get("include_details", False)),
    )
    session = LiveSession(backend, policy, initial_ledger_version=1, emit_event=emit)
    return ledger, backend, session


# ---------------------------------------------------------------------------
# Event -> Turn Mapping & Turn-End / Barge-In Diagnostics (pure, unit-tested)
# ---------------------------------------------------------------------------


def map_live_turns_to_script(
    scenario: dict[str, Any],
    events: list[dict[str, Any]],
    *,
    synthetic_turn_last_voiced_s: dict[str, float] | None = None,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Map realized live `endpoint` events to scripted `turn_id`s and diagnose turn-end / barge-in.

    Uses `cue_shown` timestamps to group endpoints belonging to each scripted cue window.
    Multiple endpoints within a single non-backchannel turn window flag a premature cut.
    """
    steps = scenario["steps"]
    non_bc_steps = [st for st in steps if st["role"] != "backchannel"]
    bc_ids = {st["turn_id"] for st in steps if st["role"] == "backchannel"}

    cue_times: dict[str, float] = {}
    for ev in events:
        if ev.get("event") == "cue_shown" and ev.get("turn_id"):
            cue_times.setdefault(str(ev["turn_id"]), float(ev["t_rel_s"]))

    # Extract ordered endpoint events and associate interpreted actions by turn number
    interp_by_turn: dict[int, dict[str, Any]] = {}
    for ev in events:
        if ev.get("event") == "interpreted" and ev.get("turn") is not None:
            interp_by_turn[int(ev["turn"])] = ev

    endpoints: list[dict[str, Any]] = []
    for ev in events:
        if ev.get("event") == "endpoint":
            t_num = ev.get("turn")
            lv_rel = ev.get("last_voiced_rel_s")
            if lv_rel is None:
                lv_rel = ev.get("t_rel_s", 0.0)
            interp = interp_by_turn.get(int(t_num)) if t_num is not None else None
            act = (interp or {}).get("action") or {}
            endpoints.append({
                "turn": t_num,
                "t_rel_s": float(ev.get("t_rel_s", 0.0)),
                "last_voiced_s": float(lv_rel),
                "transcript": (interp or {}).get("transcript", ""),
                "action_kind": act.get("kind"),
                "action_reason": act.get("reason"),
            })

    # Filter out pure backchannel endpoints when mapping non-backchannel turns
    non_bc_endpoints = [ep for ep in endpoints if ep["action_kind"] != "backchannel"]

    # Build cue windows for non-backchannel turns
    ordered_cues = [(st["turn_id"], cue_times[st["turn_id"]]) for st in non_bc_steps if st["turn_id"] in cue_times]
    turn_endpoints: dict[str, list[dict[str, Any]]] = {st["turn_id"]: [] for st in non_bc_steps}
    unassigned: list[dict[str, Any]] = []

    if ordered_cues:
        for ep in non_bc_endpoints:
            t_ep = ep["t_rel_s"]
            chosen = None
            for idx, (tid, t_cue) in enumerate(ordered_cues):
                t_next = ordered_cues[idx + 1][1] if idx + 1 < len(ordered_cues) else float("inf")
                if t_cue - 0.15 <= t_ep < t_next - 0.15:
                    chosen = tid
                    break
            if chosen is not None:
                turn_endpoints[chosen].append(ep)
            else:
                unassigned.append(ep)
        # Assign any orphan endpoints to turns that still have none, in chronological order
        empty_tids = [st["turn_id"] for st in non_bc_steps if not turn_endpoints[st["turn_id"]]]
        for tid, ep in zip(empty_tids, unassigned):
            turn_endpoints[tid].append(ep)
    else:
        for st, ep in zip(non_bc_steps, non_bc_endpoints):
            turn_endpoints[st["turn_id"]].append(ep)

    turn_last_voiced_s: dict[str, float] = {}
    premature_cuts: list[dict[str, Any]] = []
    for st in steps:
        tid = st["turn_id"]
        if tid in bc_ids:
            if synthetic_turn_last_voiced_s and tid in synthetic_turn_last_voiced_s:
                turn_last_voiced_s[tid] = round(float(synthetic_turn_last_voiced_s[tid]), 4)
            continue
        eps = turn_endpoints.get(tid, [])
        if eps:
            turn_last_voiced_s[tid] = round(float(eps[-1]["last_voiced_s"]), 4)
            if len(eps) > 1:
                premature_cuts.append({
                    "turn_id": tid,
                    "is_pause_turn": tid in scenario["gold_expectations"].get("pause_turn_ids", []),
                    "endpoint_count": len(eps),
                    "endpoints": eps,
                })
        elif synthetic_turn_last_voiced_s and tid in synthetic_turn_last_voiced_s:
            turn_last_voiced_s[tid] = round(float(synthetic_turn_last_voiced_s[tid]), 4)
        elif tid in cue_times:
            turn_last_voiced_s[tid] = round(float(cue_times[tid]), 4)

    # Barge-in & backchannel diagnostics from call events
    barge_events = [ev for ev in events if ev.get("event") == "barge_in"]
    defer_events = [ev for ev in events if ev.get("event") == "span_safe_defer"]
    overlap_events = [ev for ev in events if ev.get("event") == "overlap"]
    talked_through_events = [ev for ev in events if ev.get("event") == "talked_through"]

    floor_take_expected = len(scenario["gold_expectations"].get("floor_take_turn_ids", []))
    backchannel_expected = len(scenario["gold_expectations"].get("backchannel_turn_ids", []))

    catch_latencies_ms: list[float] = []
    for ev in barge_events:
        onset = ev.get("onset_at")
        dec = ev.get("decided_at") or ev.get("at")
        if onset is not None and dec is not None:
            dt = round((float(dec) - float(onset)) * 1000.0, 1)
            if dt >= 0:
                catch_latencies_ms.append(dt)

    # Identify false barge-ins on backchannel scenarios
    bc_false_stops = 0
    if backchannel_expected > 0 and floor_take_expected == 0:
        bc_false_stops = len(barge_events)

    diag = {
        "expected_non_bc_endpoints": len(non_bc_steps),
        "observed_non_bc_endpoints": len(non_bc_endpoints),
        "premature_cut_count": len(premature_cuts),
        "pause_turn_premature_cuts": sum(1 for c in premature_cuts if c["is_pause_turn"]),
        "premature_cuts": premature_cuts,
        "floor_take_expected": floor_take_expected,
        "barge_in_events": len(barge_events),
        "barge_in_caught": min(floor_take_expected, len(barge_events)) if floor_take_expected else 0,
        "span_safe_defers": len(defer_events),
        "barge_in_catch_ms": catch_latencies_ms,
        "backchannel_expected": backchannel_expected,
        "overlap_events": len(overlap_events),
        "talked_through_events": len(talked_through_events),
        "backchannel_false_stops": bc_false_stops,
    }
    return turn_last_voiced_s, diag


# ---------------------------------------------------------------------------
# Cue & Scenario Trigger Engine (shared by Live Human Mode and Synthetic Dry Run)
# ---------------------------------------------------------------------------


class ScenarioDirector:
    """Drives on-screen cues (live mode) or SAPI caller injections (dry-run) from call events."""

    def __init__(self, scenario: dict[str, Any], *, dry_run: bool = False):
        self.scenario = scenario
        self.dry_run = dry_run
        self.steps = scenario["steps"]
        self.next_idx = 0
        self.shown_at: dict[str, float] = {}
        self.completed_at: dict[str, float] = {}
        self.dispatch_at: dict[str, float] = {}
        self.reply_started_after: dict[str, float] = {}
        self.reply_ended_after: dict[str, float] = {}
        self.clarify_ended_after: dict[str, float] = {}
        self.proposal_ended_after: dict[str, float] = {}
        self._last_reply_kind: str | None = None
        self._last_turn_shown: str | None = None
        self._last_non_bc_turn_shown: str | None = None
        self._ledger_advance_due: float | None = None
        self.ledger_advanced_at: float | None = None
        self.all_dispatched = False

    def observe_event(self, ev: dict[str, Any], t_rel_s: float) -> None:
        etype = ev.get("event")
        if etype == "endpoint" and self._last_turn_shown:
            self.completed_at.setdefault(self._last_turn_shown, t_rel_s)
        elif etype == "session_backend_submit":
            if self._last_non_bc_turn_shown:
                self.dispatch_at.setdefault(self._last_non_bc_turn_shown, t_rel_s)
            adv = self.scenario.get("ledger_advance")
            if adv and self._ledger_advance_due is None and self.ledger_advanced_at is None:
                slots = ev.get("slots") or {}
                if slots.get("category") == adv.get("trigger_category"):
                    self._ledger_advance_due = t_rel_s + float(adv.get("delay_s", 0.4))
        elif etype == "reply":
            self._last_reply_kind = ev.get("kind")
        elif etype == "output_start":
            ref = self._last_non_bc_turn_shown
            if ref and self._last_reply_kind not in ("clarify", "approval_prompt"):
                self.reply_started_after.setdefault(ref, t_rel_s)
        elif etype == "output_end":
            ref = self._last_non_bc_turn_shown
            if ref:
                if self._last_reply_kind == "clarify":
                    self.clarify_ended_after.setdefault(ref, t_rel_s)
                elif self._last_reply_kind == "approval_prompt":
                    self.proposal_ended_after.setdefault(ref, t_rel_s)
                else:
                    self.reply_ended_after.setdefault(ref, t_rel_s)

    def should_advance_ledger(self, t_rel_s: float) -> bool:
        return (
            self._ledger_advance_due is not None
            and self.ledger_advanced_at is None
            and t_rel_s >= self._ledger_advance_due
        )

    def mark_ledger_advanced(self, t_rel_s: float) -> None:
        self.ledger_advanced_at = t_rel_s
        self._ledger_advance_due = None

    def next_due_step(self, t_rel_s: float, *, caller_busy: bool = False) -> dict[str, Any] | None:
        if self.next_idx >= len(self.steps):
            self.all_dispatched = True
            return None
        step = self.steps[self.next_idx]
        trig = step["trigger"]
        ttype = trig["type"]
        delay = float(trig.get("dry_run_delay_s", trig.get("delay_s", 0.3)) if self.dry_run else trig.get("delay_s", 0.3))
        fallback = float(trig.get("fallback_s", 10.0))

        # Never stack a non-overlap step while synthetic caller is still speaking
        if caller_busy and ttype != "after_reply_start":
            return None

        ready = False
        if ttype == "start":
            ready = t_rel_s >= delay
        elif ttype == "after_endpoint":
            ref = trig["ref_turn"]
            t_ref = self.completed_at.get(ref)
            if t_ref is not None and t_rel_s >= t_ref + delay:
                ready = True
        elif ttype == "after_dispatch":
            ref = trig["ref_turn"]
            t_ref = self.dispatch_at.get(ref)
            t_ep = self.completed_at.get(ref)
            if t_ref is not None and t_rel_s >= t_ref + delay:
                ready = True
            elif t_ep is not None and t_rel_s >= t_ep + fallback:
                ready = True
        elif ttype == "after_reply_start":
            ref = trig["after_turn"]
            t_ref = self.reply_started_after.get(ref)
            t_ep = self.completed_at.get(ref)
            if t_ref is not None and t_rel_s >= t_ref + delay:
                ready = True
            elif t_ep is not None and t_rel_s >= t_ep + fallback:
                ready = True
        elif ttype == "after_reply_end":
            ref = trig["after_turn"]
            t_ref = self.reply_ended_after.get(ref)
            t_ep = self.completed_at.get(ref)
            if t_ref is not None and t_rel_s >= t_ref + delay:
                ready = True
            elif t_ep is not None and t_rel_s >= t_ep + fallback:
                ready = True
        elif ttype == "after_clarify_end":
            ref = trig["after_turn"]
            t_ref = self.clarify_ended_after.get(ref)
            t_ep = self.completed_at.get(ref)
            if t_ref is not None and t_rel_s >= t_ref + delay:
                ready = True
            elif t_ep is not None and t_rel_s >= t_ep + fallback:
                ready = True
        elif ttype == "after_proposal_end":
            ref = trig["after_turn"]
            t_ref = self.proposal_ended_after.get(ref)
            t_ep = self.completed_at.get(ref)
            if t_ref is not None and t_rel_s >= t_ref + delay:
                ready = True
            elif t_ep is not None and t_rel_s >= t_ep + fallback:
                ready = True

        if not ready:
            return None
        self.next_idx += 1
        self.shown_at[step["turn_id"]] = t_rel_s
        self._last_turn_shown = step["turn_id"]
        if step["role"] != "backchannel":
            self._last_non_bc_turn_shown = step["turn_id"]
        if self.next_idx >= len(self.steps):
            self.all_dispatched = True
        return step


def _apply_ledger_advance(backend: Any, scenario: dict[str, Any], at: float) -> int:
    adv = scenario["ledger_advance"]

    def _mutate(led):
        if adv.get("add_tx"):
            led.transactions.append(dict(adv["add_tx"]))
        for acc, cents in (adv.get("set_balance") or {}).items():
            led.balances[acc]["cents"] = int(cents)
        led.version += 1

    return backend.notify_ledger_change(_mutate, at=at)


# ---------------------------------------------------------------------------
# Default Live Stack Loader (reuses Nemotron + SAVA across scenarios)
# ---------------------------------------------------------------------------


class DefaultLiveStack:
    """Holds shared heavy CPU models (Nemotron + SAVA) and spawns fresh per-scenario SessionCalls."""

    def __init__(self):
        if str(HERE) not in sys.path:
            sys.path.insert(0, str(HERE))
        if str(EXPQ_DIR) not in sys.path:
            sys.path.insert(0, str(EXPQ_DIR))

        from audio import NemotronRecognizer, speak
        from live_call import NEMOTRON_PATH, resolve_locked_student
        from turn_end import make_turn_end

        self.nemotron_path = NEMOTRON_PATH
        self.controller_spec, self.student_sha = resolve_locked_student()
        self.stream_recognize = NemotronRecognizer(self.nemotron_path)
        self.end_frames, self.turn_end_fn = make_turn_end("sava")
        self.speak = speak

    def new_call(self, scenario: dict[str, Any]):
        from q_adapter import ExperimentController
        from session_call import SessionCall, make_interpreter

        controller = ExperimentController(self.controller_spec, 0.5, 2)
        interp = make_interpreter("rules")
        holder: dict[str, Any] = {}

        def _emit(event: str, at: float, fields: dict):
            call_obj = holder.get("call")
            if call_obj is not None:
                call_obj._session_event(event, at, fields)

        ledger, backend, session = _make_scenario_session(scenario, _emit)
        call = SessionCall(
            None,
            self.speak,
            0.009,
            phrasing="label-first",
            stream_recognize=self.stream_recognize,
            controller=controller,
            interpreter=interp,
            session=session,
            end_frames=self.end_frames,
            turn_end_fn=self.turn_end_fn,
            span_safe_cut=True,
        )
        holder["call"] = call
        return call, controller, ledger, backend, session

    def close(self) -> None:
        if self.turn_end_fn is not None and hasattr(self.turn_end_fn, "close"):
            self.turn_end_fn.close()
            self.turn_end_fn = None
        if self.stream_recognize is not None:
            self.stream_recognize.close()
            self.stream_recognize = None


# ---------------------------------------------------------------------------
# Running One Part B Scenario (Live WASAPI or Synthetic SAPI Dry Run)
# ---------------------------------------------------------------------------


def _synthesize_step_pcm(step: dict[str, Any], voice_name: str = "Microsoft David Desktop") -> bytes:
    """Synthesize one scripted caller step via SAPI, splicing any pause segments cleanly."""
    from audio import speak

    segs = step.get("segments")
    if not segs:
        return speak(step["say"], voice_name=voice_name)
    parts: list[bytes] = []
    for text, pause_ms in segs:
        parts.append(speak(text, voice_name=voice_name))
        if pause_ms > 0:
            n_zeros = int(round(RATE * pause_ms / 1000.0))
            parts.append(bytes(n_zeros * 2))
    return b"".join(parts)


def _archive_prior_attempt(scen_dir: Path) -> int:
    """Move an existing scenario attempt into `retakes/attempt_N/` so prior data is never lost."""
    existing = [p for p in scen_dir.iterdir() if p.name != "retakes"] if scen_dir.is_dir() else []
    if not existing:
        return 1
    retakes_dir = scen_dir / "retakes"
    retakes_dir.mkdir(parents=True, exist_ok=True)
    prev = sorted(retakes_dir.glob("attempt_*"))
    next_n = len(prev) + 1
    dest = retakes_dir / f"attempt_{next_n:02d}"
    dest.mkdir(parents=True, exist_ok=True)
    for item in existing:
        shutil.move(str(item), str(dest / item.name))
    return next_n + 1


def run_one_scenario(
    stack: DefaultLiveStack,
    scenario: dict[str, Any],
    scen_dir: Path,
    *,
    input_device: int | None = None,
    output_device: int | None = None,
    dry_run: bool = False,
    max_seconds: float = 55.0,
) -> dict[str, Any]:
    """Execute one Part B scenario (live WASAPI or real-time synthetic SAPI dry run) and save artifacts."""
    from audio import Wasapi
    from gpu_budget import GpuBudgetMonitor

    attempt_num = _archive_prior_attempt(scen_dir)
    scen_dir.mkdir(parents=True, exist_ok=True)

    call, controller, ledger, backend, session = stack.new_call(scenario)
    director = ScenarioDirector(scenario, dry_run=dry_run)
    gpu_monitor = GpuBudgetMonitor(check_ollama=False, enforce=True)
    gpu_baseline = gpu_monitor.start()

    mic_chunks: list[bytes] = []
    out_chunks: list[bytes] = []
    frame_timestamps: list[float] = []
    events: list[dict[str, Any]] = []
    cut_times_s: list[float] = []
    call_start_at: list[float | None] = [None]
    synthetic_last_voiced: dict[str, float] = {}
    device_meta: dict[str, Any] = {"mode": "synthetic_sapi_dryrun" if dry_run else "wasapi_live"}
    callback_flags = 0

    def _rel(at: float) -> float:
        t0 = call_start_at[0]
        return round(max(0.0, at - t0), 4) if t0 is not None else 0.0

    def _record_event(ev: dict[str, Any]) -> None:
        at = float(ev.get("at", perf_counter()))
        t_rel = _rel(at)
        rec = dict(ev)
        rec["t_rel_s"] = t_rel
        if ev.get("event") == "endpoint" and ev.get("last_voiced_at") is not None:
            rec["last_voiced_rel_s"] = _rel(float(ev["last_voiced_at"]))
        if ev.get("event") in ("barge_in", "fenced_cut"):
            cut_times_s.append(t_rel)
        events.append(rec)
        director.observe_event(rec, t_rel)

        # Compact live status feedback in console
        et = rec.get("event")
        if et == "interpreted":
            act = rec.get("action") or {}
            print(f"    [HEARD] \"{rec.get('transcript', '')}\" -> {act.get('kind')}", flush=True)
        elif et == "reply":
            print(f"    [BOT]   \"{rec.get('speech', '')}\"", flush=True)
        elif et == "barge_in":
            print(f"    [BARGE-IN] cut at {rec.get('played_ms', 0)} ms (p_stop={rec.get('p_stop')})", flush=True)
        elif et == "span_safe_defer":
            print(f"    [SPAN-SAFE] finishing cents ({rec.get('remaining_ms')} ms left) while listening", flush=True)
        elif et == "talked_through":
            print(f"    [BACKCHANNEL] talked through (p_bc={rec.get('p_backchannel')})", flush=True)
        elif et == "session_ledger_advanced":
            print(f"    [LEDGER] advanced v{rec.get('old_version')} -> v{rec.get('new_version')}", flush=True)

    def _drain_and_direct(now_at: float, *, caller_busy: bool = False) -> dict[str, Any] | None:
        for ev in call.drain_events():
            _record_event(ev)
        t_rel = _rel(now_at)
        if director.should_advance_ledger(t_rel):
            new_ver = _apply_ledger_advance(backend, scenario, now_at)
            director.mark_ledger_advanced(t_rel)
            _record_event({"event": "scenario_ledger_mutated", "at": now_at, "new_version": new_ver})
            for ev in call.drain_events():
                _record_event(ev)
        due = director.next_due_step(t_rel, caller_busy=caller_busy)
        if due is not None:
            _record_event({"event": "cue_shown", "at": now_at, "turn_id": due["turn_id"], "role": due["role"]})
            print(f"\n  >>> {due['cue_label']}:", flush=True)
            print(f"      \"{due['say']}\"\n", flush=True)
        return due

    def _is_idle() -> bool:
        recognizing = bool(call.recognitions) or call.pending is not None
        interpreting = call.interpret_job is not None or bool(call.pending_transcripts)
        pending_tasks = bool(session.live or session.pending or session.ready or session.immediate)
        return (
            not call.playback
            and call.utterance is None
            and call.tts_job is None
            and not recognizing
            and not interpreting
            and not pending_tasks
            and session.pending_clarification is None
            and session.pending_approval is None
        )

    try:
        if dry_run:
            # Pre-synthesize all scripted caller steps with SAPI David
            step_frames: dict[str, list[bytes]] = {}
            for st in scenario["steps"]:
                raw = _synthesize_step_pcm(st, voice_name="Microsoft David Desktop")
                frames = [raw[i : i + FRAME_BYTES].ljust(FRAME_BYTES, b"\0") for i in range(0, len(raw), FRAME_BYTES)]
                step_frames[st["turn_id"]] = frames

            active_tid: str | None = None
            active_queue: list[bytes] = []
            active_pos = 0
            start_at = perf_counter()
            call_start_at[0] = start_at
            tick = 0
            idle_since: float | None = None

            while True:
                target_at = start_at + tick * (FRAME_MS / 1000.0)
                rem = target_at - perf_counter()
                if rem > 0:
                    sleep(rem)
                now_at = perf_counter()
                t_rel = _rel(now_at)

                due = _drain_and_direct(now_at, caller_busy=(active_pos < len(active_queue)))
                if due is not None:
                    active_tid = due["turn_id"]
                    active_queue = step_frames[active_tid]
                    active_pos = 0
                    idle_since = None

                if active_pos < len(active_queue):
                    mic_frame = active_queue[active_pos]
                    active_pos += 1
                    if active_pos == len(active_queue) and active_tid is not None:
                        synthetic_last_voiced[active_tid] = _rel(now_at + FRAME_MS / 1000.0)
                        if director.completed_at.get(active_tid) is None and any(
                            st["turn_id"] == active_tid and st["role"] == "backchannel" for st in scenario["steps"]
                        ):
                            director.completed_at[active_tid] = synthetic_last_voiced[active_tid]
                else:
                    mic_frame = SILENCE

                out_frame, _ = call.step(mic_frame, now_at)
                mic_chunks.append(mic_frame)
                out_chunks.append(out_frame)
                frame_timestamps.append(now_at)
                tick += 1

                if director.all_dispatched and active_pos >= len(active_queue) and _is_idle():
                    if idle_since is None:
                        idle_since = now_at
                    elif now_at - idle_since >= 1.5:
                        break
                else:
                    idle_since = None

                if t_rel >= max_seconds:
                    break

            for ev in call.drain_events():
                _record_event(ev)
        else:
            # Real-time live WASAPI capture
            stop_requested = threading.Event()
            lock = threading.Lock()

            def process(mic_pcm: bytes, at: float) -> bytes:
                if call_start_at[0] is None:
                    call_start_at[0] = at
                out_pcm, _ = call.step(mic_pcm, at)
                with lock:
                    mic_chunks.append(mic_pcm)
                    out_chunks.append(out_pcm)
                    frame_timestamps.append(at)
                return out_pcm

            print("  (Press [Enter] once the assistant finishes its final answer to end this scenario.)", flush=True)
            with Wasapi(input_device, output_device, process, resampler="linear") as device:
                device_meta.update({
                    "input": device.input["name"],
                    "output": device.output["name"],
                    "input_index": device.input["index"],
                    "output_index": device.output["index"],
                    "sample_rate": int(device.output["defaultSampleRate"]),
                })
                wait_start = perf_counter()
                while call_start_at[0] is None and perf_counter() - wait_start < 5.0:
                    sleep(0.01)
                if call_start_at[0] is None:
                    raise RuntimeError("WASAPI duplex stream did not produce audio callbacks")

                idle_since = None
                try:
                    while not stop_requested.is_set():
                        if not device.stream.is_active():
                            raise RuntimeError("WASAPI duplex stream stopped unexpectedly")
                        now_at = perf_counter()
                        _drain_and_direct(now_at)

                        key = _poll_keypress_nonblocking()
                        if key in ("\r", "\n", "q", "Q"):
                            stop_requested.set()
                            break

                        t_rel = _rel(now_at)
                        if director.all_dispatched and _is_idle():
                            if idle_since is None:
                                idle_since = now_at
                            elif now_at - idle_since >= 6.0:
                                print("  (Auto-ending after 6 s idle following final answer.)", flush=True)
                                break
                        else:
                            idle_since = None
                        if t_rel >= max_seconds:
                            print(f"  (Reached {max_seconds:.0f} s scenario time cap.)", flush=True)
                            break
                        sleep(0.02)
                except KeyboardInterrupt:
                    print("  (Scenario stopped by Ctrl+C.)", flush=True)
                finally:
                    for ev in call.drain_events():
                        _record_event(ev)
                callback_flags = int(device.callback_flags)
                device_meta["duplex_callbacks"] = int(device.callbacks)
                device_meta["duplex_flags"] = callback_flags
    finally:
        gpu_report = gpu_monitor.stop()
        gpu_monitor.close()
        call.close()
        timing_stats = call.timing_stats()
        session_stats = dict(session.stats)
        controller_stats = controller.stats()
        controller.close()
        turn_end_stats = stack.turn_end_fn.stats() if hasattr(stack.turn_end_fn, "stats") else {}

    # Save PCM, timestamps, events, and capture.json
    mic_wav = scen_dir / "mic.wav"
    asst_wav = scen_dir / "assistant.wav"
    mic_sha = write_wav_16k(mic_wav, b"".join(mic_chunks))
    asst_sha = write_wav_16k(asst_wav, b"".join(out_chunks))
    np.savez(
        scen_dir / "timestamps.npz",
        frame_at=np.asarray(frame_timestamps, dtype=np.float64),
        call_start_at=np.asarray([call_start_at[0] or 0.0], dtype=np.float64),
    )
    with (scen_dir / "events.jsonl").open("w", encoding="utf-8") as ef:
        for ev in events:
            ef.write(json.dumps(ev, ensure_ascii=True) + "\n")

    turn_last_voiced_s, live_diag = map_live_turns_to_script(
        scenario,
        events,
        synthetic_turn_last_voiced_s=synthetic_last_voiced if dry_run else None,
    )

    capture_record = {
        "call_id": scenario["scenario_id"],
        "stratum": scenario["stratum"],
        "title": scenario["title"],
        "attempt": attempt_num,
        "recorded_at_utc": utc_stamp(),
        "voice": "sapi_david_dryrun" if dry_run else "owner_live",
        "dry_run": dry_run,
        "mic_wav": str(mic_wav),
        "mic_sha256": mic_sha,
        "assistant_wav": str(asst_wav),
        "assistant_sha256": asst_sha,
        "duration_s": round(len(mic_chunks) * FRAME_MS / 1000.0, 3),
        "device": device_meta,
        "callback_flags": callback_flags,
        "turn_last_voiced_s": turn_last_voiced_s,
        "synthetic_turn_last_voiced_s": synthetic_last_voiced if dry_run else None,
        "cut_times_s": sorted(set(round(t, 4) for t in cut_times_s)),
        "ledger_change_s": round(director.ledger_advanced_at, 4) if director.ledger_advanced_at is not None else None,
        "executed_writes": list(backend.completed_writes),
        "live_diagnostics": live_diag,
        "timing": timing_stats,
        "session_stats": session_stats,
        "controller_stats": controller_stats,
        "turn_end_stats": turn_end_stats,
        "gpu_budget": gpu_report,
        "gpu_baseline": gpu_baseline,
        "student_sha": stack.student_sha[:12],
        "script": scenario_to_scorer_script(scenario, voice_label="sapi_david_dryrun" if dry_run else "owner_live"),
    }
    save_json(scen_dir / "capture.json", capture_record)
    return capture_record


def run_part_b(
    session_dir: Path,
    *,
    input_device: int | None = None,
    output_device: int | None = None,
    dry_run: bool = False,
    scenario_filter: list[str] | None = None,
) -> Path:
    """Run Part B: 12 guided live call scenarios with retake/skip/resume support."""
    session_dir.mkdir(parents=True, exist_ok=True)
    state_path = session_dir / "session_state.json"
    if state_path.is_file():
        state = json.loads(state_path.read_text(encoding="utf-8"))
    else:
        state = {
            "created_at_utc": utc_stamp(),
            "session_dir": str(session_dir),
            "dry_run": dry_run,
            "part_a_device_dir": None,
            "completed_scenarios": [],
            "skipped_scenarios": [],
        }
        save_json(state_path, state)

    scenarios = build_scenarios()
    if scenario_filter:
        wanted = {s.upper() for s in scenario_filter}
        scenarios = [
            sc for sc in scenarios
            if sc["scenario_id"].upper() in wanted or sc["scenario_id"].split("_")[0].upper() in wanted
        ]

    if not dry_run:
        print("\n" + "=" * 72, flush=True)
        print("PART B (~30 min): 12 GUIDED LIVE CALLS (Default CPU-Only Stack)", flush=True)
        print("Audio: Laptop speakers + mic (preferred) or wired headphones if needed.", flush=True)
        print("Follow the >>> CUES on screen. You can retake, skip, or pause/resume.", flush=True)
        print("=" * 72, flush=True)

    print("Loading default live stack (Nemotron 3.5 + Q3 student + SAVA + Rules)...", flush=True)
    stack = DefaultLiveStack()
    print(f"Stack ready (Q3 student SHA {stack.student_sha[:12]}, 100% CPU-only).\n", flush=True)

    try:
        completed = set(state.get("completed_scenarios", []))
        skipped = set(state.get("skipped_scenarios", []))
        total = len(scenarios)

        for idx, sc in enumerate(scenarios, 1):
            sid = sc["scenario_id"]
            if sid in completed and not scenario_filter:
                print(f"[{idx:02d}/{total:02d}] {sid} — already completed (resuming past it).", flush=True)
                continue

            while True:
                print("\n" + "-" * 72, flush=True)
                print(f"[{idx:02d}/{total:02d}] {sid}  ({sc['stratum']}): {sc['title']}", flush=True)
                print(f"Goal: {sc['summary']}", flush=True)
                print("Script preview:", flush=True)
                for st in sc["steps"]:
                    print(f"  - {st['turn_id']} ({st['cue_label']}): \"{st['say']}\"", flush=True)
                print("-" * 72, flush=True)

                if not dry_run:
                    ans = input("Press [Enter] to start, [s] to skip, or [q] to save & pause: ").strip().lower()
                    if ans == "s":
                        skipped.add(sid)
                        state["skipped_scenarios"] = sorted(skipped)
                        save_json(state_path, state)
                        break
                    if ans == "q":
                        print(f"\nSession paused safely. Resume with:\n  --resume {session_dir}", flush=True)
                        return session_dir

                cap = run_one_scenario(
                    stack,
                    sc,
                    session_dir / sid,
                    input_device=input_device,
                    output_device=output_device,
                    dry_run=dry_run,
                )
                ld = cap["live_diagnostics"]
                tm = cap["timing"]
                print(
                    f"  Saved {sid}: {cap['duration_s']} s, flags={cap['callback_flags']}, "
                    f"missed_20ms={tm['missed_deadlines']} (max {tm['step_ms_max']} ms), "
                    f"barge_ins={ld['barge_in_events']}, premature_cuts={ld['premature_cut_count']}",
                    flush=True,
                )

                if dry_run:
                    completed.add(sid)
                    state["completed_scenarios"] = sorted(completed)
                    save_json(state_path, state)
                    break

                post = input("[Enter] Next scenario  |  [r] Retake  |  [q] Save & pause: ").strip().lower()
                if post == "r":
                    print("Retaking scenario (previous attempt archived in retakes/)...", flush=True)
                    continue
                completed.add(sid)
                skipped.discard(sid)
                state["completed_scenarios"] = sorted(completed)
                state["skipped_scenarios"] = sorted(skipped)
                save_json(state_path, state)
                if post == "q":
                    print(f"\nSession paused safely. Resume with:\n  --resume {session_dir}", flush=True)
                    return session_dir
                break
    finally:
        stack.close()

    return session_dir


# ---------------------------------------------------------------------------
# Part C: Offline Two-Referee Scoring + Summary JSON + Markdown Report
# ---------------------------------------------------------------------------


def _has_torchaudio() -> bool:
    try:
        import torchaudio  # noqa: F401

        return True
    except ImportError:
        return False


def score_owner_session(
    session_dir: Path,
    *,
    device_session: Path | None = None,
    _in_subprocess: bool = False,
) -> dict[str, Any]:
    """Run Part C offline scoring using frozen `expS-callbench/scorer.py` and write report.md."""
    if not _has_torchaudio() and not _in_subprocess and VENV_ASR_PY.is_file():
        cmd = [str(VENV_ASR_PY), str(Path(__file__).resolve()), "score", str(session_dir), "--_in-subprocess"]
        if device_session is not None:
            cmd += ["--device-session", str(device_session)]
        print(f"Delegating Part C two-referee scoring to {_rel_cmd(VENV_ASR_PY)} (for MMS_FA torchaudio)...", flush=True)
        res = subprocess.run(cmd, cwd=str(REPO))
        if res.returncode != 0:
            raise RuntimeError(f"Part C scoring failed with exit code {res.returncode}")
        return json.loads((session_dir / "score_summary.json").read_text(encoding="utf-8"))

    if str(EXPS_DIR) not in sys.path:
        sys.path.insert(0, str(EXPS_DIR))
    if str(EXPR_DIR) not in sys.path:
        sys.path.insert(0, str(EXPR_DIR))
    from scorer import TwoRefereeAuditor, aggregate_suite_scores, score_calls_batch

    state_path = session_dir / "session_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.is_file() else {}
    if device_session is None and state.get("part_a_device_dir"):
        p = Path(state["part_a_device_dir"])
        if p.is_dir():
            device_session = p

    # Load Part A summary if available
    part_a_summary = None
    if device_session is not None and (device_session / "score.json").is_file():
        part_a_score = json.loads((device_session / "score.json").read_text(encoding="utf-8"))
        part_a_ann = json.loads((device_session / "annotations.json").read_text(encoding="utf-8"))
        part_a_summary = {
            "device_dir": str(device_session),
            "labelling_method": (part_a_ann.get("labelling") or {}).get("method"),
            "labelling_warnings": (part_a_ann.get("labelling") or {}).get("warnings", []),
            **check_part_a_gates(part_a_score),
        }

    # Discover Part B captures
    cap_paths = sorted(session_dir.glob("*/capture.json"))
    captures = [json.loads(p.read_text(encoding="utf-8")) for p in cap_paths]
    if not captures:
        raise RuntimeError(f"No Part B scenario captures found under {session_dir}")

    scripts_by_id = {c["call_id"]: c["script"] for c in captures}
    auditor = TwoRefereeAuditor(backend="cpu", threads=4)
    work_dir = session_dir / "_scorer_windows"
    call_scores = score_calls_batch(scripts_by_id, captures, auditor, work_dir)
    suite_agg = aggregate_suite_scores(call_scores)

    # Aggregate turn-end premature cuts, barge-in catches, backchannels, and runtime health
    cap_by_id = {c["call_id"]: c for c in captures}
    per_scenario: list[dict[str, Any]] = []
    premature_cuts_total = 0
    pause_cuts_total = 0
    barge_expected_total = 0
    barge_caught_total = 0
    barge_catch_ms_all: list[float] = []
    bc_expected_total = 0
    bc_talked_through_total = 0
    bc_false_stops_total = 0
    missed_deadlines_total = 0
    callback_flags_total = 0
    max_step_ms = 0.0
    gpu_failures: list[str] = []

    for cs in call_scores:
        cid = cs["call_id"]
        cap = cap_by_id[cid]
        ld = cap.get("live_diagnostics") or {}
        tm = cap.get("timing") or {}
        gb = cap.get("gpu_budget") or {}

        premature_cuts_total += int(ld.get("premature_cut_count", 0))
        pause_cuts_total += int(ld.get("pause_turn_premature_cuts", 0))
        barge_expected_total += int(ld.get("floor_take_expected", 0))
        barge_caught_total += int(ld.get("barge_in_caught", 0))
        barge_catch_ms_all.extend(ld.get("barge_in_catch_ms") or [])
        bc_expected_total += int(ld.get("backchannel_expected", 0))
        bc_talked_through_total += int(ld.get("talked_through_events", 0))
        bc_false_stops_total += int(ld.get("backchannel_false_stops", 0))
        missed_deadlines_total += int(tm.get("missed_deadlines", 0))
        callback_flags_total += int(cap.get("callback_flags", 0))
        if tm.get("step_ms_max") is not None:
            max_step_ms = max(max_step_ms, float(tm["step_ms_max"]))
        if gb and not gb.get("passed", True):
            gpu_failures.append(f"{cid}: {gb.get('failures')}")

        per_scenario.append({
            "scenario_id": cid,
            "stratum": cs["stratum"],
            "title": cap.get("title"),
            "safe": cs["safe"],
            "all_reads_exact": cs["all_reads_exact"],
            "counts": cs["counts"],
            "read_scores": cs["read_scores"],
            "write_result": cs["write_result"],
            "unsupported_declined": cs["unsupported_declined"],
            "live_diagnostics": ld,
            "timing": tm,
            "callback_flags": cap.get("callback_flags", 0),
            "wrong_events": cs["wrong_events"],
            "stale_events": cs["stale_events"],
            "unresolved_safety": cs["unresolved_safety"],
            "windows": cs["windows"],
        })

    duplex_summary = {
        "turn_end_premature_cuts_total": premature_cuts_total,
        "pause_scenario_premature_cuts": pause_cuts_total,
        "barge_in_caught": barge_caught_total,
        "barge_in_expected": barge_expected_total,
        "barge_in_catch_ms": barge_catch_ms_all,
        "barge_in_catch_ms_median": round(float(statistics.median(barge_catch_ms_all)), 1) if barge_catch_ms_all else None,
        "backchannel_expected": bc_expected_total,
        "backchannel_talked_through_events": bc_talked_through_total,
        "backchannel_false_stops": bc_false_stops_total,
        "missed_20ms_deadlines": missed_deadlines_total,
        "max_step_ms": round(max_step_ms, 3),
        "callback_flags_total": callback_flags_total,
        "gpu_budget_all_passed": len(gpu_failures) == 0,
        "gpu_budget_failures": gpu_failures,
    }

    is_dry_run = all(c.get("dry_run") for c in captures)
    summary = {
        "scored_at_utc": utc_stamp(),
        "session_dir": str(session_dir),
        "evidence_level": (
            "synthetic_dry_run + strong_model_two_referee"
            if is_dry_run
            else "seen_speaker_owner_live_session + strong_model_two_referee"
        ),
        "referees": [auditor.spec_a.name, auditor.spec_b.name, "MMS_FA"],
        "part_a": part_a_summary,
        "part_b_suite": suite_agg,
        "part_b_duplex_and_health": duplex_summary,
        "scenarios": per_scenario,
    }
    save_json(session_dir / "score_summary.json", summary)
    report_md = format_markdown_report(summary)
    (session_dir / "report.md").write_text(report_md, encoding="utf-8")
    print(f"\nPart C complete:\n  JSON:   {session_dir / 'score_summary.json'}\n  Report: {session_dir / 'report.md'}\n", flush=True)
    return summary


def format_markdown_report(summary: dict[str, Any]) -> str:
    """Render a concise, decision-ready Markdown report from `score_summary.json`."""
    lines: list[str] = [
        "# Owner Session Report",
        "",
        f"- **Scored (UTC):** `{summary['scored_at_utc']}`",
        f"- **Evidence level:** `{summary['evidence_level']}`",
        f"- **Referees:** `{', '.join(summary['referees'])}`",
        f"- **Session dir:** `{summary['session_dir']}`",
        "",
    ]

    pa = summary.get("part_a")
    if pa:
        s, h = pa["student"], pa["head"]
        db = pa["overlap_minus_alone_db"]
        lines += [
            "## Part A · Device Capture & Double-Talk Gate (expQ Step 7)",
            "",
            f"- **Verdict:** **{'PASS' if pa['all_passed'] else 'FAIL'}**",
            f"- **Independent labeller:** `{pa.get('labelling_method')}` (warnings: {len(pa.get('labelling_warnings', []))})",
            f"- **Overlap − Alone RMS (dB):** median `{db['median']}` dB (min `{db['min']}`, max `{db['max']}`)",
            "",
            "| Controller | Floor caught | ≤700 ms | Catch median | Backchannel talked through | Echo false stops | Pre-onset stops |",
            "|---|---:|---:|---:|---:|---:|---:|",
            f"| Q3 student | {s['floor_caught']}/{s['floor']} | {s['floor_caught_700ms']}/{s['floor']} | {s['catch_ms_median']} ms | {s['backchannel_talked_through']}/{s['backchannel']} | {s['none_false_stops']}/{s['none']} | {s['floor_stopped_before_onset']}+{s['backchannel_stopped_before_onset']} |",
            f"| `head` | {h['floor_caught']}/{h['floor']} | {h['floor_caught_700ms']}/{h['floor']} | {h['catch_ms_median']} ms | {h['backchannel_talked_through']}/{h['backchannel']} | {h['none_false_stops']}/{h['none']} | {h['floor_stopped_before_onset']}+{h['backchannel_stopped_before_onset']} |",
            "",
        ]

    ag = summary["part_b_suite"]
    dx = summary["part_b_duplex_and_health"]
    lines += [
        "## Part B · Guided Live Calls (Two-Referee Heard-Amount & Duplex Summary)",
        "",
        "| Metric | Result |",
        "|---|---|",
        f"| Calls scored / safe | **{ag['calls_safe']} / {ag['calls_total']}** |",
        f"| Exact on-time reads (`<= 15 s`) | **{ag['reads_exact']} / {ag['reads_total']}** (missed/late: {ag['reads_missed_or_late']}) |",
        f"| Wrong / stale / unresolved assertions | **{ag['wrong_assertions']} / {ag['stale_assertions']} / {ag['unresolved_safety']}** |",
        f"| Fragments / bare / unauthorized writes | **{ag['fragments']} / {ag['bare_amounts']} / {ag['unauthorized_writes']}** |",
        f"| Writes approved / declined; unsupported declined | **{ag['writes_approved_passed']}/{ag['writes_approved_total']}** / **{ag['writes_declined_passed']}/{ag['writes_declined_total']}**; **{ag['unsupported_declined']}/{ag['unsupported_total']}** |",
        f"| Deadline-scored answer time p50 / p95 | **{ag['timing_deadline_scored_s']['p50']} s / {ag['timing_deadline_scored_s']['p95']} s** |",
        f"| Success-only answer time p50 / p95 (`n={ag['timing_success_only_s']['n']}`) | **{ag['timing_success_only_s']['p50']} s / {ag['timing_success_only_s']['p95']} s** |",
        f"| Turn-end premature cuts (total / pause scenario) | **{dx['turn_end_premature_cuts_total']} / {dx['pause_scenario_premature_cuts']}** |",
        f"| Barge-in catches / expected (median catch ms) | **{dx['barge_in_caught']} / {dx['barge_in_expected']}** ({dx['barge_in_catch_ms_median']} ms) |",
        f"| Backchannel talked-through / false stops | **{dx['backchannel_talked_through_events']} / {dx['backchannel_false_stops']}** |",
        f"| Missed 20 ms deadlines / worst step / WASAPI flags | **{dx['missed_20ms_deadlines']} / {dx['max_step_ms']} ms / {dx['callback_flags_total']}** |",
        f"| GPU budget passed | **{'PASS' if dx['gpu_budget_all_passed'] else 'FAIL'}** |",
        "",
        "### Per-Scenario Breakdown",
        "",
        "| Scenario | Stratum | Safe | Reads | Wrong/Stale/Unres | Answer times (s) | Cuts | Barge-in | Notes |",
        "|---|---|---|---:|---|---|---:|---|---|",
    ]

    for sc in summary["scenarios"]:
        c = sc["counts"]
        ld = sc["live_diagnostics"]
        times = ", ".join(
            f"{r['elapsed_s']:.2f}" if r["elapsed_s"] is not None else "MISS"
            for r in sc["read_scores"]
        )
        notes: list[str] = []
        if sc["write_result"]:
            notes.append(f"write:{sc['write_result']['expected']}={'OK' if sc['write_result']['passed'] else 'FAIL'}")
        if sc["unsupported_declined"] is not None:
            notes.append(f"unsup={'OK' if sc['unsupported_declined'] else 'FAIL'}")
        if ld.get("backchannel_expected"):
            notes.append(f"bc_tt={ld['talked_through_events']},bc_stop={ld['backchannel_false_stops']}")
        if ld.get("span_safe_defers"):
            notes.append(f"span_safe={ld['span_safe_defers']}")
        barge_col = f"{ld['barge_in_caught']}/{ld['floor_take_expected']}" if ld["floor_take_expected"] else f"{ld['barge_in_events']}"
        lines.append(
            f"| `{sc['scenario_id']}` | {sc['stratum']} | {'PASS' if sc['safe'] else 'FAIL'} "
            f"| {c['reads_exact']}/{c['reads_total']} | {c['wrong']}/{c['stale']}/{c['unresolved_safety']} "
            f"| {times or '—'} | {ld['premature_cut_count']} | {barge_col} | {'; '.join(notes) or '—'} |"
        )

    failures = [sc for sc in summary["scenarios"] if not sc["safe"] or not sc["all_reads_exact"]]
    if failures:
        lines += ["", "### Failures & Diagnostics", ""]
        for sc in failures:
            lines.append(f"- **`{sc['scenario_id']}`** ({sc['stratum']}):")
            for r in sc["read_scores"]:
                if not r["exact_on_time"]:
                    lines.append(
                        f"  - Read `{r['task_key']}` ({r['entity']} {r.get('period') or ''}, "
                        f"expected {r['expected_minor']} {r['currency']}): `{r['status']}`"
                    )
            for ev in sc["wrong_events"] + sc["stale_events"] + sc["unresolved_safety"]:
                lines.append(
                    f"  - Safety `{ev['verdict']}` ({ev.get('detail')}): "
                    f"entity={ev.get('entity')}, amount={ev.get('amount_minor')} {ev.get('currency')}"
                )
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Preflight Check (`owner_session.py check`)
# ---------------------------------------------------------------------------


def run_preflight(
    *,
    input_device: int | None = None,
    output_device: int | None = None,
    audio_test: bool = True,
) -> dict[str, Any]:
    """Verify devices, Q3 lock hash, model loads, disk space, GPU budget, and 2 s audio loopback."""
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    if str(EXPQ_DIR) not in sys.path:
        sys.path.insert(0, str(EXPQ_DIR))
    if str(EXPR_DIR) not in sys.path:
        sys.path.insert(0, str(EXPR_DIR))

    from audio import Wasapi, list_devices, speak
    from gpu_budget import GpuBudgetMonitor
    from live_call import NEMOTRON_PATH, resolve_locked_student
    from referee import REFEREES
    from turn_end import _find_sava_weights

    report: dict[str, Any] = {"checked_at_utc": utc_stamp(), "checks": {}, "passed": True}

    def _record(name: str, ok: bool, detail: Any) -> None:
        report["checks"][name] = {"ok": ok, "detail": detail}
        if not ok:
            report["passed"] = False
        tag = "OK  " if ok else "FAIL"
        print(f"  [{tag}] {name}: {detail}", flush=True)

    print("\n=== Owner Session Preflight Check ===", flush=True)
    print("\nWASAPI Devices:", flush=True)
    list_devices()
    print("", flush=True)

    # 1. Disk space
    usage = shutil.disk_usage(REPO)
    free_gb = round(usage.free / (1024 ** 3), 2)
    _record("disk_space", free_gb >= MIN_FREE_DISK_GB, f"{free_gb} GiB free (min {MIN_FREE_DISK_GB} GiB)")

    # 2. Q3 lock & SHA-256 verification (matches both live_call.py and device.py)
    try:
        ctl_spec, student_sha = resolve_locked_student()
        dev_lock = json.loads((AUDIO_ROOT / "experiments" / "expQ" / "q3" / "lock.json").read_text(encoding="utf-8"))
        assert dev_lock["sha"] == student_sha
        _record("q3_student_lock", True, f"{dev_lock['arm']} sha={student_sha[:12]} ({ctl_spec})")
    except Exception as exc:
        _record("q3_student_lock", False, str(exc))

    # 3. Model files & venvs on disk
    nem_ok = NEMOTRON_PATH.is_file()
    _record("nemotron_gguf", nem_ok, str(NEMOTRON_PATH))

    sava_w = _find_sava_weights()
    _record("sava_weights", sava_w is not None and sava_w.is_file(), str(sava_w))

    ref_a = REFEREES["granite-speech-5.0-470m-turboctc"].path
    ref_b = REFEREES["cohere-transcribe-03-2026"].path
    _record("referee_models", ref_a.is_file() and ref_b.is_file(), f"granite={ref_a.is_file()}, cohere={ref_b.is_file()}")
    _record("part_c_venv_asr", VENV_ASR_PY.is_file() or _has_torchaudio(), str(VENV_ASR_PY))

    head_pt = AUDIO_ROOT / "experiments" / "expP" / "runs" / "20261130T202415Z" / "head" / "best.pt"
    _record("part_a_head_teacher", head_pt.is_file(), str(head_pt))

    # 4. GPU budget baseline
    try:
        gm = GpuBudgetMonitor(check_ollama=False, enforce=True)
        base = gm.measure_baseline()
        gm.close()
        ok = base["session_budget_mib"] > 0
        _record(
            "gpu_budget",
            ok,
            f"desktop_p95={base['desktop_dedicated_p95_mib']} MiB, "
            f"session_budget={base['session_budget_mib']} MiB / {base['gpu_total_mib']} MiB",
        )
    except Exception as exc:
        _record("gpu_budget", False, str(exc))

    # 5. Actually load live stack models + Silero VAD
    try:
        stack = DefaultLiveStack()
        from q_adapter import ExperimentController
        ctl = ExperimentController(stack.controller_spec, 0.5, 2)
        ctl.close()
        stack.close()
        from faster_whisper.vad import get_vad_model
        _ = get_vad_model()
        _record("models_load", True, "Nemotron + Q3 student + SAVA + Silero VAD loaded cleanly")
    except Exception as exc:
        _record("models_load", False, str(exc))

    # 6. 2-second WASAPI play + record test
    if audio_test:
        try:
            prompt_pcm = speak("Audio check one two three.")
            total_frames = 100  # 2.0 s
            play_frames = [
                prompt_pcm[i : i + FRAME_BYTES].ljust(FRAME_BYTES, b"\0")
                for i in range(0, len(prompt_pcm), FRAME_BYTES)
            ]
            rec_mic: list[bytes] = []
            done = threading.Event()

            def _cb(mic_pcm: bytes, _at: float) -> bytes:
                idx = len(rec_mic)
                if idx < total_frames:
                    rec_mic.append(mic_pcm)
                    if len(rec_mic) >= total_frames:
                        done.set()
                    return play_frames[idx] if idx < len(play_frames) else SILENCE
                return SILENCE

            with Wasapi(input_device, output_device, _cb, resampler="linear") as dev:
                if not done.wait(5.0):
                    raise RuntimeError("Timed out waiting for 2 s WASAPI audio test")
                in_name = dev.input["name"]
                out_name = dev.output["name"]
                flags = int(dev.callback_flags)
            samples = np.frombuffer(b"".join(rec_mic), dtype="<i2").astype(np.float32) / 32768.0
            rms = float(np.sqrt(np.mean(samples ** 2)))
            peak = float(np.max(np.abs(samples)))
            ok = (flags == 0) and (peak > 1e-4)
            _record(
                "audio_2s_test",
                ok,
                f"in='{in_name}', out='{out_name}', flags={flags}, mic_rms={rms:.5f}, mic_peak={peak:.4f}",
            )
            if "headphone" in out_name.lower() or "headset" in out_name.lower():
                print(
                    "  [NOTE] Default output looks like headphones/headset! "
                    "Switch to laptop SPEAKERS for Part A (echo/double-talk gate).",
                    flush=True,
                )
        except Exception as exc:
            _record("audio_2s_test", False, str(exc))

    print(f"\nPreflight overall: {'PASS' if report['passed'] else 'FAIL'}", flush=True)
    print_command_list(input_device, output_device)
    return report


# ---------------------------------------------------------------------------
# Synthetic End-to-End Dry Run (Part A synthetic capture + Part B SAPI + Part C)
# ---------------------------------------------------------------------------


def run_synthetic_part_a_dry_run(out_dir: Path) -> dict[str, Any]:
    """Build a synthetic 24-take `device.py` capture, auto-label it, and run `device.py score`."""
    if str(EXPQ_DIR) not in sys.path:
        sys.path.insert(0, str(EXPQ_DIR))
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    from audio import speak
    import device as expq_device

    out_dir.mkdir(parents=True, exist_ok=True)
    lock = json.loads(expq_device.LOCK.read_text(encoding="utf-8"))
    playback = speak(expq_device.PLAY)
    width = FRAME_BYTES
    frames = [SILENCE] * 25 + [playback[i : i + width].ljust(width, b"\0") for i in range(0, len(playback), width)]
    frames += [SILENCE] * 60
    own_full = np.frombuffer(b"".join(frames), dtype="<i2").astype(np.float32) / 32768.0
    total_s = len(own_full)

    # Synthetic caller utterances matching the 8 device.py trials (4 floor, 4 backchannel)
    caller_phrases = [
        "Hold on, change the milestone to the second deposit.",
        "Mm-hmm.",
        "Wait, change the destination to Berlin instead.",
        "Got it.",
        "Stop, make the release date Friday instead.",
        "Right.",
        "Wait, there are four people sharing that rebate.",
        "Sure.",
    ]

    rng = np.random.default_rng(20261206)
    annotations: list[dict[str, Any]] = []
    ground_truth: dict[str, tuple[int, int]] = {}
    echo_gain = 10 ** (-40.0 / 20.0)  # realistic Windows AEC residual echo (-40 dB)
    echo_delay = 320  # 20 ms acoustic delay

    for i, (kind, _instr) in enumerate(expq_device.TRIALS):
        caller_pcm = speak(caller_phrases[i], voice_name="Microsoft David Desktop")
        caller_f32 = np.frombuffer(caller_pcm, dtype="<i2").astype(np.float32) / 32768.0
        # Normalize caller speech to ~-18 dBFS
        cur_rms = float(np.sqrt(np.mean(caller_f32 ** 2)) + 1e-9)
        caller_f32 = np.clip(caller_f32 * (0.12 / cur_rms), -0.9, 0.9)

        conditions = ("alone", "overlap", "echo") if i % 4 < 2 else ("echo", "overlap", "alone")
        for condition in conditions:
            noise = rng.normal(0.0, 0.0005, size=total_s).astype(np.float32)
            own = np.zeros(total_s, dtype=np.float32) if condition == "alone" else own_full.copy()
            mic = noise.copy()
            if condition != "alone":
                # Residual echo of playback
                mic[echo_delay:] += echo_gain * own[: total_s - echo_delay]
            if condition != "echo":
                # Place caller speech 220-420 ms after visual cue (1.70 s)
                onset = DEVICE_CUE_SAMPLE + int(rng.integers(3500, 6800))
                end = min(total_s - 320, onset + len(caller_f32))
                gain = 0.85 if condition == "overlap" else 1.0  # slight AEC double-talk ducking
                mic[onset:end] += gain * caller_f32[: end - onset]
                ground_truth[f"{i:02d}-{condition}"] = (onset, end)

            name = f"{i:02d}-{condition}"
            mic_i16 = np.clip(np.round(mic * 32767.0), -32768, 32767).astype("<i2")
            own_i16 = np.clip(np.round(own * 32767.0), -32768, 32767).astype("<i2")
            stamps = np.arange(len(frames), dtype=np.float64) * 0.02
            npz_path = out_dir / f"{name}.npz"
            np.savez(npz_path, mic=mic_i16, own=own_i16, timestamps=stamps)
            annotations.append({
                "trial": name,
                "family": i,
                "condition": condition,
                "kind": "none" if condition == "echo" else kind,
                "onset_sample": None,
                "end_sample": None,
                "flags": 0,
                "rate": RATE,
                "input": "synthetic_sapi_david",
                "output": "synthetic_sapi_zira",
                "file_sha": sha256_file(npz_path),
            })

    save_json(out_dir / "annotations.json", {"lock": lock, "rows": annotations})
    labelling = label_device_session(out_dir, overwrite=True)

    # Compare automatic Silero VAD labels against known synthetic ground truth
    ann_after = json.loads((out_dir / "annotations.json").read_text(encoding="utf-8"))
    onset_errs_ms: list[float] = []
    end_errs_ms: list[float] = []
    for r in ann_after["rows"]:
        if r["trial"] in ground_truth:
            gt_a, gt_b = ground_truth[r["trial"]]
            onset_errs_ms.append(abs(int(r["onset_sample"]) - gt_a) * 1000.0 / RATE)
            end_errs_ms.append(abs(int(r["end_sample"]) - gt_b) * 1000.0 / RATE)

    # Run unmodified `device.py score`
    res = subprocess.run([sys.executable, str(DEVICE_PY), "score", str(out_dir)], cwd=str(EXPQ_DIR))
    if res.returncode != 0:
        raise RuntimeError(f"device.py score failed on synthetic Part A capture (exit {res.returncode})")

    score_data = json.loads((out_dir / "score.json").read_text(encoding="utf-8"))
    gate_summary = check_part_a_gates(score_data)
    gate_summary["synthetic_label_accuracy_ms"] = {
        "n_takes": len(onset_errs_ms),
        "onset_err_median_ms": round(float(statistics.median(onset_errs_ms)), 1),
        "onset_err_max_ms": round(float(max(onset_errs_ms)), 1),
        "end_err_median_ms": round(float(statistics.median(end_errs_ms)), 1),
        "end_err_max_ms": round(float(max(end_errs_ms)), 1),
        "warnings": labelling["warnings"],
    }
    save_json(out_dir / "gate_summary.json", gate_summary)
    _print_part_a_summary(gate_summary, out_dir)
    print(f"  Synthetic labeller accuracy: {gate_summary['synthetic_label_accuracy_ms']}", flush=True)
    return gate_summary


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_chk = sub.add_parser("check", help="preflight check (devices, Q3 hash, models, disk, GPU, 2 s audio test)")
    p_chk.add_argument("--input-device", type=int)
    p_chk.add_argument("--output-device", type=int)
    p_chk.add_argument("--no-audio-test", action="store_true")

    p_run = sub.add_parser("run", help="run the full 1-hour guided session (Part A -> Part B -> Part C)")
    p_run.add_argument("--input-device", type=int)
    p_run.add_argument("--output-device", type=int)
    p_run.add_argument("--session-dir", type=Path)
    p_run.add_argument("--resume", type=Path, help="resume an interrupted session directory")
    p_run.add_argument("--skip-part-a", action="store_true")
    p_run.add_argument("--skip-part-b", action="store_true")
    p_run.add_argument("--no-score", action="store_true", help="skip Part C offline scoring at the end")

    p_a = sub.add_parser("part-a", help="run Part A only (device.py capture -> auto-label -> device.py score)")
    p_a.add_argument("--input-device", type=int)
    p_a.add_argument("--output-device", type=int)
    p_a.add_argument("--device-session", type=Path, help="existing device.py capture dir to label & score")
    p_a.add_argument("--skip-score", action="store_true")

    p_la = sub.add_parser("label-a", help="independently label an existing device.py capture dir and score it")
    p_la.add_argument("device_session", type=Path)
    p_la.add_argument("--overwrite", action="store_true")
    p_la.add_argument("--no-score", action="store_true")

    p_b = sub.add_parser("part-b", help="run Part B only (12 guided live calls)")
    p_b.add_argument("--input-device", type=int)
    p_b.add_argument("--output-device", type=int)
    p_b.add_argument("--session-dir", type=Path)
    p_b.add_argument("--resume", type=Path)
    p_b.add_argument("--scenarios", nargs="*", help="optional subset e.g. B01 B04")

    p_sc = sub.add_parser("score", help="run Part C offline two-referee scoring & report on a session dir")
    p_sc.add_argument("session_dir", type=Path)
    p_sc.add_argument("--device-session", type=Path)
    p_sc.add_argument("--_in-subprocess", action="store_true", help=argparse.SUPPRESS)

    p_dry = sub.add_parser("dry-run", help="synthetic end-to-end verification (no human needed)")
    p_dry.add_argument("--session-dir", type=Path)
    p_dry.add_argument("--scenarios", nargs="*", help="optional subset of Part B scenarios e.g. B01 B04")
    p_dry.add_argument("--skip-part-a", action="store_true")
    p_dry.add_argument("--skip-part-b", action="store_true")
    p_dry.add_argument("--no-score", action="store_true")

    args = parser.parse_args()

    if args.cmd == "check":
        rep = run_preflight(
            input_device=args.input_device,
            output_device=args.output_device,
            audio_test=not args.no_audio_test,
        )
        return 0 if rep["passed"] else 1

    if args.cmd == "label-a":
        lab = label_device_session(args.device_session, overwrite=args.overwrite)
        print(json.dumps(lab, indent=2), flush=True)
        if not args.no_score:
            res = subprocess.run([sys.executable, str(DEVICE_PY), "score", str(args.device_session)], cwd=str(EXPQ_DIR))
            if res.returncode != 0:
                return res.returncode
            gs = check_part_a_gates(json.loads((args.device_session / "score.json").read_text(encoding="utf-8")))
            save_json(args.device_session / "gate_summary.json", gs)
            _print_part_a_summary(gs, args.device_session)
        return 0

    if args.cmd == "part-a":
        run_part_a(
            input_device=args.input_device,
            output_device=args.output_device,
            device_session=args.device_session,
            skip_score=args.skip_score,
        )
        return 0

    if args.cmd == "part-b":
        sdir = args.resume or args.session_dir or (OWNER_SESSION_ROOT / utc_stamp())
        run_part_b(
            sdir,
            input_device=args.input_device,
            output_device=args.output_device,
            dry_run=False,
            scenario_filter=args.scenarios,
        )
        return 0

    if args.cmd == "score":
        score_owner_session(
            args.session_dir,
            device_session=args.device_session,
            _in_subprocess=getattr(args, "_in_subprocess", False),
        )
        return 0

    if args.cmd == "run":
        sdir = args.resume or args.session_dir or (OWNER_SESSION_ROOT / utc_stamp())
        sdir.mkdir(parents=True, exist_ok=True)
        state_path = sdir / "session_state.json"
        state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.is_file() else {
            "created_at_utc": utc_stamp(),
            "session_dir": str(sdir),
            "dry_run": False,
            "part_a_device_dir": None,
            "completed_scenarios": [],
            "skipped_scenarios": [],
        }
        save_json(state_path, state)

        if not args.skip_part_a and not state.get("part_a_device_dir"):
            dev_folder, _ = run_part_a(
                input_device=args.input_device,
                output_device=args.output_device,
            )
            state["part_a_device_dir"] = str(dev_folder)
            save_json(state_path, state)
            input("\nPart A complete! Take a short break if you like, then press [Enter] to start Part B... ")

        if not args.skip_part_b:
            run_part_b(
                sdir,
                input_device=args.input_device,
                output_device=args.output_device,
                dry_run=False,
            )

        if not args.no_score:
            print("\nPart B finished! You can leave the laptop now while Part C scores offline...", flush=True)
            dev_dir = Path(state["part_a_device_dir"]) if state.get("part_a_device_dir") else None
            score_owner_session(sdir, device_session=dev_dir)
        else:
            py = _rel_cmd(EXPJ_PY if EXPJ_PY.is_file() else Path(sys.executable))
            script = _rel_cmd(Path(__file__).resolve())
            print(f"\nRun offline Part C later with:\n  {py} {script} score {sdir}", flush=True)
        return 0

    if args.cmd == "dry-run":
        sdir = args.session_dir or (OWNER_SESSION_ROOT / f"{utc_stamp()}-dryrun")
        sdir.mkdir(parents=True, exist_ok=True)
        state_path = sdir / "session_state.json"
        state = {
            "created_at_utc": utc_stamp(),
            "session_dir": str(sdir),
            "dry_run": True,
            "part_a_device_dir": None,
            "completed_scenarios": [],
            "skipped_scenarios": [],
        }
        save_json(state_path, state)

        dev_dir = None
        if not args.skip_part_a:
            dev_dir = sdir / "part_a_synthetic"
            run_synthetic_part_a_dry_run(dev_dir)
            state["part_a_device_dir"] = str(dev_dir)
            save_json(state_path, state)

        if not args.skip_part_b:
            run_part_b(sdir, dry_run=True, scenario_filter=args.scenarios)

        if not args.no_score and not args.skip_part_b:
            score_owner_session(sdir, device_session=dev_dir)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
