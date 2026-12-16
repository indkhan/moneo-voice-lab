"""Isolated subprocess worker for expU neural TTS synthesis & telemetry.

Runs one TTS engine configuration in a clean process so RSS, GPU VRAM (must be
0 MiB), streaming TTFA, RTF, and barge-in stop latency are measured with zero
cross-model interference.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import threading
from time import perf_counter
import wave

import numpy as np
import psutil

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from neural_tts import RATE_OUT, make_neural_tts  # noqa: E402


def _pct(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    s = sorted(xs)
    if q == 50.0:
        m = len(s) // 2
        return round(float(s[m] if len(s) % 2 else (s[m - 1] + s[m]) / 2.0), 1)
    idx = max(0, min(len(s) - 1, math.ceil(q / 100.0 * len(s)) - 1))
    return round(float(s[idx]), 1)


def _write_wav_16k(path: Path, pcm_bytes: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(RATE_OUT)
        wf.writeframes(pcm_bytes)


def _query_gpu_vram(pid: int) -> dict[str, object]:
    """Query global GPU used MiB and this PID's compute-app GPU MiB via nvidia-smi."""
    out: dict[str, object] = {"gpu_total_used_mib": None, "pid_gpu_mib": 0}
    try:
        r1 = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=False,
        )
        if r1.returncode == 0 and r1.stdout.strip():
            out["gpu_total_used_mib"] = int(r1.stdout.strip().splitlines()[0].strip())
        r2 = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=False,
        )
        if r2.returncode == 0:
            pid_mib = 0
            for line in r2.stdout.splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) == 2 and parts[0].isdigit() and int(parts[0]) == pid:
                    if parts[1].isdigit():
                        pid_mib += int(parts[1])
            out["pid_gpu_mib"] = pid_mib
    except Exception:
        pass
    return out


def _proc_mem_mb(proc: psutil.Process) -> dict[str, float]:
    mi = proc.memory_info()
    rss_mb = round(mi.rss / (1024 * 1024), 1)
    peak_mb = round(getattr(mi, "peak_wset", mi.rss) / (1024 * 1024), 1)
    return {"rss_mb": rss_mb, "peak_rss_mb": peak_mb}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    pid = os.getpid()
    proc = psutil.Process(pid)

    mem_before = _proc_mem_mb(proc)
    gpu_before = _query_gpu_vram(pid)

    engine_name = cfg["engine"]
    kwargs = dict(cfg.get("kwargs", {}))
    t_load0 = perf_counter()
    engine = make_neural_tts(engine_name, **kwargs)
    load_ms = round((perf_counter() - t_load0) * 1000.0, 1)

    mem_loaded = _proc_mem_mb(proc)
    gpu_loaded = _query_gpu_vram(pid)

    wav_dir = Path(cfg["wav_dir"])
    wav_dir.mkdir(parents=True, exist_ok=True)

    items_out: list[dict[str, object]] = []
    ttfas: list[float] = []
    tots: list[float] = []
    rtfs: list[float] = []
    durs: list[float] = []

    jobs = cfg["jobs"]
    for idx, job in enumerate(jobs, 1):
        jid = job["id"]
        text = job["text"]
        pcm, ttfa_ms, tot_ms = engine.timed_stream(text)
        dur_ms = round(len(pcm) / 2.0 / RATE_OUT * 1000.0, 1)
        rtf = round(tot_ms / max(1.0, dur_ms), 4)
        wav_path = wav_dir / f"{jid}.wav"
        _write_wav_16k(wav_path, pcm)
        spoken = (
            engine.last_verbalized.spoken_text
            if getattr(engine, "verbalize", False) and getattr(engine, "last_verbalized", None)
            else text
        )
        ttfas.append(ttfa_ms)
        tots.append(tot_ms)
        rtfs.append(rtf)
        durs.append(dur_ms)
        items_out.append({
            "id": jid,
            "raw_text": text,
            "spoken_text": spoken,
            "wav_path": str(wav_path),
            "ttfa_ms": ttfa_ms,
            "tot_synth_ms": tot_ms,
            "audio_dur_ms": dur_ms,
            "rtf": rtf,
            "bytes": len(pcm),
        })
        if idx % 10 == 0 or idx == len(jobs):
            print(f"  [{cfg['arm_id']}] {idx}/{len(jobs)} last TTFA={ttfa_ms}ms RTF={rtf}", flush=True)

    # Barge-in stop cleanliness benchmark (if requested)
    barge_in_summary: dict[str, object] | None = None
    barge_texts = cfg.get("barge_in_texts", [])
    if barge_texts:
        leaked_total = 0
        stop_ms_list: list[float] = []
        target_frames_list = [3, 5, 8, 12]
        for b_idx, b_text in enumerate(barge_texts):
            target_k = target_frames_list[b_idx % len(target_frames_list)]
            stop_ev = threading.Event()
            seen = 0
            t_stop_set = None
            for _frame in engine.stream(b_text, stop_event=stop_ev, frame_ms=20):
                seen += 1
                if seen == target_k:
                    t_stop_set = perf_counter()
                    stop_ev.set()
            t_exit = perf_counter()
            if t_stop_set is not None:
                stop_ms_list.append(round((t_exit - t_stop_set) * 1000.0, 2))
                if seen > target_k:
                    leaked_total += (seen - target_k)
        barge_in_summary = {
            "trials": len(barge_texts),
            "leaked_frames_after_stop": leaked_total,
            "teardown_ms_p50": _pct(stop_ms_list, 50),
            "teardown_ms_p95": _pct(stop_ms_list, 95),
            "teardown_ms_max": round(max(stop_ms_list), 2) if stop_ms_list else None,
        }

    mem_after = _proc_mem_mb(proc)
    gpu_after = _query_gpu_vram(pid)
    engine.close()

    report = {
        "arm_id": cfg["arm_id"],
        "engine": engine_name,
        "kwargs": kwargs,
        "load_ms": load_ms,
        "memory": {
            "before": mem_before,
            "after_load": mem_loaded,
            "after_run": mem_after,
            "peak_rss_mb": mem_after["peak_rss_mb"],
        },
        "gpu": {
            "before": gpu_before,
            "after_load": gpu_loaded,
            "after_run": gpu_after,
            "pid_gpu_mib_max": max(
                int(gpu_before.get("pid_gpu_mib") or 0),
                int(gpu_loaded.get("pid_gpu_mib") or 0),
                int(gpu_after.get("pid_gpu_mib") or 0),
            ),
        },
        "latency_summary": {
            "count": len(items_out),
            "ttfa_ms_p50": _pct(ttfas, 50),
            "ttfa_ms_p95": _pct(ttfas, 95),
            "tot_synth_ms_p50": _pct(tots, 50),
            "tot_synth_ms_p95": _pct(tots, 95),
            "audio_dur_ms_p50": _pct(durs, 50),
            "rtf_p50": _pct(rtfs, 50),
            "rtf_p95": _pct(rtfs, 95),
            "rtf_mean": round(sum(rtfs) / max(1, len(rtfs)), 4),
        },
        "barge_in": barge_in_summary,
        "items": items_out,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
