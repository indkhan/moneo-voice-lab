"""Plan item 6: Turn-end benchmark on 40 within-request pauses + 40 real boundaries.

Builds 80 real-audio timelines from:
  - 20 + 20 real human clips from `audio/exports/strong-model-dev.jsonl` (accepted dev rows)
  - 20 + 20 synthetic multi-voice dev turns from `audio/experiments/expS/dev/`
    (including exact S07 600 ms / 850 ms pause controls across sapi_david, phonon_hadley,
    phonon_miles, pocket_alba; sealed split is NEVER read).

Compares on identical 20 ms frame streams with live streaming Nemotron 3.5 partials:
  1. 360 ms energy silence (incumbent fast control)
  2. 700 ms energy silence (slow control / fallback base)
  3. Inworld SAVA (51 MB streaming neural turn-end detector on CPU, reference & silence-gated)
  4. Logit-read yes/no judge (Ollama qwen3:1.7b, logprobs=True, num_predict=1) on timestamped
     Nemotron partials (with GpuBudgetMonitor)
  5. Hybrid / partial-aware check (SAVA prosodic P(turn) + timestamped Nemotron partial cue, CPU)

Gate (PLAN item 6):
  - <= 2/40 premature cuts on within-request pauses
  - <= 2/40 merges on real boundaries
  - p95 endpoint latency within 250 ms of the faster fixed control (360 ms energy)
  - Within per-session GPU budget with no shared-memory spill
  Else: ship 700 ms + a "go on" backchannel.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.request import ProxyHandler, Request, build_opener

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
EXPS_DIR = HERE.parent / "expS-callbench"
EXPM_SITE = REPO / "audio" / "experiments" / "expM" / "venv" / "Lib" / "site-packages"
OUT_DIR = REPO / "audio" / "experiments" / "expJ" / "turn-end-dev"
DEV_JSONL = REPO / "audio" / "exports" / "strong-model-dev.jsonl"
DEV_CALLS = REPO / "audio" / "experiments" / "expS" / "dev" / "calls"
NEMOTRON_PATH = REPO / "audio" / "moneo-voice-tests" / "models" / "nemotron-3.5-asr-streaming-0.6b" / "nemotron-3.5-asr-streaming-0.6b-Q8_0.gguf"
SAVA_WEIGHTS = Path.home() / ".cache" / "huggingface" / "hub" / "models--inworld--sava" / "snapshots" / "1beae7c1dd0df6b0f92030644fc905eb087dc6a0" / "sava.safetensors"

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(EXPS_DIR))
if EXPM_SITE.is_dir():
    sys.path.append(str(EXPM_SITE))

from aligner import MMSForcedAligner  # noqa: E402
from audio_utils import FRAME_MS, FRAME_SAMPLES, RATE, read_wav_16k, write_wav_16k  # noqa: E402
from call import START_FRAMES, voiced  # noqa: E402
from gpu_budget import GpuBudgetMonitor  # noqa: E402

VAD_THRESHOLD = 0.009
PAUSE_DURATIONS_MS = [400, 500, 600, 700, 800, 850, 950]
BOUNDARY_GAPS_MS = [400, 500, 600, 700, 850, 1000]
BACKSTOP_MS = 1400

# Mid-clause split cues (never split at sentence end)
INCOMPLETE_END_WORDS = {
    "on", "at", "in", "for", "to", "from", "of", "the", "a", "an", "my", "your",
    "did", "do", "does", "is", "was", "were", "are", "spend", "spent", "paid", "pay",
    "transfer", "send", "move", "check", "show", "tell", "about", "and", "or", "but",
    "make", "change", "update", "much", "many", "euros", "dollars", "euro", "dollar",
    "how", "what", "where", "which", "when", "with", "into", "bought", "log", "add",
    "record", "just", "one", "two", "three", "four", "five", "six", "seven", "eight",
    "nine", "ten", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty",
    "ninety", "hundred", "thousand", "this", "last", "that",
}


def pct(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    s = sorted(xs)
    if q == 50.0:
        m = len(s) // 2
        return round(float(s[m] if len(s) % 2 else (s[m - 1] + s[m]) / 2.0), 1)
    idx = max(0, min(len(s) - 1, math.ceil(q / 100.0 * len(s)) - 1))
    return round(float(s[idx]), 1)


def _clean_words(text: str) -> list[str]:
    return re.findall(r"[a-z]+", text.lower())


def _read_i16(path: Path) -> np.ndarray:
    return np.frombuffer(read_wav_16k(path), dtype="<i2").copy()


def _trim_silence(pcm: np.ndarray, thr: int = 128) -> np.ndarray:
    nz = np.flatnonzero(np.abs(pcm.astype(np.int32)) >= thr)
    if nz.size == 0:
        return pcm
    return pcm[int(nz[0]) : int(nz[-1]) + 1]


def _fade_edges(seg: np.ndarray, fade_n: int = 80) -> np.ndarray:
    out = seg.astype(np.float32).copy()
    k = min(fade_n, len(out) // 4)
    if k > 1:
        ramp = np.linspace(0.0, 1.0, k, dtype=np.float32)
        out[:k] *= ramp
        out[-k:] *= ramp[::-1]
    return np.clip(np.round(out), -32768, 32767).astype("<i2")


def _choose_split_idx(words: list[str]) -> int | None:
    """Pick an interior mid-clause word index (inclusive prefix end) to insert a hesitation pause."""
    if len(words) < 4:
        return None
    # Prefer interior incomplete cue word between 25% and 75% of utterance
    lo = max(1, len(words) // 4)
    hi = min(len(words) - 2, (3 * len(words)) // 4)
    for i in range(lo, hi + 1):
        if words[i] in INCOMPLETE_END_WORDS:
            return i
    return (lo + hi) // 2


def build_benchmark(out_dir: Path) -> list[dict[str, Any]]:
    """Build or load the 80-clip (40 pause + 40 boundary) dev turn-end benchmark."""
    manifest_path = out_dir / "manifest.json"
    if manifest_path.is_file():
        return json.loads(manifest_path.read_text(encoding="utf-8"))["items"]

    out_dir.mkdir(parents=True, exist_ok=True)
    wav_dir = out_dir / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)

    aligner = MMSForcedAligner()

    # 1. Load accepted strong-model-dev.jsonl clips (real human speech)
    dev_rows = [
        json.loads(line)
        for line in DEV_JSONL.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    human_clips: list[dict[str, Any]] = []
    for r in dev_rows:
        if r.get("status") != "accepted" or not r.get("text"):
            continue
        p = REPO / "audio" / "moneo-voice-tests" / r["audio"]
        if not p.is_file():
            p = REPO / "audio" / r["audio"]
        if not p.is_file():
            continue
        words = _clean_words(r["text"])
        if len(words) < 3 or len(words) > 28:
            continue
        pcm = _trim_silence(_read_i16(p))
        if len(pcm) < int(0.6 * RATE) or len(pcm) > int(14.0 * RATE):
            continue
        human_clips.append({
            "src_id": r["id"],
            "source": "strong_model_dev_human",
            "voice": r.get("speaker", "spk-01"),
            "text": r["text"],
            "words": words,
            "pcm": pcm,
        })
    print(f"Eligible strong-model-dev human clips: {len(human_clips)}", flush=True)

    # 2. Load CallBench v0 dev turns (4 voices: sapi_david, phonon_hadley, phonon_miles, pocket_alba)
    synth_turns: list[dict[str, Any]] = []
    s07_turns: list[dict[str, Any]] = []
    for cdir in sorted(DEV_CALLS.iterdir()):
        if not cdir.is_dir():
            continue
        script = json.loads((cdir / "script.json").read_text(encoding="utf-8"))
        for t in script["turns"]:
            if t["kind"] == "backchannel":
                continue
            pcm = _trim_silence(_read_i16(cdir / t["wav"]))
            words = _clean_words(t["full_text"])
            rec = {
                "src_id": f"{script['call_id']}_{t['turn_id']}",
                "source": "callbench_dev_synth",
                "voice": script["voice"],
                "stratum": script["stratum"],
                "text": t["full_text"],
                "words": words,
                "pcm": pcm,
                "segments": t["segments"],
            }
            if script["stratum"] == "S07":
                s07_turns.append(rec)
            elif len(words) >= 4:
                synth_turns.append(rec)
    print(f"Eligible CallBench dev turns: {len(synth_turns)} (+ {len(s07_turns)} S07)", flush=True)

    # Short continuation / next-turn audio stub (voice-matched where possible)
    next_turn_stub = synth_turns[0]["pcm"][: int(0.8 * RATE)]

    items: list[dict[str, Any]] = []
    lead_sil = np.zeros(int(0.20 * RATE), dtype="<i2")
    tail_sil = np.zeros(int(1.60 * RATE), dtype="<i2")

    # ---- Build 40 PAUSE items (20 human + 20 CallBench dev incl. 2 S07) ----
    # 20 human within-request pauses
    human_for_pause = [c for c in human_clips if _choose_split_idx(c["words"]) is not None]
    for idx in range(20):
        clip = human_for_pause[idx % len(human_for_pause)]
        words = clip["words"]
        # Pick slightly varied split indices if reusing a clip
        split_i = _choose_split_idx(words)
        if idx >= len(human_for_pause) and split_i is not None and split_i + 1 < len(words) - 1:
            split_i += 1
        aligned = aligner.align(clip["pcm"].tobytes(), words)
        if aligned and split_i is not None and split_i < len(aligned):
            cut_samp = int(round(aligned[split_i].end_s * RATE))
            prefix_text = " ".join(words[: split_i + 1])
        else:
            cut_samp = len(clip["pcm"]) // 2
            prefix_text = " ".join(words[: len(words) // 2])
        cut_samp = max(int(0.35 * RATE), min(len(clip["pcm"]) - int(0.35 * RATE), cut_samp))
        pause_ms = PAUSE_DURATIONS_MS[idx % len(PAUSE_DURATIONS_MS)]
        p1 = _fade_edges(clip["pcm"][:cut_samp])
        p2 = _fade_edges(clip["pcm"][cut_samp:])
        gap = np.zeros(int(round(pause_ms / 1000.0 * RATE)), dtype="<i2")
        full = np.concatenate([lead_sil, p1, gap, p2, tail_sil])
        item_id = f"P_H_{idx+1:02d}"
        wp = wav_dir / f"{item_id}.wav"
        write_wav_16k(wp, full)
        items.append({
            "id": item_id,
            "label": "pause",
            "source": clip["source"],
            "src_id": clip["src_id"],
            "voice": clip["voice"],
            "full_text": clip["text"],
            "prefix_text": prefix_text,
            "pause_ms": pause_ms,
            "pause_start_s": round((len(lead_sil) + len(p1)) / RATE, 4),
            "resume_s": round((len(lead_sil) + len(p1) + len(gap)) / RATE, 4),
            "wav": str(wp),
        })

    # 20 CallBench dev within-request pauses (2 exact S07 + 18 aligned splits across 4 voices)
    for idx, rec in enumerate(s07_turns):
        seg0_pause = int(rec["segments"][0].get("pause_after_ms", 600))
        # Measure exact pause start & resume via RMS energy on the S07 wav
        pcm = rec["pcm"]
        n_fr = len(pcm) // FRAME_SAMPLES
        active = [voiced(pcm[k * FRAME_SAMPLES : (k + 1) * FRAME_SAMPLES].tobytes(), VAD_THRESHOLD) for k in range(n_fr)]
        # Find longest interior quiet run
        best_run = (0, 0)
        cur = None
        for k, a in enumerate(active):
            if not a:
                if cur is None:
                    cur = k
            else:
                if cur is not None and (k - cur) > (best_run[1] - best_run[0]):
                    best_run = (cur, k)
                cur = None
        full = np.concatenate([lead_sil, pcm, tail_sil])
        item_id = f"P_S_{idx+1:02d}"
        wp = wav_dir / f"{item_id}.wav"
        write_wav_16k(wp, full)
        items.append({
            "id": item_id,
            "label": "pause",
            "source": "callbench_dev_s07",
            "src_id": rec["src_id"],
            "voice": rec["voice"],
            "full_text": rec["text"],
            "prefix_text": rec["segments"][0]["text"],
            "pause_ms": seg0_pause,
            "pause_start_s": round(len(lead_sil) / RATE + best_run[0] * FRAME_MS / 1000.0, 4),
            "resume_s": round(len(lead_sil) / RATE + best_run[1] * FRAME_MS / 1000.0, 4),
            "wav": str(wp),
        })

    # 18 more CallBench dev splits balanced across voices
    by_voice: dict[str, list[dict]] = {}
    for rec in synth_turns:
        if _choose_split_idx(rec["words"]) is not None:
            by_voice.setdefault(rec["voice"], []).append(rec)
    voices_ord = sorted(by_voice.keys())
    picked_synth: list[dict] = []
    v_idx = 0
    while len(picked_synth) < 18:
        v = voices_ord[v_idx % len(voices_ord)]
        cand_list = by_voice[v]
        pos = v_idx // len(voices_ord)
        if pos < len(cand_list):
            picked_synth.append(cand_list[pos])
        v_idx += 1

    for idx, rec in enumerate(picked_synth):
        words = rec["words"]
        split_i = _choose_split_idx(words)
        aligned = aligner.align(rec["pcm"].tobytes(), words)
        if aligned and split_i is not None and split_i < len(aligned):
            cut_samp = int(round(aligned[split_i].end_s * RATE))
            prefix_text = " ".join(words[: split_i + 1])
        else:
            cut_samp = len(rec["pcm"]) // 2
            prefix_text = " ".join(words[: len(words) // 2])
        cut_samp = max(int(0.35 * RATE), min(len(rec["pcm"]) - int(0.35 * RATE), cut_samp))
        pause_ms = PAUSE_DURATIONS_MS[(idx + 2) % len(PAUSE_DURATIONS_MS)]
        p1 = _fade_edges(rec["pcm"][:cut_samp])
        p2 = _fade_edges(rec["pcm"][cut_samp:])
        gap = np.zeros(int(round(pause_ms / 1000.0 * RATE)), dtype="<i2")
        full = np.concatenate([lead_sil, p1, gap, p2, tail_sil])
        item_id = f"P_S_{idx+3:02d}"
        wp = wav_dir / f"{item_id}.wav"
        write_wav_16k(wp, full)
        items.append({
            "id": item_id,
            "label": "pause",
            "source": rec["source"],
            "src_id": rec["src_id"],
            "voice": rec["voice"],
            "full_text": rec["text"],
            "prefix_text": prefix_text,
            "pause_ms": pause_ms,
            "pause_start_s": round((len(lead_sil) + len(p1)) / RATE, 4),
            "resume_s": round((len(lead_sil) + len(p1) + len(gap)) / RATE, 4),
            "wav": str(wp),
        })

    # ---- Build 40 BOUNDARY items (20 human + 20 CallBench dev) ----
    for idx in range(20):
        clip = human_clips[idx % len(human_clips)]
        nxt = human_clips[(idx + 7) % len(human_clips)]["pcm"][: int(0.8 * RATE)]
        gap_ms = BOUNDARY_GAPS_MS[idx % len(BOUNDARY_GAPS_MS)]
        p1 = _fade_edges(clip["pcm"])
        gap = np.zeros(int(round(gap_ms / 1000.0 * RATE)), dtype="<i2")
        full = np.concatenate([lead_sil, p1, gap, _fade_edges(nxt), tail_sil])
        item_id = f"B_H_{idx+1:02d}"
        wp = wav_dir / f"{item_id}.wav"
        write_wav_16k(wp, full)
        items.append({
            "id": item_id,
            "label": "boundary",
            "source": clip["source"],
            "src_id": clip["src_id"],
            "voice": clip["voice"],
            "full_text": clip["text"],
            "prefix_text": clip["text"],
            "gap_ms": gap_ms,
            "boundary_s": round((len(lead_sil) + len(p1)) / RATE, 4),
            "next_turn_s": round((len(lead_sil) + len(p1) + len(gap)) / RATE, 4),
            "wav": str(wp),
        })

    # 20 CallBench dev real boundaries across all 4 voices
    picked_b: list[dict] = []
    v_idx = 0
    all_by_voice: dict[str, list[dict]] = {}
    for rec in synth_turns:
        all_by_voice.setdefault(rec["voice"], []).append(rec)
    b_voices = sorted(all_by_voice.keys())
    while len(picked_b) < 20:
        v = b_voices[v_idx % len(b_voices)]
        cands = all_by_voice[v]
        pos = (v_idx // len(b_voices)) % len(cands)
        picked_b.append(cands[pos])
        v_idx += 1

    for idx, rec in enumerate(picked_b):
        gap_ms = BOUNDARY_GAPS_MS[idx % len(BOUNDARY_GAPS_MS)]
        p1 = _fade_edges(rec["pcm"])
        gap = np.zeros(int(round(gap_ms / 1000.0 * RATE)), dtype="<i2")
        full = np.concatenate([lead_sil, p1, gap, _fade_edges(next_turn_stub), tail_sil])
        item_id = f"B_S_{idx+1:02d}"
        wp = wav_dir / f"{item_id}.wav"
        write_wav_16k(wp, full)
        items.append({
            "id": item_id,
            "label": "boundary",
            "source": rec["source"],
            "src_id": rec["src_id"],
            "voice": rec["voice"],
            "full_text": rec["text"],
            "prefix_text": rec["text"],
            "gap_ms": gap_ms,
            "boundary_s": round((len(lead_sil) + len(p1)) / RATE, 4),
            "next_turn_s": round((len(lead_sil) + len(p1) + len(gap)) / RATE, 4),
            "wav": str(wp),
        })

    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_pause": sum(1 for x in items if x["label"] == "pause"),
        "n_boundary": sum(1 for x in items if x["label"] == "boundary"),
        "items": items,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Built benchmark: {manifest['n_pause']} pauses + {manifest['n_boundary']} boundaries -> {manifest_path}", flush=True)
    return items


def extract_traces(items: list[dict[str, Any]], out_dir: Path) -> dict[str, dict[str, Any]]:
    """Run real streaming Nemotron 3.5 (CPU 4 thr) and SAVA (CPU) once per clip and cache traces."""
    trace_path = out_dir / "traces.json"
    if trace_path.is_file():
        return json.loads(trace_path.read_text(encoding="utf-8"))

    import torch
    import transcribe_cpp as tc
    from inworld import sava

    torch.set_num_threads(2)
    nem = tc.Model(str(NEMOTRON_PATH), backend="cpu")
    sava_model = sava.load(str(SAVA_WEIGHTS))

    traces: dict[str, dict[str, Any]] = {}
    sava_step_ms_all: list[float] = []
    nem_chunk_ms_all: list[float] = []

    try:
        for idx, it in enumerate(items, 1):
            pcm = _read_i16(Path(it["wav"]))
            n_frames = len(pcm) // FRAME_SAMPLES
            # Only need to simulate up to event_end + 1.5s
            event_t = it["resume_s"] if it["label"] == "pause" else it["next_turn_s"]
            max_frames = min(n_frames, int(round((event_t + 0.6) * 1000 / FRAME_MS)))

            # Energy VAD per 20 ms frame
            vad = [
                bool(voiced(pcm[k * FRAME_SAMPLES : (k + 1) * FRAME_SAMPLES].tobytes(), VAD_THRESHOLD))
                for k in range(max_frames)
            ]

            # Streaming SAVA (40 ms = 640 samples per step)
            sess = sava.Session(sava_model)
            sava_speech: list[float] = []
            sava_turn: list[float] = []
            for k in range(0, max_frames, 2):
                chunk = pcm[k * FRAME_SAMPLES : min(max_frames, k + 2) * FRAME_SAMPLES].astype(np.float32) / 32768.0
                if len(chunk) < 640:
                    chunk = np.pad(chunk, (0, 640 - len(chunk)))
                t0 = time.perf_counter()
                fr = sess.push(chunk)
                dt = (time.perf_counter() - t0) * 1000.0
                sava_step_ms_all.append(dt)
                sp = float(fr.speech[-1]) if len(fr.speech) else (sava_speech[-1] if sava_speech else 0.0)
                tp = float(fr.turn[-1]) if len(fr.turn) else (sava_turn[-1] if sava_turn else 0.0)
                sava_speech.extend([round(sp, 4), round(sp, 4)])
                sava_turn.extend([round(tp, 4), round(tp, 4)])
            sava_speech = sava_speech[:max_frames]
            sava_turn = sava_turn[:max_frames]

            # Streaming Nemotron partials (160 ms = 8 x 20ms frames)
            partials: list[str] = [""] * max_frames
            with nem.session(n_threads=4) as ns:
                with ns.stream(language=None) as st:
                    cur_txt = ""
                    for k in range(0, max_frames, 8):
                        chunk = pcm[k * FRAME_SAMPLES : min(max_frames, k + 8) * FRAME_SAMPLES].astype(np.float32) / 32768.0
                        t0 = time.perf_counter()
                        st.feed(chunk)
                        cur_txt = st.text().full.strip()
                        nem_chunk_ms_all.append((time.perf_counter() - t0) * 1000.0)
                        for j in range(k, min(max_frames, k + 8)):
                            partials[j] = cur_txt

            traces[it["id"]] = {
                "n_frames": max_frames,
                "vad": vad,
                "sava_speech": sava_speech,
                "sava_turn": sava_turn,
                "partials": partials,
            }
            if idx % 20 == 0 or idx == len(items):
                print(
                    f"[traces] {idx}/{len(items)} | SAVA 40ms step p50={pct(sava_step_ms_all,50)}ms p95={pct(sava_step_ms_all,95)}ms "
                    f"| Nemotron 160ms chunk p50={pct(nem_chunk_ms_all,50)}ms p95={pct(nem_chunk_ms_all,95)}ms",
                    flush=True,
                )
    finally:
        nem.close()

    meta_traces = {
        "_timing": {
            "sava_40ms_step_ms_p50": pct(sava_step_ms_all, 50),
            "sava_40ms_step_ms_p95": pct(sava_step_ms_all, 95),
            "nemotron_160ms_chunk_ms_p50": pct(nem_chunk_ms_all, 50),
            "nemotron_160ms_chunk_ms_p95": pct(nem_chunk_ms_all, 95),
        },
        "clips": traces,
    }
    trace_path.write_text(json.dumps(meta_traces), encoding="utf-8")
    return meta_traces


class QwenLogitJudge:
    """Single-token logit-read yes/no judge via Ollama logprobs=True on timestamped Nemotron partials."""

    SYSTEM = (
        "You judge whether a voice caller in a personal finance call has FINISHED their request or PAUSED mid-sentence. "
        "Given the live partial speech-to-text transcript (no trailing punctuation) and silence duration, "
        "answer ONLY 'yes' if the utterance is a complete request, question, correction, or reply, "
        "or 'no' if it stops mid-phrase, ends on a preposition/conjunction/number/unfinished slot, or clearly continues."
    )
    FEWSHOT = [
        {"role": "user", "content": "Partial: how much did i spend on | silence_ms: 320"},
        {"role": "assistant", "content": "no"},
        {"role": "user", "content": "Partial: how much did i spend on groceries in november | silence_ms: 320"},
        {"role": "assistant", "content": "yes"},
        {"role": "user", "content": "Partial: transfer fifty euros from checking | silence_ms: 320"},
        {"role": "assistant", "content": "no"},
        {"role": "user", "content": "Partial: check my savings balance | silence_ms: 320"},
        {"role": "assistant", "content": "yes"},
        {"role": "user", "content": "Partial: i spent five euros at | silence_ms: 320"},
        {"role": "assistant", "content": "no"},
        {"role": "user", "content": "Partial: yesterday i spent nine euros at starbucks for coffee | silence_ms: 320"},
        {"role": "assistant", "content": "yes"},
    ]

    def __init__(self, model: str = "qwen3:1.7b"):
        self.model = model
        self.opener = build_opener(ProxyHandler({}))
        self.cache: dict[tuple[str, int], tuple[float, float]] = {}
        self.latencies_ms: list[float] = []

    def warm_up(self) -> None:
        self.score("check my checking balance", 320)
        self.latencies_ms.clear()

    def score(self, partial: str, quiet_ms: int) -> tuple[float, float]:
        norm = re.sub(r"[.,?!]+", "", partial).strip().lower()
        norm = re.sub(r"\s+", " ", norm)
        key = (norm, quiet_ms)
        if key in self.cache:
            return self.cache[key]
        if not norm:
            return 0.0, 0.0
        msgs = [{"role": "system", "content": self.SYSTEM}] + self.FEWSHOT + [
            {"role": "user", "content": f"Partial: {norm} | silence_ms: {quiet_ms}"}
        ]
        payload = {
            "model": self.model,
            "stream": False,
            "think": False,
            "logprobs": True,
            "top_logprobs": 12,
            "keep_alive": "5m",
            "options": {"temperature": 0, "seed": 42, "num_ctx": 768, "num_predict": 1},
            "messages": msgs,
        }
        t0 = time.perf_counter()
        req = Request("http://127.0.0.1:11434/api/chat", json.dumps(payload).encode("utf-8"), {"Content-Type": "application/json"})
        with self.opener.open(req, timeout=30) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        wall_ms = (time.perf_counter() - t0) * 1000.0
        self.latencies_ms.append(wall_ms)

        p_yes_mass = 0.0
        p_no_mass = 0.0
        lps = body.get("logprobs") or []
        if lps and isinstance(lps[0], dict):
            for entry in lps[0].get("top_logprobs") or []:
                tok = entry.get("token", "").strip().lower()
                prob = math.exp(float(entry.get("logprob", -30.0)))
                if tok == "yes":
                    p_yes_mass += prob
                elif tok == "no":
                    p_no_mass += prob
        if p_yes_mass + p_no_mass > 0:
            p_yes = p_yes_mass / (p_yes_mass + p_no_mass)
        else:
            raw = body.get("message", {}).get("content", "").strip().lower()
            p_yes = 1.0 if raw.startswith("yes") else 0.0
        self.cache[key] = (p_yes, wall_ms)
        return p_yes, wall_ms

    def unload(self) -> None:
        try:
            req = Request(
                "http://127.0.0.1:11434/api/chat",
                json.dumps({"model": self.model, "messages": [], "keep_alive": 0}).encode("utf-8"),
                {"Content-Type": "application/json"},
            )
            self.opener.open(req, timeout=15).read()
        except Exception:
            pass


def partial_looks_incomplete(partial: str) -> bool:
    """Fast lexical check on Nemotron partial: trailing function/preposition/number word."""
    words = _clean_words(partial)
    if not words:
        return True
    if words[-1] in INCOMPLETE_END_WORDS:
        return True
    # Single-word fragment (except short valid answers like "yes"/"no"/"groceries"/"checking")
    if len(words) == 1 and words[0] not in {
        "yes", "no", "confirm", "cancel", "groceries", "transport", "dining",
        "utilities", "subscriptions", "checking", "savings", "october", "november",
        "september", "thanks", "hello", "hi",
    }:
        return True
    return False


def simulate_arm(
    name: str,
    items: list[dict[str, Any]],
    traces: dict[str, dict[str, Any]],
    decide_fn,
) -> dict[str, Any]:
    """Run a turn-end detector causally over all 80 clips (20 ms ticks)."""
    premature_cuts = 0
    merges = 0
    latencies_ms: list[float] = []
    pause_failures: list[dict[str, Any]] = []
    boundary_failures: list[dict[str, Any]] = []
    by_source = {
        "human_pause_cuts": 0, "synth_pause_cuts": 0,
        "human_boundary_merges": 0, "synth_boundary_merges": 0,
    }

    for it in items:
        tr = traces[it["id"]]
        vad = tr["vad"]
        sava_turn = tr["sava_turn"]
        sava_speech = tr["sava_speech"]
        partials = tr["partials"]
        n = tr["n_frames"]

        # Simulate Call.listen() turn start (START_FRAMES=3 voiced frames)
        in_utt = False
        streak = 0
        quiet = 0
        last_voiced_k = -1
        onset_k = -1
        state: dict[str, Any] = {}

        if it["label"] == "pause":
            # Window of interest: the inserted pause [pause_start_s, resume_s]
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
                ended, compute_ms = decide_fn(
                    k=k, onset_k=onset_k, last_voiced_k=last_voiced_k, quiet=quiet,
                    sava_turn=sava_turn[k], sava_speech=sava_speech[k],
                    partial=partials[k], state=state,
                )
                if ended and k >= p_start_k - 2:
                    cut_at = (k, quiet * FRAME_MS, compute_ms, partials[k], sava_turn[k])
                    break
            if cut_at is not None:
                premature_cuts += 1
                if it["source"] == "strong_model_dev_human":
                    by_source["human_pause_cuts"] += 1
                else:
                    by_source["synth_pause_cuts"] += 1
                pause_failures.append({
                    "id": it["id"], "pause_ms": it["pause_ms"],
                    "cut_quiet_ms": cut_at[1], "partial": cut_at[3], "sava_turn": cut_at[4],
                    "prefix": it["prefix_text"],
                })
        else:
            # Boundary: must endpoint AFTER boundary_s (last voiced) and BEFORE next_turn_s (+2 frames for onset)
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
                # Only count end decisions that happen once we reach the true boundary silence
                # (if a detector cuts mid-utterance way before boundary_s, that's an early split, not a boundary hit)
                ended, compute_ms = decide_fn(
                    k=k, onset_k=onset_k, last_voiced_k=last_voiced_k, quiet=quiet,
                    sava_turn=sava_turn[k], sava_speech=sava_speech[k],
                    partial=partials[k], state=state,
                )
                if ended and k >= b_k - 5:
                    lat_ms = max(0.0, (k - last_voiced_k) * FRAME_MS + compute_ms)
                    fired = (k, lat_ms, compute_ms, partials[k], sava_turn[k])
                    break
            if fired is None:
                merges += 1
                if it["source"] == "strong_model_dev_human":
                    by_source["human_boundary_merges"] += 1
                else:
                    by_source["synth_boundary_merges"] += 1
                boundary_failures.append({
                    "id": it["id"], "gap_ms": it["gap_ms"],
                    "partial_at_end": partials[min(n - 1, nxt_k - 1)],
                    "sava_turn_max": round(max(sava_turn[max(0, b_k - 2) : min(n, nxt_k)]), 4),
                    "text": it["full_text"],
                })
            else:
                latencies_ms.append(fired[1])

    return {
        "arm": name,
        "premature_cuts": premature_cuts,
        "premature_denom": 40,
        "merges": merges,
        "merges_denom": 40,
        "latency_ms_p50": pct(latencies_ms, 50),
        "latency_ms_p95": pct(latencies_ms, 95),
        "latency_ms_max": round(max(latencies_ms), 1) if latencies_ms else None,
        "by_source": by_source,
        "sample_pause_failures": pause_failures[:6],
        "sample_boundary_failures": boundary_failures[:6],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-lm", action="store_true")
    args = parser.parse_args()

    items = build_benchmark(OUT_DIR)
    tr_bundle = extract_traces(items, OUT_DIR)
    traces = tr_bundle["clips"]
    timing = tr_bundle["_timing"]

    results: list[dict[str, Any]] = []

    # 1. Fixed 360 ms energy (incumbent)
    r360 = simulate_arm("energy_360ms", items, traces, lambda **kw: (kw["quiet"] >= 18, 0.0))
    results.append(r360)

    # 2. Fixed 700 ms energy (slow control)
    r700 = simulate_arm("energy_700ms", items, traces, lambda **kw: (kw["quiet"] >= 35, 0.0))
    results.append(r700)

    # 3. SAVA reference policy (sava.Policy: speech < 0.5 and turn >= 0.9, or 1.6s quiet)
    def sava_ref(**kw):
        q_ms = kw["quiet"] * FRAME_MS
        if q_ms >= 1600:
            return True, 4.0
        if kw["sava_speech"] < 0.5 and kw["sava_turn"] >= 0.90 and q_ms >= 120:
            return True, 4.0
        return False, 0.0

    results.append(simulate_arm("sava_ref_0.90", items, traces, sava_ref))

    # 3b. SAVA silence-gated sweep (quiet >= 260 ms, P(turn) >= tau, backstop 1400 ms)
    for tau in (0.45, 0.55, 0.65, 0.80, 0.90):
        def make_sava_gated(t=tau):
            def fn(**kw):
                q_ms = kw["quiet"] * FRAME_MS
                if q_ms >= BACKSTOP_MS:
                    return True, 4.0
                if q_ms >= 260 and kw["sava_turn"] >= t:
                    return True, 4.0
                return False, 0.0
            return fn
        results.append(simulate_arm(f"sava_gated_{tau:.2f}", items, traces, make_sava_gated()))

    # 4. SAVA + Nemotron partial hybrid (CPU-only: 0 MiB GPU!)
    # Only veto SAVA when the partial ends on a hard dangling preposition/auxiliary AND quiet < 750ms
    HARD_INCOMPLETE = {
        "i", "you", "we", "they", "he", "she",
        "on", "at", "in", "for", "to", "from", "of", "the", "a", "an", "my", "your",
        "did", "do", "does", "is", "are", "was", "were", "have", "has", "can", "could", "would", "should",
        "spend", "spent", "paid", "pay", "transfer", "send", "move", "check", "show", "tell",
        "and", "or", "but", "about", "with", "into", "how", "what", "where", "which", "when", "much",
    }
    for tau in (0.45, 0.55, 0.65):
        def make_sava_lex(t=tau):
            def fn(**kw):
                q_ms = kw["quiet"] * FRAME_MS
                if q_ms >= BACKSTOP_MS:
                    return True, 4.0
                if q_ms >= 260 and kw["sava_turn"] >= t:
                    pwords = _clean_words(kw["partial"])
                    hard_dangling = bool(pwords) and (pwords[-1] in HARD_INCOMPLETE)
                    if not hard_dangling or q_ms >= 750:
                        return True, 4.0
                return False, 0.0
            return fn
        results.append(simulate_arm(f"sava_partial_cpu_{tau:.2f}", items, traces, make_sava_lex()))

    # 5. Logit-read yes/no judge (qwen3:1.7b, GPU via Ollama logprobs=True)
    gpu_report = None
    if not args.skip_lm:
        gmon = GpuBudgetMonitor(check_ollama=True, enforce=False)
        gmon.start()
        judge = QwenLogitJudge("qwen3:1.7b")
        judge.warm_up()
        gmon.mark_warmed()
        try:
            # Query once per unique (clip, quiet==320ms) and cache so threshold sweep is instant & exact!
            for tau in (0.50, 0.70, 0.85, 0.92):
                def make_logit_fn(t=tau):
                    def fn(**kw):
                        q_ms = kw["quiet"] * FRAME_MS
                        if q_ms >= BACKSTOP_MS:
                            return True, 0.0
                        if q_ms == 320:
                            p_yes, wall_ms = judge.score(kw["partial"], 320)
                            kw["state"]["p_yes_320"] = p_yes
                            if p_yes >= t:
                                return True, wall_ms
                        return False, 0.0
                    return fn
                results.append(simulate_arm(f"qwen3_1.7b_logit_{tau:.2f}", items, traces, make_logit_fn()))

            # 6. SAVA + Qwen3 logit gray-zone fusion (CPU SAVA handles confident cases; GPU logit checks gray zone)
            for tau_hi, tau_lo in ((0.65, 0.25), (0.55, 0.25)):
                def make_fusion_fn(hi=tau_hi, lo=tau_lo):
                    def fn(**kw):
                        q_ms = kw["quiet"] * FRAME_MS
                        if q_ms >= BACKSTOP_MS:
                            return True, 0.0
                        if q_ms >= 260 and kw["sava_turn"] >= hi:
                            return True, 4.0
                        if q_ms == 320 and kw["sava_turn"] >= lo:
                            p_yes, wall_ms = judge.score(kw["partial"], 320)
                            if p_yes >= 0.70:
                                return True, wall_ms
                        return False, 0.0
                    return fn
                results.append(simulate_arm(f"sava_logit_gz_{tau_hi:.2f}", items, traces, make_fusion_fn()))
        finally:
            gpu_report = gmon.stop()
            gmon.close()
            judge.unload()
            lm_lat = {
                "calls": len(judge.latencies_ms),
                "p50_ms": pct(judge.latencies_ms, 50),
                "p95_ms": pct(judge.latencies_ms, 95),
            }
    else:
        lm_lat = None

    # Check PLAN item 6 gate against faster fixed control (360 ms energy)
    fast_p95 = r360["latency_ms_p95"] or 360.0
    p95_ceiling = round(fast_p95 + 250.0, 1)
    for r in results:
        r["gate_premature"] = r["premature_cuts"] <= 2
        r["gate_merges"] = r["merges"] <= 2
        r["gate_p95"] = (r["latency_ms_p95"] is not None) and (r["latency_ms_p95"] <= p95_ceiling)
        r["passes_all_gates"] = r["gate_premature"] and r["gate_merges"] and r["gate_p95"]

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_pause": 40,
        "n_boundary": 40,
        "faster_control_p95_ms": fast_p95,
        "p95_gate_ceiling_ms": p95_ceiling,
        "streaming_timing": timing,
        "lm_logit_latency": lm_lat,
        "gpu_budget": gpu_report,
        "results": results,
    }
    (OUT_DIR / "results.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(f"\n=== TURN-END BENCHMARK (40 pauses + 40 boundaries; p95 ceiling <= {p95_ceiling} ms) ===")
    print(f"{'Arm':<26} {'PremCuts':>9} {'Merges':>8} {'p50 ms':>8} {'p95 ms':>8} {'Gate':>6}")
    for r in results:
        print(
            f"{r['arm']:<26} {r['premature_cuts']:>4}/40   {r['merges']:>3}/40  "
            f"{str(r['latency_ms_p50']):>8} {str(r['latency_ms_p95']):>8} "
            f"{'PASS' if r['passes_all_gates'] else 'FAIL':>6}"
        )
    if lm_lat:
        print("LM logit latency:", lm_lat)
    if gpu_report:
        print("GPU budget:", {k: gpu_report.get(k) for k in ("desktop_dedicated_p95_mib", "session_budget_mib", "peak_dedicated_mib", "peak_shared_mib", "post_warmup_shared_growth_mib", "ollama_vram_max_mib", "ollama_offloaded_max_mib", "passed", "failures")})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
