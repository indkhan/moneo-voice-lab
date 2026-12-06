"""Isolated per-engine TTS synthesis worker for CallBench v0 fixture generation.

Invoked by `generate_fixtures.py` under the appropriate Python environment:
  - sapi:   expJ-live-call/.venv (pywin32)
  - phonon: uv run --python 3.11 --with ptts==0.7.1 --with huggingface_hub --with scipy --with numpy
  - pocket: uv run --python 3.11 --with pocket-tts --with scipy --with numpy
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from audio_utils import (  # noqa: E402
    RATE,
    concat_with_pauses,
    last_voiced_sample_index,
    normalize_speech,
    resample_to_16k,
    write_wav_16k,
)


def synth_sapi(jobs: list[dict]) -> dict[str, dict]:
    import pythoncom
    from win32com.client import Dispatch

    pythoncom.CoInitialize()
    out: dict[str, dict] = {}
    try:
        voice = Dispatch("SAPI.SpVoice")
        voices_cache = {}
        for job in jobs:
            vname = job["voice_id"]
            if vname not in voices_cache:
                voices_cache[vname] = voice.GetVoices(f"Name={vname}").Item(0)
            voice.Voice = voices_cache[vname]
            seg_pcms: list[tuple[np.ndarray, int]] = []
            for seg in job["segments"]:
                stream = Dispatch("SAPI.SpMemoryStream")
                fmt = Dispatch("SAPI.SpAudioFormat")
                fmt.Type = 18  # SAFT16kHz16BitMono
                stream.Format = fmt
                voice.AllowAudioOutputFormatChangesOnNextSet = False
                voice.AudioOutputStream = stream
                voice.Speak(seg["text"])
                raw = np.frombuffer(bytes(stream.GetData()), dtype="<i2").astype(np.float32) / 32768.0
                pcm_i16 = normalize_speech(raw)
                seg_pcms.append((pcm_i16, int(seg.get("pause_after_ms", 0))))
            full_i16 = concat_with_pauses(seg_pcms)
            wav_path = Path(job["out_wav"])
            digest = write_wav_16k(wav_path, full_i16)
            raw_bytes = full_i16.tobytes()
            out[job["job_id"]] = {
                "wav": str(wav_path),
                "sha256": digest,
                "samples": int(len(full_i16)),
                "duration_s": round(len(full_i16) / RATE, 4),
                "last_voiced_s": round(last_voiced_sample_index(raw_bytes) / RATE, 4),
            }
    finally:
        pythoncom.CoUninitialize()
    return out


def synth_phonon(jobs: list[dict]) -> dict[str, dict]:
    from huggingface_hub import snapshot_download
    import ptts

    cat_dir = snapshot_download(
        "gradium/phonon-voices",
        revision="da6c9ec0d47be8df5c87c730a3aa97187f3229c3",
        local_files_only=True,
    )
    tts = ptts.TTS(lang="en")
    tts.add_voice_catalog(str(Path(cat_dir) / "voices.jsonl"))
    out: dict[str, dict] = {}
    for job in jobs:
        vname = job["voice_id"]
        seed_base = int(job["seed"])
        seg_pcms: list[tuple[np.ndarray, int]] = []
        for sidx, seg in enumerate(job["segments"]):
            chunks = []
            with tts.stream(seg["text"], voice=vname, seed=seed_base + sidx) as audio:
                for chunk in audio:
                    chunks.append(np.asarray(chunk, dtype=np.float32).reshape(-1))
            wav_24k = np.concatenate(chunks)
            wav_16k = resample_to_16k(wav_24k, 24_000)
            pcm_i16 = normalize_speech(wav_16k)
            seg_pcms.append((pcm_i16, int(seg.get("pause_after_ms", 0))))
        full_i16 = concat_with_pauses(seg_pcms)
        wav_path = Path(job["out_wav"])
        digest = write_wav_16k(wav_path, full_i16)
        raw_bytes = full_i16.tobytes()
        out[job["job_id"]] = {
            "wav": str(wav_path),
            "sha256": digest,
            "samples": int(len(full_i16)),
            "duration_s": round(len(full_i16) / RATE, 4),
            "last_voiced_s": round(last_voiced_sample_index(raw_bytes) / RATE, 4),
        }
    return out


def synth_pocket(jobs: list[dict]) -> dict[str, dict]:
    import torch
    from pocket_tts import TTSModel

    model = TTSModel.load_model(language="english")
    sr = int(model.sample_rate)
    states: dict[str, object] = {}
    out: dict[str, dict] = {}
    for idx, job in enumerate(jobs, 1):
        vname = job["voice_id"]
        if vname not in states:
            states[vname] = model.get_state_for_audio_prompt(vname)
        st = states[vname]
        seed_base = int(job["seed"])
        seg_pcms: list[tuple[np.ndarray, int]] = []
        for sidx, seg in enumerate(job["segments"]):
            torch.manual_seed(seed_base + sidx)
            chunks = [c.detach().cpu().numpy().reshape(-1) for c in model.generate_audio_stream(st, seg["text"])]
            wav_orig = np.concatenate(chunks).astype(np.float32)
            wav_16k = resample_to_16k(wav_orig, sr)
            pcm_i16 = normalize_speech(wav_16k)
            seg_pcms.append((pcm_i16, int(seg.get("pause_after_ms", 0))))
        full_i16 = concat_with_pauses(seg_pcms)
        wav_path = Path(job["out_wav"])
        digest = write_wav_16k(wav_path, full_i16)
        raw_bytes = full_i16.tobytes()
        out[job["job_id"]] = {
            "wav": str(wav_path),
            "sha256": digest,
            "samples": int(len(full_i16)),
            "duration_s": round(len(full_i16) / RATE, 4),
            "last_voiced_s": round(last_voiced_sample_index(raw_bytes) / RATE, 4),
        }
        if idx % 20 == 0 or idx == len(jobs):
            print(f"[pocket] synthesized {idx}/{len(jobs)} clips", flush=True)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=("sapi", "phonon", "pocket"), required=True)
    parser.add_argument("--jobs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    jobs = json.loads(args.jobs.read_text(encoding="utf-8"))
    if args.engine == "sapi":
        result = synth_sapi(jobs)
    elif args.engine == "phonon":
        result = synth_phonon(jobs)
    else:
        result = synth_pocket(jobs)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
