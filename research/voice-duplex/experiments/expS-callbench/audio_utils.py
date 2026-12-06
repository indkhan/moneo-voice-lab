"""Shared PCM/WAV utilities, hashing, and RMS normalization for CallBench v0."""

from __future__ import annotations

import hashlib
import io
import wave
from pathlib import Path
from typing import Iterable

import numpy as np
from scipy.signal import resample_poly

RATE = 16_000
FRAME_MS = 20
FRAME_SAMPLES = RATE * FRAME_MS // 1_000  # 320 samples
FRAME_BYTES = FRAME_SAMPLES * 2           # 640 bytes (int16 LE mono)
SILENCE_FRAME = bytes(FRAME_BYTES)

TARGET_VOICED_RMS = 0.10   # -20 dBFS on active speech frames
VOICED_GATE_RMS = 0.005    # frame RMS threshold to select voiced frames for normalization
PEAK_LIMIT = 0.95          # soft ceiling against int16 clipping


def trim_silence(samples_i16: np.ndarray, threshold: int = 128) -> np.ndarray:
    """Trim leading and trailing digital silence from int16 mono PCM."""
    if samples_i16.size == 0:
        return samples_i16
    active = np.flatnonzero(np.abs(samples_i16.astype(np.int32)) >= threshold)
    if active.size == 0:
        raise RuntimeError("Synthesized audio contains only silence")
    return samples_i16[int(active[0]) : int(active[-1]) + 1]


def resample_to_16k(samples_f32: np.ndarray, orig_sr: int) -> np.ndarray:
    """Polyphase FIR resample from orig_sr to 16 kHz float32 mono."""
    x = np.asarray(samples_f32, dtype=np.float32).reshape(-1)
    if orig_sr == RATE:
        return x
    from math import gcd
    g = gcd(RATE, orig_sr)
    return resample_poly(x, RATE // g, orig_sr // g).astype(np.float32)


def normalize_speech(samples_f32: np.ndarray, target_rms: float = TARGET_VOICED_RMS) -> np.ndarray:
    """Trim silence, RMS-normalize voiced frames to target_rms, peak-limit, return int16."""
    x = np.asarray(samples_f32, dtype=np.float32).reshape(-1)
    peak_raw = float(np.max(np.abs(x))) if x.size else 0.0
    if peak_raw < 1e-4:
        raise RuntimeError("Synthesized audio is silent")
    # Trim edges using relative threshold 0.004 of peak or 1/256
    edge_thr = min(0.004, peak_raw * 0.05)
    active = np.flatnonzero(np.abs(x) >= edge_thr)
    if active.size == 0:
        raise RuntimeError("Synthesized audio has no active samples")
    x = x[int(active[0]) : int(active[-1]) + 1]

    # Measure RMS over active 20 ms blocks
    n_blocks = len(x) // FRAME_SAMPLES
    if n_blocks > 0:
        blocks = x[: n_blocks * FRAME_SAMPLES].reshape(n_blocks, FRAME_SAMPLES)
        rms_per_block = np.sqrt(np.mean(blocks ** 2, axis=1))
        voiced = rms_per_block[rms_per_block >= VOICED_GATE_RMS]
        ref_rms = float(np.sqrt(np.mean(voiced ** 2))) if voiced.size else float(np.sqrt(np.mean(x ** 2)))
    else:
        ref_rms = float(np.sqrt(np.mean(x ** 2)))

    if ref_rms > 1e-6:
        gain = target_rms / ref_rms
        x = x * gain
    peak = float(np.max(np.abs(x)))
    if peak > PEAK_LIMIT:
        x = x * (PEAK_LIMIT / peak)
    return np.clip(np.round(x * 32767.0), -32768, 32767).astype("<i2")


def concat_with_pauses(segments_i16: list[tuple[np.ndarray, int]]) -> np.ndarray:
    """Concatenate (pcm_i16, pause_after_ms) pairs into one int16 mono 16 kHz waveform."""
    parts: list[np.ndarray] = []
    for pcm, pause_ms in segments_i16:
        parts.append(pcm.astype("<i2", copy=False))
        if pause_ms > 0:
            n_zeros = int(round(RATE * pause_ms / 1_000))
            parts.append(np.zeros(n_zeros, dtype="<i2"))
    return np.concatenate(parts) if parts else np.zeros(0, dtype="<i2")


def write_wav_16k(path: Path, samples_i16: np.ndarray) -> str:
    """Write 16 kHz mono int16 WAV and return its SHA-256 hex digest."""
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(RATE)
        wav.writeframes(samples_i16.astype("<i2", copy=False).tobytes())
    raw = buf.getvalue()
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def read_wav_16k(path: Path) -> bytes:
    """Read a 16 kHz mono int16 WAV file and return raw PCM bytes."""
    with wave.open(str(path), "rb") as wav:
        if wav.getnchannels() != 1 or wav.getsampwidth() != 2 or wav.getframerate() != RATE:
            raise ValueError(f"Expected 16 kHz mono int16 WAV at {path}")
        return wav.readframes(wav.getnframes())


def pcm_to_frames(pcm: bytes) -> list[bytes]:
    """Slice raw int16 PCM into 20 ms (640-byte) zero-padded frames."""
    if not pcm:
        return []
    return [pcm[i : i + FRAME_BYTES].ljust(FRAME_BYTES, b"\0") for i in range(0, len(pcm), FRAME_BYTES)]


def last_voiced_sample_index(pcm: bytes, rms_threshold: float = 0.005) -> int:
    """Return 1-based sample index of the last voiced 20 ms frame end in pcm."""
    samples = np.frombuffer(pcm, dtype="<i2")
    n_blocks = len(samples) // FRAME_SAMPLES
    if n_blocks == 0:
        return len(samples)
    blocks = samples[: n_blocks * FRAME_SAMPLES].reshape(n_blocks, FRAME_SAMPLES).astype(np.float32) / 32768.0
    rms = np.sqrt(np.mean(blocks ** 2, axis=1))
    voiced = np.flatnonzero(rms >= rms_threshold)
    if voiced.size == 0:
        return len(samples)
    return int((int(voiced[-1]) + 1) * FRAME_SAMPLES)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def sha256_entries(items: Iterable[tuple[str, str]]) -> str:
    """Canonical digest over sorted (key, hex_digest) pairs."""
    h = hashlib.sha256()
    for key, val in sorted(items):
        h.update(key.encode("utf-8") + b"\0" + val.encode("ascii") + b"\n")
    return h.hexdigest()
