"""Fit a residual at Whisper's encoder/decoder boundary using only private train PCM."""

import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import sys
from time import perf_counter
from uuid import uuid4

import ctranslate2
import numpy as np
from faster_whisper.transcribe import pad_or_trim

HERE = Path(__file__).resolve().parent
EXPS = HERE.parent
sys.path[:0] = [str(EXPS / name) for name in
                ("expF-recording-evaluation", "expJ-live-call", "expK-early-reads")]
from audio import speak
from bench_corpus import AUDIO, pcm_bytes, select_clips
from encoder_probe import OPTIONS, REVISION, SharedWhisper

OUT = AUDIO / "experiments" / "expO"
TRAIN_PLAYBACK = ("I can read the next entry while the balance is loading.",
                  "Your summary is ready and the other request is still running.")
VOICES = ("Microsoft David Desktop", "Microsoft Zira Desktop")


def speech(text, voice):
    return np.frombuffer(speak(text, voice), dtype="<i2").astype(np.float32) / 32768


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def mixture(caller, playback, offset, taps, snr_db):
    indices = (np.arange(len(caller)) + offset) % len(playback)
    reference = playback[indices].copy()
    echo = np.zeros_like(caller)
    for delay, gain in taps:
        if delay < len(echo):
            echo[delay:] += gain * reference[:len(echo) - delay]
    signal_rms = np.sqrt(np.mean(caller ** 2)) if np.any(caller) else 0.06
    echo_rms = max(1e-8, np.sqrt(np.mean(echo ** 2)))
    gain = signal_rms / (echo_rms * 10 ** (snr_db / 20))
    return np.clip(caller + gain * echo, -1, 1), reference


class AdapterWhisper(SharedWhisper):
    def __init__(self):
        super().__init__()
        self.active_adapter = None
        self.frames = 0

    def encode(self, features):
        original = super().encode(features)
        if self.active_adapter is None:
            return original
        # CPU, one <=30 s window. Preserve padding and the recognizer's native dtype.
        states = np.array(original, copy=True)
        active = states[0, :self.frames]
        correction = self.active_adapter(active)
        active += correction
        return ctranslate2.StorageView.from_array(states)

    def features_for_training(self, pcm):
        features = self.feature_extractor(pcm)[:, :-1]
        frames = (features.shape[-1] + 1) // 2
        hidden = self.encode(pad_or_trim(features))
        return np.array(hidden, copy=False)[0, :frames].astype(np.float64)

    def recognize(self, pcm, adapter=None):
        if not 320 <= len(pcm) <= 30 * 16000:
            raise ValueError("Expected one complete Whisper window")
        self.frames = (len(pcm) // self.feature_extractor.hop_length + 1) // 2
        self.active_adapter = adapter
        try:
            segments, _ = self.transcribe(pcm, **OPTIONS)
            return " ".join(s.text.strip() for s in segments)
        finally:
            self.active_adapter = None


def fit():
    start = perf_counter()
    manifest = AUDIO / "manifest.json"
    source = manifest.read_bytes()
    clips, inventory = select_clips(AUDIO.resolve(), json.loads(source), ("train",))
    clips = sorted((c for c in clips if 320 <= c.frames <= 480000), key=lambda c: c.id)
    model = AdapterWhisper()
    playback = [speech(line, voice) for line, voice in zip(TRAIN_PLAYBACK, VOICES)]
    dim = 512  # Whisper base.en encoder width
    xtx, xtd = np.zeros((dim, dim)), np.zeros((dim, dim))
    sum_x, sum_d = np.zeros(dim), np.zeros(dim)
    frames = samples = 0
    data_hash = sha256()
    for i, clip in enumerate(clips):
        raw = pcm_bytes(clip)
        pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768
        mixed, _ = mixture(pcm, playback[i % 2], i * 3737, ((320, 1), (560, 0.3)), (i % 2) * 6)
        data_hash.update(sha256(raw).digest())
        data_hash.update(sha256(mixed.tobytes()).digest())
        x = model.features_for_training(mixed)
        delta = model.features_for_training(pcm) - x
        frames += len(x)
        samples += len(pcm)
        xtx += x.T @ x
        xtd += x.T @ delta
        sum_x += x.sum(axis=0)
        sum_d += delta.sum(axis=0)
    center, bias = sum_x / frames, sum_d / frames
    xtx -= frames * np.outer(center, center)
    xtd -= frames * np.outer(center, bias)
    penalty = 0.1 * xtx.trace() / dim
    full = np.linalg.solve(xtx + penalty * np.eye(dim), xtd)
    diag = xtd.diagonal() / (xtx.diagonal() + penalty)
    if manifest.read_bytes() != source:
        raise RuntimeError("Corpus changed during fit")
    run = OUT / uuid4().hex
    run.mkdir(parents=True, exist_ok=False)
    weights = run / "weights.npz"
    np.savez(weights, **{k: v.astype(np.float32) for k, v in
                         dict(center=center, bias=bias, full=full, diag=diag).items()})
    info = dict(train_clips=len(clips), seconds=samples / 16000, frames=frames, **inventory,
                revision=REVISION, train_pcm_and_mixes=data_hash.hexdigest(),
                manifest=sha256(source).hexdigest(), weights=digest(weights),
                adapter_code=digest(Path(__file__)), protocol=digest(HERE / "protocol.md"),
                runtime={k: version(k) for k in ("numpy", "ctranslate2", "faster-whisper", "pywin32")},
                elapsed_s=round(perf_counter() - start, 2))
    (run / "fit.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(dict(run=run.name, clips=len(clips), frames=frames, elapsed_s=info["elapsed_s"])))


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    fit()
