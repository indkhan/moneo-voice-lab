"""Pluggable local TTS engines for expJ / SessionCall (Plan item 5).

Both engines run 100% on CPU (0 MiB GPU VRAM) and emit 16 kHz mono int16 PCM:
  - `sapi`: Windows SAPI 5 (`Microsoft Zira Desktop`), blocking full-utterance synth (~35 ms).
  - `phonon`: Gradium Phonon 31M (`ptts==0.7.1`, CPU f32, 24 kHz -> 16 kHz polyphase FIR),
    true streaming generator yielding 16 kHz PCM chunks with ~40-50 ms time-to-first-audio.
"""

from __future__ import annotations

from pathlib import Path
import sys
from time import perf_counter
from typing import Iterator

import numpy as np
from scipy.signal import resample_poly

from audio import speak as sapi_speak

REPO = Path(__file__).resolve().parents[4]
EXPM_CUDA_SITE = REPO / "audio" / "experiments" / "expM" / "venv-cuda" / "Lib" / "site-packages"


def _trim_pcm_i16(pcm: np.ndarray, thr: int = 128) -> np.ndarray:
    nz = np.flatnonzero(np.abs(pcm.astype(np.int32)) >= thr)
    if nz.size == 0:
        return pcm
    return pcm[int(nz[0]) : int(nz[-1]) + 1]


class SapiTTS:
    """Incumbent Windows SAPI 5 blocking synthesizer (16 kHz mono int16 PCM)."""

    name = "sapi"

    def __init__(self, voice_name: str = "Microsoft Zira Desktop"):
        self.voice_name = voice_name

    def __call__(self, text: str) -> bytes:
        return sapi_speak(text, self.voice_name)

    def stream(self, text: str) -> Iterator[bytes]:
        yield self(text)

    def close(self) -> None:
        return


class PhononStreamingTTS:
    """Gradium Phonon 31M streaming CPU synthesizer (`ptts==0.7.1`, 24 kHz -> 16 kHz FIR)."""

    name = "phonon"

    def __init__(self, voice: str | None = None, seed: int = 42):
        if EXPM_CUDA_SITE.is_dir() and str(EXPM_CUDA_SITE) not in sys.path:
            sys.path.append(str(EXPM_CUDA_SITE))
        import ptts

        self.voice = voice
        self.seed = seed
        self._tts = ptts.TTS(lang="en")
        # Warm up once
        with self._tts.stream("Ready.", voice=self.voice, seed=self.seed) as audio:
            for _ in audio:
                pass

    def stream(self, text: str) -> Iterator[bytes]:
        """Yield trimmed 16 kHz mono int16 PCM chunks as Phonon generates them."""
        started = False
        with self._tts.stream(text, voice=self.voice, seed=self.seed) as audio:
            for chunk in audio:
                w24 = np.asarray(chunk, dtype=np.float32).reshape(-1)
                if w24.size == 0:
                    continue
                w16 = resample_poly(w24, 2, 3).astype(np.float32)
                pcm = np.clip(np.round(w16 * 32767.0), -32768, 32767).astype("<i2")
                if not started:
                    nz = np.flatnonzero(np.abs(pcm.astype(np.int32)) >= 128)
                    if nz.size == 0:
                        continue
                    pcm = pcm[int(nz[0]) :]
                    started = True
                yield pcm.tobytes()

    def __call__(self, text: str) -> bytes:
        chunks = []
        with self._tts.stream(text, voice=self.voice, seed=self.seed) as audio:
            for chunk in audio:
                chunks.append(np.asarray(chunk, dtype=np.float32).reshape(-1))
        if not chunks:
            raise RuntimeError("Phonon returned empty audio")
        w24 = np.concatenate(chunks)
        w16 = resample_poly(w24, 2, 3).astype(np.float32)
        pcm = np.clip(np.round(w16 * 32767.0), -32768, 32767).astype("<i2")
        return _trim_pcm_i16(pcm).tobytes()

    def timed_stream(self, text: str) -> tuple[bytes, float, float]:
        """Return (trimmed_16k_pcm, ttfa_ms, total_synth_ms)."""
        t0 = perf_counter()
        first_ms = None
        parts: list[bytes] = []
        for chunk in self.stream(text):
            if first_ms is None:
                first_ms = (perf_counter() - t0) * 1000.0
            parts.append(chunk)
        tot_ms = (perf_counter() - t0) * 1000.0
        raw = np.frombuffer(b"".join(parts), dtype="<i2")
        trimmed = _trim_pcm_i16(raw).tobytes()
        return trimmed, round(first_ms or tot_ms, 1), round(tot_ms, 1)

    def close(self) -> None:
        return


def make_tts(name: str = "sapi"):
    if name == "sapi":
        return SapiTTS()
    if name == "phonon":
        return PhononStreamingTTS()
    if name in ("pocket", "pocket_int8", "pocket_fp32", "kokoro", "kokoro_int8", "kokoro_fp32"):
        expu_dir = Path(__file__).resolve().parents[1] / "expU-neural-tts"
        if str(expu_dir) not in sys.path:
            sys.path.insert(0, str(expu_dir))
        from neural_tts import make_neural_tts

        return make_neural_tts(name)
    raise ValueError(f"Unknown TTS engine: {name}")
