"""Blind forced alignment of referee transcripts to 16 kHz PCM using torchaudio MMS_FA."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

RATE = 16_000


@dataclass(frozen=True)
class AlignedWord:
    word: str
    start_s: float
    end_s: float
    score: float


class MMSForcedAligner:
    """Lazy-loaded CPU Wav2Vec2 CTC forced aligner (Meta MMS_FA, non-NeMo/Qwen/Whisper)."""

    def __init__(self) -> None:
        self._model = None
        self._tokenizer = None
        self._aligner = None
        self._valid_chars: set[str] | None = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        import torch
        import torchaudio

        torch.set_num_threads(4)
        bundle = torchaudio.pipelines.MMS_FA
        self._model = bundle.get_model().eval()
        self._tokenizer = bundle.get_tokenizer()
        self._aligner = bundle.get_aligner()
        self._valid_chars = set(bundle.get_dict().keys()) - {"-", "*"}

    def align_pair(
        self,
        pcm_bytes: bytes,
        words_a: Sequence[str],
        words_b: Sequence[str],
    ) -> tuple[list[AlignedWord], list[AlignedWord]]:
        """Compute CTC emission once for pcm_bytes and force-align both word sequences."""
        if not pcm_bytes or (not words_a and not words_b):
            return [], []
        self._ensure_loaded()
        import torch

        samples = np.frombuffer(pcm_bytes, dtype="<i2").astype(np.float32) / 32768.0
        if samples.size < 400:
            return [], []
        wav_t = torch.from_numpy(samples).unsqueeze(0)
        with torch.inference_mode():
            emission, _ = self._model(wav_t)
        ratio = wav_t.shape[1] / emission.shape[1] / RATE
        return (
            self._align_with_emission(emission[0], ratio, words_a),
            self._align_with_emission(emission[0], ratio, words_b),
        )

    def _align_with_emission(self, emission_0, ratio: float, words: Sequence[str]) -> list[AlignedWord]:
        if not words:
            return []
        cleaned = []
        for w in words:
            cw = "".join(ch for ch in w.lower() if ch in self._valid_chars)
            cleaned.append(cw if cw else "a")
        total_chars = sum(len(w) for w in cleaned)
        if emission_0.shape[0] < total_chars:
            return []
        tokens = self._tokenizer(cleaned)
        spans = self._aligner(emission_0, tokens)
        out: list[AlignedWord] = []
        for orig_w, word_spans in zip(words, spans):
            if not word_spans:
                out.append(AlignedWord(orig_w, 0.0, 0.0, 0.0))
                continue
            t0 = float(word_spans[0].start) * ratio
            t1 = float(word_spans[-1].end) * ratio
            sc = float(sum(s.score for s in word_spans) / len(word_spans))
            out.append(AlignedWord(orig_w, round(t0, 4), round(t1, 4), round(sc, 4)))
        return out

    def align(self, pcm_bytes: bytes, words: Sequence[str]) -> list[AlignedWord]:
        """Force-align lowercase spoken words to 16 kHz int16 mono PCM bytes."""
        res, _ = self.align_pair(pcm_bytes, words, ())
        return res
