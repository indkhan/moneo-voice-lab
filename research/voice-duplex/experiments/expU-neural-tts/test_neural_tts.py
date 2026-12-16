"""Unit and smoke tests for neural_tts.py (resampler, clause split, barge-in stop, interface)."""

from __future__ import annotations

import sys
import threading
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from neural_tts import (  # noqa: E402
    FRAME_SAMPLES,
    KokoroOnnxTTS,
    PocketStreamingTTS,
    StreamingResampler24kTo16k,
    _split_clauses_for_streaming,
)


class TestStreamingResampler(unittest.TestCase):
    def test_chunked_equals_single_shot(self) -> None:
        rng = np.random.default_rng(123)
        x = rng.uniform(-0.8, 0.8, size=24_000).astype(np.float32)

        r_full = StreamingResampler24kTo16k()
        y_full = np.concatenate([r_full.process(x), r_full.flush()])

        r_chunk = StreamingResampler24kTo16k()
        parts = []
        # Arbitrary non-multiple-of-3 chunk sizes (including 1920 = 80ms @ 24kHz)
        idx = 0
        for sz in (1920, 777, 1920, 503, 1920, 4000, 12960):
            parts.append(r_chunk.process(x[idx : idx + sz]))
            idx += sz
        parts.append(r_chunk.flush())
        y_chunk = np.concatenate(parts)

        self.assertEqual(len(y_full), len(y_chunk))
        self.assertLess(float(np.max(np.abs(y_full - y_chunk))), 1e-5)

    def test_tone_frequency_preserved(self) -> None:
        t = np.arange(24_000, dtype=np.float32) / 24_000.0
        tone = 0.5 * np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32)
        r = StreamingResampler24kTo16k()
        y = r.process(tone)
        # Skip 100-sample startup transient, verify dominant FFT bin is ~440 Hz @ 16 kHz
        seg = y[100:15100]
        freqs = np.fft.rfftfreq(len(seg), d=1.0 / 16_000.0)
        peak_hz = float(freqs[int(np.argmax(np.abs(np.fft.rfft(seg))))])
        self.assertAlmostEqual(peak_hz, 440.0, delta=2.0)


class TestClauseSplitting(unittest.TestCase):
    def test_splits_financial_clauses(self) -> None:
        self.assertEqual(
            _split_clauses_for_streaming("Utilities in October: one hundred sixty dollars and sixteen cents."),
            ["Utilities in October:", "one hundred sixty dollars and sixteen cents."],
        )
        self.assertEqual(
            _split_clauses_for_streaming("Sorry, Utilities in October: one hundred sixty dollars and sixteen cents."),
            ["Sorry, Utilities in October:", "one hundred sixty dollars and sixteen cents."],
        )
        self.assertEqual(_split_clauses_for_streaming("Transfer complete."), ["Transfer complete."])


class TestSafetyGuardsAndBargeIn(unittest.TestCase):
    def test_sealed_voice_rejected_by_default(self) -> None:
        with self.assertRaises(ValueError):
            PocketStreamingTTS(voice="marius", warmup=False)
        with self.assertRaises(ValueError):
            PocketStreamingTTS(voice="cosette", warmup=False)

    def test_pocket_streaming_and_barge_in_stop(self) -> None:
        tts = PocketStreamingTTS(voice="azelma", quantize=True, threads=4, warmup=True)
        try:
            # 1. Full timed_stream + verbalizer hints
            pcm, ttfa_ms, tot_ms = tts.timed_stream("Utilities in October: $160.16.")
            self.assertGreater(len(pcm), 16_000)  # >0.5s of 16kHz int16
            self.assertLess(ttfa_ms, tot_ms)
            self.assertIsNotNone(tts.last_verbalized)
            hints = tts.last_verbalized.span_safe_hints()
            self.assertTrue(hints["has_nonzero_cents"])
            self.assertEqual(hints["figures"][0]["amount_minor"], 16016)

            # 2. Instant barge-in stop after 3 x 20ms frames (60 ms)
            stop = threading.Event()
            frames = []
            for f in tts.stream("Checking balance: €1,245.60.", stop_event=stop, frame_ms=20):
                frames.append(f)
                if len(frames) >= 3:
                    stop.set()
            self.assertEqual(len(frames), 3)
            self.assertEqual(len(frames[0]), FRAME_SAMPLES * 2)
        finally:
            tts.close()

    def test_kokoro_streaming_and_barge_in_stop(self) -> None:
        tts = KokoroOnnxTTS(voice="af_heart", quantized=True, threads=4, warmup=True)
        try:
            pcm, ttfa_ms, tot_ms = tts.timed_stream("Utilities in October: $160.16.")
            self.assertGreater(len(pcm), 16_000)
            self.assertLess(ttfa_ms, tot_ms)
            self.assertIsNotNone(tts.last_verbalized)
            self.assertEqual(tts.last_verbalized.spans[0].amount_minor, 16016)

            # Instant barge-in stop after 2 x 20ms frames (40 ms) — never synthesizes clause 2!
            stop = threading.Event()
            frames = []
            for f in tts.stream("Checking balance: €1,245.60.", stop_event=stop, frame_ms=20):
                frames.append(f)
                if len(frames) >= 2:
                    stop.set()
            self.assertEqual(len(frames), 2)
            self.assertEqual(len(frames[0]), FRAME_SAMPLES * 2)
        finally:
            tts.close()


if __name__ == "__main__":
    unittest.main()
