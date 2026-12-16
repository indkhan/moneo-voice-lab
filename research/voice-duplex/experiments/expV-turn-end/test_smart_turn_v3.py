"""Unit tests for `smart_turn_v3.py` (CPU-only, 0 MiB GPU)."""

from __future__ import annotations

import sys
import time
import unittest
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from smart_turn_v3 import (
    DEFAULT_MODEL_PATH,
    FRAME_SAMPLES,
    MAX_SAMPLES,
    RATE,
    SmartTurnSavaHybridDetector,
    SmartTurnV3Detector,
    SmartTurnV3Model,
    _HANN_WINDOW,
    _HOP_LENGTH,
    _MEL_FILTERS,
    _MEL_FLOOR,
    _N_FFT,
    _NORM_VARIANCE_EPS,
    compute_whisper_log_mel,
    ends_with_dangling_word,
    fuse_turn_end_decision,
    truncate_or_left_pad_8s,
)
from numpy.lib.stride_tricks import sliding_window_view


def _reference_float64_log_mel(audio: np.ndarray) -> np.ndarray:
    """Direct float64 reference matching Pipecat/HF WhisperFeatureExtractor."""
    x = truncate_or_left_pad_8s(audio, MAX_SAMPLES)
    x = (x - x.mean()) / np.sqrt(x.var() + _NORM_VARIANCE_EPS)
    pad = _N_FFT // 2
    padded = np.pad(x.astype(np.float64), (pad, pad), mode="reflect")
    windows = sliding_window_view(padded, _N_FFT)[::_HOP_LENGTH]
    mags = (np.abs(np.fft.rfft(windows * _HANN_WINDOW, axis=-1)) ** 2).T
    mel = np.maximum(_MEL_FLOOR, _MEL_FILTERS.T @ mags)
    log_spec = np.log10(mel)[:, :-1]
    log_spec = np.maximum(log_spec, log_spec.max() - 8.0)
    return ((log_spec + 4.0) / 4.0).astype(np.float32)


class _StubSmartTurnModel:
    """Fast deterministic stub for testing non-blocking worker & state transitions."""

    def __init__(self, probs: list[float], delay_s: float = 0.0):
        self.model_path = "stub-smart-turn-v3.onnx"
        self.providers = ["CPUExecutionProvider"]
        self.threads = 1
        self._probs = list(probs)
        self._idx = 0
        self._delay_s = delay_s
        self.calls = 0

    def predict_pcm(self, pcm: bytes) -> tuple[float, float, float]:
        if self._delay_s > 0:
            time.sleep(self._delay_s)
        self.calls += 1
        p = self._probs[min(self._idx, len(self._probs) - 1)]
        self._idx += 1
        return p, 5.0, 4.0


class TestWhisperFeatures(unittest.TestCase):
    def test_truncate_or_left_pad_8s(self):
        short = np.arange(10, dtype=np.float32) + 1.0
        padded = truncate_or_left_pad_8s(short)
        self.assertEqual(padded.shape, (MAX_SAMPLES,))
        self.assertTrue(np.all(padded[:-10] == 0.0))
        self.assertTrue(np.array_equal(padded[-10:], short))

        long_sig = np.arange(MAX_SAMPLES + 500, dtype=np.float32)
        trunc = truncate_or_left_pad_8s(long_sig)
        self.assertEqual(trunc.shape, (MAX_SAMPLES,))
        self.assertTrue(np.array_equal(trunc, long_sig[-MAX_SAMPLES:]))

    def test_log_mel_matches_reference_across_durations(self):
        rng = np.random.default_rng(7)
        for sec in (0.5, 1.5, 3.0, 7.5, 8.0, 9.5):
            audio = (rng.standard_normal(int(RATE * sec)) * 0.1).astype(np.float32)
            got = compute_whisper_log_mel(audio, do_normalize=True)
            ref = _reference_float64_log_mel(audio)
            self.assertEqual(got.shape, (80, 800))
            self.assertEqual(got.dtype, np.float32)
            self.assertTrue(np.all(np.isfinite(got)))
            self.assertLess(float(np.max(np.abs(got - ref))), 2e-6, f"mismatch at sec={sec}")

    def test_log_mel_zero_audio_is_finite(self):
        got = compute_whisper_log_mel(np.zeros(RATE, dtype=np.float32), do_normalize=True)
        self.assertEqual(got.shape, (80, 800))
        self.assertTrue(np.all(np.isfinite(got)))

    def test_dangling_word_helper(self):
        self.assertTrue(ends_with_dangling_word("What is my"))
        self.assertTrue(ends_with_dangling_word("How much did I spend"))
        self.assertFalse(ends_with_dangling_word(""))
        self.assertFalse(ends_with_dangling_word("Check my pharmacy spend for September"))
        self.assertFalse(ends_with_dangling_word("one two three four five in"))


class TestSmartTurnDetectorLogic(unittest.TestCase):
    def test_sync_mode_triggers_and_resets_on_speech(self):
        stub = _StubSmartTurnModel([0.15, 0.20, 0.92])
        det = SmartTurnV3Detector(
            model=stub,
            threshold=0.50,
            min_quiet_ms=240,
            check_start_ms=200,
            recheck_interval_ms=120,
            max_check_quiet_ms=360,
            backstop_ms=1400,
            sync_mode=True,
        )
        frame = bytes(FRAME_SAMPLES * 2)
        utt = [frame] * 20

        # Active speech -> never triggers, no inference
        self.assertFalse(det(utt, quiet_frames=0, at=0.4))
        self.assertEqual(stub.calls, 0)

        # 200 ms quiet -> first check runs (prob=0.15), < min_quiet_ms
        self.assertFalse(det(utt, quiet_frames=10, at=0.6))
        self.assertEqual(stub.calls, 1)

        # 240 ms quiet -> prob=0.15 < 0.50 -> holds
        self.assertFalse(det(utt, quiet_frames=12, at=0.64))
        self.assertEqual(stub.calls, 1)

        # 320 ms quiet -> second check runs (prob=0.20) -> holds
        self.assertFalse(det(utt, quiet_frames=16, at=0.72))
        self.assertEqual(stub.calls, 2)

        # 500 ms quiet -> beyond max_check_quiet_ms=360 -> no extra check
        self.assertFalse(det(utt, quiet_frames=25, at=0.90))
        self.assertEqual(stub.calls, 2)

        # User resumes speaking -> clears quiet stretch
        self.assertFalse(det(utt, quiet_frames=0, at=0.92))
        self.assertIsNone(det.smart_turn_prob)

        # Next pause at 240 ms -> third check runs (prob=0.92) -> fires!
        self.assertTrue(det(utt, quiet_frames=12, at=1.16))
        self.assertEqual(stub.calls, 3)

        # Hard backstop always fires
        det.reset_turn()
        self.assertTrue(det(utt, quiet_frames=70, at=3.0))
        det.close()

    def test_async_worker_non_blocking_and_stale_invalidation(self):
        stub = _StubSmartTurnModel([0.95], delay_s=0.04)
        det = SmartTurnV3Detector(
            model=stub,
            threshold=0.50,
            min_quiet_ms=240,
            check_start_ms=200,
            recheck_interval_ms=120,
            sync_mode=False,
        )
        try:
            frame = bytes(FRAME_SAMPLES * 2)
            utt = [frame] * 15
            t0 = time.perf_counter()
            self.assertFalse(det(utt, quiet_frames=10, at=0.5))
            # Audio-thread call must return immediately without blocking on 40ms worker
            self.assertLess(time.perf_counter() - t0, 0.02)

            # Invalidate before worker finishes (user resumed speaking)
            self.assertFalse(det(utt, quiet_frames=0, at=0.52))
            time.sleep(0.07)
            # Stale result from invalidated generation MUST be discarded
            self.assertIsNone(det.smart_turn_prob)

            # Now let a fresh check complete cleanly
            self.assertFalse(det(utt, quiet_frames=10, at=0.80))
            time.sleep(0.07)
            self.assertIsNotNone(det.smart_turn_prob)
            self.assertTrue(det(utt, quiet_frames=12, at=0.84))
            st = det.stats()
            self.assertGreaterEqual(st["steps"], 1)
            self.assertEqual(st["providers"], ["CPUExecutionProvider"])
        finally:
            det.close()

    def test_hybrid_fusion_rule_cases(self):
        # 1. Both agree -> immediate fire at 240 ms
        self.assertTrue(fuse_turn_end_decision(q_ms=240, sava_prob=0.60, smart_turn_prob=0.85))
        # 2. Smart Turn veto (e.g. "What is my": SAVA=0.95, ST=0.23) -> held at 240..840 ms
        self.assertFalse(fuse_turn_end_decision(q_ms=240, sava_prob=0.95, smart_turn_prob=0.23))
        self.assertFalse(fuse_turn_end_decision(q_ms=600, sava_prob=0.95, smart_turn_prob=0.23))
        self.assertFalse(fuse_turn_end_decision(q_ms=860, sava_prob=0.95, smart_turn_prob=0.23))
        # 3. Bounded veto release at >= 900 ms when SAVA is confident (>= 0.70)
        self.assertTrue(fuse_turn_end_decision(q_ms=900, sava_prob=0.93, smart_turn_prob=0.11))
        #    ...but NOT if SAVA is low (mid-clause human pause where SAVA ~0.05)
        self.assertFalse(fuse_turn_end_decision(q_ms=900, sava_prob=0.10, smart_turn_prob=0.11))
        # 4. High-confidence Smart Turn rescue (e.g. B_H_08: SAVA=0.44, ST=0.96)
        self.assertTrue(fuse_turn_end_decision(q_ms=240, sava_prob=0.44, smart_turn_prob=0.96))
        #    ...but NOT when SAVA is near 0 (mid-clause pause)
        self.assertFalse(fuse_turn_end_decision(q_ms=240, sava_prob=0.05, smart_turn_prob=0.97))
        # 5. Backstop always fires
        self.assertTrue(fuse_turn_end_decision(q_ms=1400, sava_prob=0.0, smart_turn_prob=None))


@unittest.skipUnless(DEFAULT_MODEL_PATH.is_file(), "smart-turn-v3.2-cpu.onnx not present")
class TestRealOnnxModel(unittest.TestCase):
    def test_cpu_provider_and_output_bounds(self):
        model = SmartTurnV3Model(DEFAULT_MODEL_PATH, threads=2)
        self.assertEqual(model.providers, ["CPUExecutionProvider"])
        prob, total_ms, onnx_ms = model.predict_pcm(bytes(RATE * 2))
        self.assertGreaterEqual(prob, 0.0)
        self.assertLessEqual(prob, 1.0)
        self.assertGreater(total_ms, 0.0)
        self.assertGreater(onnx_ms, 0.0)

    def test_hybrid_detector_lifecycle_smoke(self):
        det = SmartTurnSavaHybridDetector(smart_turn_threads=2, sava_threads=1, sync_mode=True)
        try:
            det.reset_turn()
            frame = bytes(FRAME_SAMPLES * 2)
            utt = []
            for i in range(15):
                det.push(frame)
                utt.append(frame)
                det(utt, quiet_frames=0 if i < 3 else i - 2, at=i * 0.02)
            st = det.stats()
            self.assertEqual(st["detector"], "smart_turn_v3_sava_hybrid")
            self.assertGreaterEqual(st["sava_steps"], 1)
            self.assertGreaterEqual(st["smart_turn"]["steps"], 1)
        finally:
            det.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
