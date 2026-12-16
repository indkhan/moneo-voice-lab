"""Unit tests for the causal NLMS Acoustic Echo Canceller (`aec.py`)."""

import unittest
from time import perf_counter

import numpy as np

from aec import NLMSAcousticEchoCanceller


def _to_pcm(x: np.ndarray) -> bytes:
    return np.clip(np.round(x * 32768.0), -32768, 32767).astype("<i2").tobytes()


def _from_pcm(b: bytes) -> np.ndarray:
    return np.frombuffer(b, dtype="<i2").astype(np.float32) / 32768.0


class TestNLMSAcousticEchoCanceller(unittest.TestCase):
    def test_zero_echo_passthrough_no_distortion(self):
        rng = np.random.default_rng(42)
        aec = NLMSAcousticEchoCanceller()
        # Caller speech with zero echo while uncorrelated assistant speaks
        n_frames = 30
        frame = 320
        for _ in range(n_frames):
            caller = 0.25 * np.sin(2 * np.pi * 440 * np.arange(frame) / 16000.0).astype(np.float32)
            own = (0.3 * rng.standard_normal(frame)).astype(np.float32)
            out = _from_pcm(aec.process_frame(_to_pcm(caller), _to_pcm(own)))
            # Output should stay close to caller (no amplification of own noise)
            rms_err = float(np.sqrt(np.mean((out - caller) ** 2)))
            self.assertLess(rms_err, 0.05)

    def test_suppresses_delayed_echo_and_preserves_double_talk(self):
        rng = np.random.default_rng(7)
        aec = NLMSAcousticEchoCanceller()
        frame = 320
        total = frame * 80  # 1.6 s
        own_full = (0.35 * rng.standard_normal(total)).astype(np.float32)
        # Simulated 8 ms room echo path (128 samples delay + decaying reflections)
        h_true = np.zeros(256, dtype=np.float32)
        h_true[128] = 0.42
        h_true[145] = -0.18
        h_true[180] = 0.09
        echo_full = np.convolve(own_full, h_true)[:total]

        # First 1.0 s: echo only (single-talk -> filter adapts)
        # Last 0.6 s: caller double-talk (440 Hz + 880 Hz tone burst) + echo
        t = np.arange(total, dtype=np.float32) / 16000.0
        caller_full = np.zeros(total, dtype=np.float32)
        dt_start = frame * 50
        caller_full[dt_start:] = 0.22 * np.sin(2 * np.pi * 440 * t[dt_start:]) + 0.12 * np.sin(2 * np.pi * 880 * t[dt_start:])
        mic_full = echo_full + caller_full

        outs = []
        t0 = perf_counter()
        for i in range(0, total, frame):
            out = _from_pcm(aec.process_frame(_to_pcm(mic_full[i : i + frame]), _to_pcm(own_full[i : i + frame])))
            outs.append(out)
        elapsed_ms = (perf_counter() - t0) * 1000.0
        out_full = np.concatenate(outs)

        # Check ERLE during late single-talk (0.6 s .. 1.0 s)
        s0, s1 = frame * 30, frame * 50
        erle_db = 10.0 * np.log10((np.mean(echo_full[s0:s1] ** 2) + 1e-12) / (np.mean(out_full[s0:s1] ** 2) + 1e-12))
        self.assertGreater(erle_db, 15.0, f"Expected >15 dB ERLE, got {erle_db:.1f} dB")

        # Check caller signal quality during double-talk (last 0.6 s)
        raw_snr_db = 10.0 * np.log10(
            (np.mean(caller_full[dt_start:] ** 2) + 1e-12) / (np.mean((mic_full[dt_start:] - caller_full[dt_start:]) ** 2) + 1e-12)
        )
        clean_snr_db = 10.0 * np.log10(
            (np.mean(caller_full[dt_start:] ** 2) + 1e-12) / (np.mean((out_full[dt_start:] - caller_full[dt_start:]) ** 2) + 1e-12)
        )
        self.assertGreater(clean_snr_db - raw_snr_db, 12.0, f"Expected >12 dB SNR gain during double-talk")
        # Must be super fast (< 1.5 ms per 20 ms frame on CPU)
        self.assertLess(elapsed_ms / 80.0, 1.5)

    def test_cancels_delayed_echo_tail_when_current_reference_is_silent(self):
        rng = np.random.default_rng(19)
        aec = NLMSAcousticEchoCanceller()
        frame = 320
        total = frame * 55
        own_full = np.zeros(total, dtype=np.float32)
        own_full[: frame * 50] = (0.35 * rng.standard_normal(frame * 50)).astype(np.float32)
        h_true = np.zeros(512, dtype=np.float32)
        h_true[320] = 0.45  # 20 ms pure delayed echo arriving 1 frame AFTER playback stops!
        echo_full = np.convolve(own_full, h_true)[:total]
        outs = []
        for i in range(0, total, frame):
            outs.append(_from_pcm(aec.process_frame(_to_pcm(echo_full[i : i + frame]), _to_pcm(own_full[i : i + frame]))))
        # Frame 50 has silent own_pcm, but delayed echo from frame 49 arrives in mic!
        tail_echo = echo_full[frame * 50 : frame * 51]
        tail_out = outs[50]
        erle_tail_db = 10.0 * np.log10((np.mean(tail_echo ** 2) + 1e-12) / (np.mean(tail_out ** 2) + 1e-12))
        self.assertGreater(erle_tail_db, 10.0, f"Expected >10 dB ERLE on silent-ref delayed tail, got {erle_tail_db:.1f} dB")


if __name__ == "__main__":
    unittest.main()
