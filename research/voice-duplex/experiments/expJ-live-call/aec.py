"""Lightweight causal Frequency-Domain Adaptive Echo Canceller (PBFDAF, pure NumPy).

Designed for `SessionCall` overlap and `span_safe_defer` capture: while the assistant plays clean
16 kHz mono PCM `own_pcm`, the microphone hears `caller_speech + echo(own_pcm)`. Because the
foreground engine owns the exact clean playback waveform frame-by-frame, an overlap-save
frequency-domain NLMS filter with coherence + residual-energy double-talk gating suppresses
software/room echo before ASR in ~0.15 ms per 20 ms frame without distorting zero-echo mic audio.

Important separation:
- Raw mic + clean own STILL go to the echo-aware barge-in controller (Q3 student / RightNow head),
  which was trained on raw mic + clean own.
- Echo-cleaned mic goes to ASR (`overlap_roll` and `utterance` during active playback).
"""

from __future__ import annotations

import numpy as np


class NLMSAcousticEchoCanceller:
    """Partitioned Block Frequency-Domain Adaptive Filter (PBFDAF) for 16 kHz 20 ms frames."""

    def __init__(
        self,
        block_size: int = 320,    # 20 ms frame at 16 kHz
        n_partitions: int = 4,    # 4 * 20 ms = 80 ms echo tail coverage
        step_size: float = 0.55,
        reg: float = 1e-4,
        active_own_rms: float = 0.004,
    ):
        self.B = int(block_size)
        self.N = 2 * self.B       # 50% overlap-save FFT length (640)
        self.P = int(n_partitions)
        self.F = self.N // 2 + 1  # rfft bins (321)
        self.mu = float(step_size)
        self.reg = float(reg)
        self.active_own_rms = float(active_own_rms)

        self.W = np.zeros((self.P, self.F), dtype=np.complex64)
        self.X_hist = np.zeros((self.P, self.F), dtype=np.complex64)
        self.x_prev = np.zeros(self.B, dtype=np.float32)
        self.own_rms_hist = np.zeros(self.P, dtype=np.float32)
        self.psd = np.full(self.F, self.reg, dtype=np.float32)
        self.erle_ema: float = 1.0
        self.converged: bool = False
        self.last_erle_db: float = 0.0

    def reset(self) -> None:
        self.W.fill(0.0)
        self.X_hist.fill(0.0)
        self.x_prev.fill(0.0)
        self.own_rms_hist.fill(0.0)
        self.psd.fill(self.reg)
        self.erle_ema = 1.0
        self.converged = False
        self.last_erle_db = 0.0

    def _has_echo_correlation(self, mic: np.ndarray) -> bool:
        """Fast FFT cross-correlation check across the active reference partitions."""
        mic_pad = np.concatenate([np.zeros(self.B, dtype=np.float32), mic])
        M = np.fft.rfft(mic_pad)
        mic_e = float(np.dot(mic, mic)) + 1e-12
        # Check cross-correlation peak against recent playback partitions
        best_corr = 0.0
        for p in range(min(2, self.P)):
            X = self.X_hist[p]
            x_e = float(np.sum(np.abs(X) ** 2)) / self.N + 1e-12
            xc = np.fft.irfft(M * np.conj(X), n=self.N)[: self.B]
            c = float(np.max(np.abs(xc))) / np.sqrt(mic_e * x_e)
            if c > best_corr:
                best_corr = c
        return best_corr >= 0.22

    def process_frame(self, mic_pcm: bytes, own_pcm: bytes) -> bytes:
        """Return echo-suppressed int16 PCM for one 20 ms frame (320 samples)."""
        mic = np.frombuffer(mic_pcm, dtype="<i2").astype(np.float32) / 32768.0
        own = np.frombuffer(own_pcm, dtype="<i2").astype(np.float32) / 32768.0
        if len(mic) != self.B or len(own) != self.B:
            return mic_pcm

        # Shift overlap-save input block [x_prev | own]
        x_block = np.concatenate([self.x_prev, own])
        self.x_prev = own.copy()
        X_cur = np.fft.rfft(x_block).astype(np.complex64)
        self.X_hist[1:] = self.X_hist[:-1]
        self.X_hist[0] = X_cur

        own_rms = float(np.sqrt(np.mean(own * own) + 1e-12))
        self.own_rms_hist[1:] = self.own_rms_hist[:-1]
        self.own_rms_hist[0] = own_rms
        if float(np.max(self.own_rms_hist)) < self.active_own_rms:
            return mic_pcm

        # Frequency-domain linear convolution (keep last B samples via overlap-save)
        Y_freq = np.sum(self.W * self.X_hist, axis=0)
        y_hat = np.fft.irfft(Y_freq, n=self.N)[self.B :].astype(np.float32)
        err = mic - y_hat

        mic_pow = float(np.dot(mic, mic)) + 1e-12
        err_pow = float(np.dot(err, err)) + 1e-12
        y_pow = float(np.dot(y_hat, y_hat)) + 1e-12

        # Never amplify uncorrelated mic audio
        out = err if err_pow < mic_pow else mic

        # Double-talk & zero-echo gate:
        # 1) If already converged and residual suddenly rises relative to predicted echo (caller
        #    barged in!), freeze filter weights immediately so caller speech is preserved cleanly.
        # 2) If not yet converged, only adapt when mic actually correlates with playback (never
        #    corrupt zero-echo software replay).
        if self.converged:
            # During single-talk echo, err_pow << y_pow; during double-talk, err_pow jumps!
            is_double_talk = err_pow > 0.25 * y_pow and err_pow > 0.12 * mic_pow
            should_adapt = not is_double_talk
        else:
            should_adapt = self._has_echo_correlation(mic)

        if should_adapt:
            e_pad = np.concatenate([np.zeros(self.B, dtype=np.float32), err])
            E_freq = np.fft.rfft(e_pad).astype(np.complex64)
            inst_pow = np.sum(np.abs(self.X_hist) ** 2, axis=0)
            self.psd = 0.7 * self.psd + 0.3 * inst_pow
            denom = self.psd + self.reg
            step = (self.mu / denom) * E_freq
            grad_freq = np.conj(self.X_hist) * step[None, :]
            grad_time = np.fft.irfft(grad_freq, n=self.N, axis=1)
            grad_time[:, self.B :] = 0.0
            self.W += np.fft.rfft(grad_time, axis=1).astype(np.complex64)

            inst_erle = mic_pow / err_pow
            self.erle_ema = 0.8 * self.erle_ema + 0.2 * min(inst_erle, 1000.0)
            self.last_erle_db = float(10.0 * np.log10(max(inst_erle, 1e-6)))
            if self.erle_ema >= 4.0:  # >= 6 dB sustained ERLE
                self.converged = True

        pcm_out = np.clip(np.round(out * 32768.0), -32768, 32767).astype("<i2")
        return pcm_out.tobytes()
