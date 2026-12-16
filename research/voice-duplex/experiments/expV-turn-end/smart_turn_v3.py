"""Smart Turn v3 (pipecat-ai/smart-turn-v3) CPU-only ONNX turn-end detectors.

Provides drop-in detectors compatible with `expJ-live-call/turn_end.py` and
`expJ-live-call/call.py`:
  - `SmartTurnV3Detector`: standalone `smart-turn-v3.2-cpu.onnx` (~8.3 MB int8
    Whisper-tiny encoder + linear head, BSD-2-Clause) on a non-blocking CPU worker.
  - `SmartTurnSavaHybridDetector`: fused streaming Inworld SAVA acoustic prosody
    + capped-tail Smart Turn v3 Whisper-tiny acoustic-semantic completeness
    (CPU-only, 0 MiB GPU, zero dependence on lagged Nemotron streaming partials).

Feature extraction mirrors `pipecat.audio.turn.smart_turn._whisper_features`
and `transformers.WhisperFeatureExtractor(chunk_length=8, do_normalize=True)`
(BSD-2-Clause / Apache-2.0) in pure NumPy without requiring `transformers`.
"""

from __future__ import annotations

from collections import deque
import hashlib
import os
from pathlib import Path
from queue import Empty, SimpleQueue
import re
import sys
import threading
from time import perf_counter
import urllib.request

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
import onnxruntime as ort

REPO = Path(__file__).resolve().parents[4]
EXPM_SITE = REPO / "audio" / "experiments" / "expM" / "venv" / "Lib" / "site-packages"
DEFAULT_MODEL_PATH = REPO / "audio" / "experiments" / "expV" / "models" / "smart-turn-v3.2-cpu.onnx"

MODEL_REPO = "pipecat-ai/smart-turn-v3"
MODEL_REVISION = "f766f81d3cfdf7737ac64aad813d91bbfd56bf93"
MODEL_FILENAME = "smart-turn-v3.2-cpu.onnx"
MODEL_SHA256 = "2bb026316b14a660486a75b1733cd3fbab8c2fd0314dc9af7be49f8cca967e4f"
MODEL_URL = f"https://huggingface.co/{MODEL_REPO}/resolve/{MODEL_REVISION}/{MODEL_FILENAME}"

RATE = 16_000
FRAME_MS = 20
FRAME_SAMPLES = RATE * FRAME_MS // 1_000  # 320 samples (640 bytes int16)
WINDOW_SECONDS = 8
MAX_SAMPLES = RATE * WINDOW_SECONDS  # 128,000 samples
MAX_WINDOW_FRAMES = WINDOW_SECONDS * 1_000 // FRAME_MS  # 400 frames
SAVA_STEP_FRAMES = 2  # 2 x 20 ms = 40 ms SAVA chunk

# Whisper log-mel constants matching transformers.WhisperFeatureExtractor(chunk_length=8)
_N_FFT = 400
_HOP_LENGTH = 160
_N_MELS = 80
_MEL_FLOOR = 1e-10
_NORM_VARIANCE_EPS = 1e-7
_RESET = object()

# Short-utterance trailing function/preposition/verb cues (matches expJ/turn_end.py)
HARD_INCOMPLETE_WORDS = frozenset({
    "i", "you", "we", "they", "he", "she",
    "on", "at", "in", "for", "to", "from", "of", "the", "a", "an", "my", "your",
    "did", "do", "does", "is", "are", "was", "were", "have", "has", "can", "could", "would", "should",
    "spend", "spent", "paid", "pay", "transfer", "send", "move", "check", "show", "tell",
    "and", "or", "but", "about", "with", "into", "how", "what", "where", "which", "when", "much",
})


def _hertz_to_mel_slaney(freq: np.ndarray) -> np.ndarray:
    min_log_hertz = 1000.0
    min_log_mel = 15.0
    logstep = 27.0 / np.log(6.4)
    freq = np.atleast_1d(np.asarray(freq, dtype=np.float64))
    mels = 3.0 * freq / 200.0
    log_region = freq >= min_log_hertz
    mels[log_region] = min_log_mel + np.log(freq[log_region] / min_log_hertz) * logstep
    return mels


def _mel_to_hertz_slaney(mels: np.ndarray) -> np.ndarray:
    min_log_hertz = 1000.0
    min_log_mel = 15.0
    logstep = np.log(6.4) / 27.0
    mels = np.atleast_1d(np.asarray(mels, dtype=np.float64))
    freq = 200.0 * mels / 3.0
    log_region = mels >= min_log_mel
    freq[log_region] = min_log_hertz * np.exp(logstep * (mels[log_region] - min_log_mel))
    return freq


def _build_mel_filterbank(
    num_frequency_bins: int = _N_FFT // 2 + 1,
    num_mel_filters: int = _N_MELS,
    min_frequency: float = 0.0,
    max_frequency: float = RATE / 2.0,
    sampling_rate: int = RATE,
) -> np.ndarray:
    mel_min = float(_hertz_to_mel_slaney(np.array([min_frequency], dtype=np.float64))[0])
    mel_max = float(_hertz_to_mel_slaney(np.array([max_frequency], dtype=np.float64))[0])
    mel_freqs = np.linspace(mel_min, mel_max, num_mel_filters + 2)
    filter_freqs = _mel_to_hertz_slaney(mel_freqs)
    fft_freqs = np.linspace(0, sampling_rate // 2, num_frequency_bins)

    filter_diff = np.diff(filter_freqs)
    slopes = np.expand_dims(filter_freqs, 0) - np.expand_dims(fft_freqs, 1)
    down_slopes = -slopes[:, :-2] / filter_diff[:-1]
    up_slopes = slopes[:, 2:] / filter_diff[1:]
    mel_filters = np.maximum(np.zeros(1), np.minimum(down_slopes, up_slopes))

    enorm = 2.0 / (filter_freqs[2 : num_mel_filters + 2] - filter_freqs[:num_mel_filters])
    mel_filters *= np.expand_dims(enorm, 0)
    return mel_filters


_HANN_WINDOW = np.hanning(_N_FFT + 1)[:-1].astype(np.float64)
_HANN_WINDOW_F32 = _HANN_WINDOW.astype(np.float32)
_MEL_FILTERS = _build_mel_filterbank()
_MEL_FILTERS_T_F32 = np.ascontiguousarray(_MEL_FILTERS.T.astype(np.float32))


def truncate_or_left_pad_8s(audio: np.ndarray, max_samples: int = MAX_SAMPLES) -> np.ndarray:
    """Keep the trailing `max_samples` (8 s at 16 kHz) or left-pad with zeros.

    Matches `pipecat-ai/smart-turn`'s `truncate_audio_to_last_n_seconds` exactly:
    shorter audio is placed at the END of the 8-second window with leading zeros.
    """
    x = np.asarray(audio, dtype=np.float32)
    if x.ndim != 1:
        raise ValueError(f"Expected 1-D audio, got shape {x.shape}")
    if x.size > max_samples:
        return x[-max_samples:]
    if x.size < max_samples:
        return np.pad(x, (max_samples - x.size, 0), mode="constant", constant_values=0.0)
    return x


def compute_whisper_log_mel(audio: np.ndarray, *, do_normalize: bool = True) -> np.ndarray:
    """Compute `(80, 800)` float32 Whisper log-mel features for Smart Turn v3.

    Automatically left-pads/truncates `audio` to the trailing 8 seconds (128,000 samples)
    before applying zero-mean unit-variance waveform normalization and Whisper's STFT
    log-mel spectrogram, matching `transformers.WhisperFeatureExtractor(chunk_length=8)`
    within ~1e-6 float32 tolerance while skipping redundant FFTs on constant leading
    zero-padded frames (~3-7 ms on CPU for 1.5-3 s utterances).
    """
    raw = np.asarray(audio, dtype=np.float32)
    if raw.ndim != 1:
        raise ValueError(f"Expected 1-D audio, got shape {raw.shape}")
    pad_left = max(0, MAX_SAMPLES - raw.size)
    x = truncate_or_left_pad_8s(raw, MAX_SAMPLES)

    if do_normalize:
        mean = float(x.mean())
        inv_std = float(1.0 / np.sqrt(float(x.var()) + _NORM_VARIANCE_EPS))
        x = (x - mean) * inv_std
        const_val = np.float32(-mean * inv_std)
    else:
        const_val = np.float32(0.0)

    pad = _N_FFT // 2
    n_total_frames = (MAX_SAMPLES + 2 * pad - _N_FFT) // _HOP_LENGTH + 1  # 801
    n_const = 0
    start_x = 0
    if pad_left > pad:
        n_const = max(0, (pad + pad_left - _N_FFT) // _HOP_LENGTH + 1)
        n_const = min(n_const, n_total_frames - 1)
        start_x = n_const * _HOP_LENGTH - pad
        if start_x < 0:
            n_const = 0

    if n_const > 0:
        const_spec = np.fft.rfft(np.full(_N_FFT, const_val, dtype=np.float32) * _HANN_WINDOW_F32)
        const_mag = (const_spec.real * const_spec.real + const_spec.imag * const_spec.imag).astype(np.float32)
        const_mel = np.maximum(_MEL_FLOOR, _MEL_FILTERS_T_F32 @ const_mag)

        tail_padded = np.pad(x[start_x:], (0, pad), mode="reflect")
        windows = sliding_window_view(tail_padded, _N_FFT)[::_HOP_LENGTH]
        spec = np.fft.rfft(windows * _HANN_WINDOW_F32, axis=-1)
        mags = (spec.real * spec.real + spec.imag * spec.imag).astype(np.float32).T
        tail_mel = np.maximum(_MEL_FLOOR, _MEL_FILTERS_T_F32 @ mags)

        mel_spec = np.empty((_N_MELS, n_total_frames - 1), dtype=np.float32)
        mel_spec[:, :n_const] = const_mel[:, None]
        rem = (n_total_frames - 1) - n_const
        mel_spec[:, n_const:] = tail_mel[:, :rem]
        log_spec = np.log10(mel_spec)
    else:
        padded = np.pad(x, (pad, pad), mode="reflect")
        windows = sliding_window_view(padded, _N_FFT)[::_HOP_LENGTH]
        spec = np.fft.rfft(windows * _HANN_WINDOW_F32, axis=-1)
        mags = (spec.real * spec.real + spec.imag * spec.imag).astype(np.float32).T
        mel_spec = np.maximum(_MEL_FLOOR, _MEL_FILTERS_T_F32 @ mags)
        log_spec = np.log10(mel_spec)[:, :-1]

    log_spec = np.maximum(log_spec, log_spec.max() - 8.0)
    return ((log_spec + 4.0) / 4.0).astype(np.float32)


def pcm16_to_float32(pcm: bytes) -> np.ndarray:
    """Convert little-endian 16-bit PCM bytes to float32 in [-1, 1]."""
    if not pcm:
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0


def ends_with_dangling_word(partial: str, *, max_words: int = 5) -> bool:
    if not partial:
        return False
    words = re.findall(r"[a-z]+", partial.lower())
    return bool(words) and len(words) <= max_words and words[-1] in HARD_INCOMPLETE_WORDS


def find_sava_weights() -> Path | None:
    """Locate `sava.safetensors` under expM or HuggingFace caches."""
    candidates = [
        REPO / "audio" / "experiments" / "expM" / "hf" / "inworld_sava" / "sava.safetensors",
    ]
    for c in candidates:
        if c.is_file():
            return c
    roots = [Path.home() / ".cache" / "huggingface" / "hub" / "models--inworld--sava" / "snapshots"]
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        roots.append(Path(hf_home) / "hub" / "models--inworld--sava" / "snapshots")
    for root in roots:
        if root.is_dir():
            for p in sorted(root.glob("*/sava.safetensors")):
                if p.is_file():
                    return p
    return None


def ensure_smart_turn_model(dest: Path | None = None) -> Path:
    """Ensure `smart-turn-v3.2-cpu.onnx` is downloaded and SHA-256 verified."""
    path = Path(dest) if dest is not None else DEFAULT_MODEL_PATH
    if path.is_file():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".onnx.part")
    urllib.request.urlretrieve(MODEL_URL, tmp)
    digest = hashlib.sha256(tmp.read_bytes()).hexdigest()
    if digest != MODEL_SHA256:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(
            f"SHA-256 mismatch for {MODEL_FILENAME}: expected {MODEL_SHA256}, got {digest}"
        )
    tmp.replace(path)
    return path


def _percentile(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    s = sorted(xs)
    idx = min(len(s) - 1, int(len(s) * q))
    return round(float(s[idx]), 2)


class SmartTurnV3Model:
    """Thread-safe CPU-only ONNX Runtime wrapper around `smart-turn-v3.2-cpu.onnx`."""

    def __init__(self, model_path: str | Path | None = None, *, threads: int = 4):
        path = Path(model_path) if model_path is not None else DEFAULT_MODEL_PATH
        if not path.is_file():
            raise FileNotFoundError(
                f"Smart Turn v3 ONNX model not found at {path}. "
                f"Call ensure_smart_turn_model() to download {MODEL_URL}."
            )
        self.model_path = str(path)
        self.threads = max(1, int(threads))

        so = ort.SessionOptions()
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.inter_op_num_threads = 1
        so.intra_op_num_threads = self.threads
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self._session = ort.InferenceSession(
            self.model_path,
            sess_options=so,
            providers=["CPUExecutionProvider"],
        )
        self.providers = list(self._session.get_providers())
        self._input_name = self._session.get_inputs()[0].name
        self._run_lock = threading.Lock()

        # Warm up once synchronously so live turns never pay first-call init cost
        dummy = np.zeros((1, _N_MELS, 800), dtype=np.float32)
        self._session.run(None, {self._input_name: dummy})

    def predict_float(self, audio: np.ndarray) -> tuple[float, float, float]:
        """Score a 16 kHz float32 waveform.

        Returns `(prob_complete, total_ms, onnx_ms)` where `prob_complete` is in `[0, 1]`.
        """
        t0 = perf_counter()
        feats = compute_whisper_log_mel(audio, do_normalize=True)
        inp = np.expand_dims(feats, axis=0)
        t1 = perf_counter()
        with self._run_lock:
            out = self._session.run(None, {self._input_name: inp})
        t2 = perf_counter()
        prob = float(np.asarray(out[0]).reshape(-1)[0])
        return prob, (t2 - t0) * 1000.0, (t2 - t1) * 1000.0

    def predict_pcm(self, pcm: bytes) -> tuple[float, float, float]:
        """Score raw 16 kHz little-endian int16 PCM bytes."""
        return self.predict_float(pcm16_to_float32(pcm))


class SmartTurnV3Detector:
    """Non-blocking CPU Smart Turn v3 turn-end detector compatible with `expJ/call.py`.

    While the caller speaks, zero ONNX work runs. Once trailing silence reaches
    `check_start_ms`, a latest-wins background worker evaluates the trailing 8 seconds
    of the current utterance and re-checks every `recheck_interval_ms` (up to
    `max_check_quiet_ms` when set, preventing long dead-silence tails from distorting
    semantic completeness).
    """

    name = "smart_turn_v3_cpu"

    def __init__(
        self,
        *,
        threshold: float = 0.50,
        min_quiet_ms: int = 240,
        check_start_ms: int = 200,
        recheck_interval_ms: int = 120,
        max_check_quiet_ms: int | None = 360,
        dangling_hold_ms: int = 0,
        backstop_ms: int = 1400,
        model_path: str | Path | None = None,
        model: SmartTurnV3Model | None = None,
        threads: int = 4,
        sync_mode: bool = False,
    ):
        self._model = model if model is not None else SmartTurnV3Model(model_path, threads=threads)
        self.model_path = self._model.model_path
        self.threads = self._model.threads
        self.threshold = float(threshold)
        self.min_quiet_ms = int(min_quiet_ms)
        self.check_start_ms = int(min(check_start_ms, min_quiet_ms))
        self.recheck_interval_ms = max(FRAME_MS, int(recheck_interval_ms))
        self.max_check_quiet_ms = None if max_check_quiet_ms is None else int(max_check_quiet_ms)
        self.dangling_hold_ms = int(dangling_hold_ms)
        self.backstop_ms = int(backstop_ms)
        self.sync_mode = bool(sync_mode)

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._closed = False
        self._gen_id = 0
        self._pending_job: tuple[int, int, bytes] | None = None
        self._in_flight = False
        self._last_scheduled_quiet_ms = -1
        self._last_scored_quiet_ms = -1
        self._prob: float | None = None
        self._step_ms: list[float] = []
        self._onnx_ms: list[float] = []
        self._fallback_frames: deque[bytes] = deque(maxlen=MAX_WINDOW_FRAMES)

        self._thread: threading.Thread | None = None
        if not self.sync_mode:
            self._thread = threading.Thread(
                target=self._worker_loop, name="smart-turn-v3", daemon=True
            )
            self._thread.start()

    def reset_turn(self) -> None:
        """Reset state at utterance start (non-blocking)."""
        with self._cond:
            self._gen_id += 1
            self._pending_job = None
            self._last_scheduled_quiet_ms = -1
            self._last_scored_quiet_ms = -1
            self._prob = None
            self._fallback_frames.clear()

    def push(self, pcm: bytes) -> None:
        """Accept one 20 ms int16 PCM frame from the audio thread (non-blocking)."""
        with self._lock:
            self._fallback_frames.append(pcm)

    def _worker_loop(self) -> None:
        while True:
            with self._cond:
                while not self._closed and self._pending_job is None:
                    self._cond.wait(timeout=0.2)
                if self._closed:
                    return
                job = self._pending_job
                self._pending_job = None
                self._in_flight = True

            assert job is not None
            gen_id, q_ms, pcm_bytes = job
            try:
                prob, total_ms, onnx_ms = self._model.predict_pcm(pcm_bytes)
            except Exception:
                with self._cond:
                    self._in_flight = False
                continue

            with self._cond:
                self._in_flight = False
                self._step_ms.append(total_ms)
                self._onnx_ms.append(onnx_ms)
                if gen_id == self._gen_id:
                    self._prob = prob
                    self._last_scored_quiet_ms = q_ms

    def _invalidate_quiet_stretch(self) -> None:
        with self._cond:
            if self._last_scheduled_quiet_ms >= 0 or self._prob is not None:
                self._gen_id += 1
                self._pending_job = None
                self._last_scheduled_quiet_ms = -1
                self._last_scored_quiet_ms = -1
                self._prob = None

    def _maybe_schedule(self, utterance: list[bytes], q_ms: int) -> None:
        if q_ms < self.check_start_ms:
            return
        if self.max_check_quiet_ms is not None and q_ms > self.max_check_quiet_ms:
            return
        with self._cond:
            if self._last_scheduled_quiet_ms >= 0 and (
                q_ms - self._last_scheduled_quiet_ms < self.recheck_interval_ms
            ):
                return
            frames = utterance[-MAX_WINDOW_FRAMES:] if utterance else list(self._fallback_frames)
            if not frames:
                return
            pcm_bytes = b"".join(frames)
            gen_id = self._gen_id
            self._last_scheduled_quiet_ms = q_ms
            if not self.sync_mode:
                self._pending_job = (gen_id, q_ms, pcm_bytes)
                self._cond.notify()
                return

        prob, total_ms, onnx_ms = self._model.predict_pcm(pcm_bytes)
        with self._cond:
            self._step_ms.append(total_ms)
            self._onnx_ms.append(onnx_ms)
            if gen_id == self._gen_id:
                self._prob = prob
                self._last_scored_quiet_ms = q_ms

    @property
    def turn_prob(self) -> float:
        with self._lock:
            return 0.0 if self._prob is None else self._prob

    @property
    def smart_turn_prob(self) -> float | None:
        with self._lock:
            return self._prob

    def __call__(
        self,
        utterance: list[bytes],
        quiet_frames: int,
        at: float,
        partial_text: str = "",
    ) -> bool:
        if quiet_frames <= 0:
            self._invalidate_quiet_stretch()
            return False

        q_ms = quiet_frames * FRAME_MS
        if q_ms >= self.backstop_ms:
            return True

        self._maybe_schedule(utterance, q_ms)

        with self._lock:
            prob = self._prob

        if q_ms >= self.min_quiet_ms and prob is not None and prob >= self.threshold:
            if (
                self.dangling_hold_ms > 0
                and ends_with_dangling_word(partial_text)
                and q_ms < self.dangling_hold_ms
            ):
                return False
            return True
        return False

    def stats(self) -> dict:
        with self._lock:
            s = list(self._step_ms)
            o = list(self._onnx_ms)
        return {
            "detector": self.name,
            "model": Path(self.model_path).name,
            "providers": list(self._model.providers),
            "threads": self.threads,
            "threshold": self.threshold,
            "min_quiet_ms": self.min_quiet_ms,
            "check_start_ms": self.check_start_ms,
            "recheck_interval_ms": self.recheck_interval_ms,
            "max_check_quiet_ms": self.max_check_quiet_ms,
            "dangling_hold_ms": self.dangling_hold_ms,
            "backstop_ms": self.backstop_ms,
            "steps": len(s),
            "step_ms_p50": _percentile(s, 0.50),
            "step_ms_p95": _percentile(s, 0.95),
            "onnx_ms_p50": _percentile(o, 0.50),
            "onnx_ms_p95": _percentile(o, 0.95),
        }

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=1.5)


def fuse_turn_end_decision(
    *,
    q_ms: int,
    sava_prob: float,
    smart_turn_prob: float | None,
    min_quiet_ms: int = 240,
    sava_threshold: float = 0.45,
    smart_turn_threshold: float = 0.50,
    rescue_smart_turn_threshold: float = 0.92,
    rescue_sava_threshold: float = 0.40,
    veto_hold_ms: int = 900,
    veto_sava_threshold: float = 0.70,
    backstop_ms: int = 1400,
) -> bool:
    """Pure decision rule for `SmartTurnSavaHybridDetector`.

    Endpoints immediately once `q_ms >= min_quiet_ms` when:
      1. Agreement: `sava_prob >= sava_threshold` AND `smart_turn_prob >= smart_turn_threshold`.
      2. High-confidence Smart Turn rescue: `smart_turn_prob >= rescue_smart_turn_threshold`
         AND `sava_prob >= rescue_sava_threshold` (rescues borderline SAVA misses on real
         boundaries without cutting mid-clause pauses where SAVA is near 0).
      3. Bounded veto release: if `q_ms >= veto_hold_ms` (> 850 ms S07 pause controls) AND
         `sava_prob >= veto_sava_threshold`, release a Smart Turn veto so long gaps (>= 1.0 s)
         do not wait all the way to `backstop_ms`.
      4. Hard backstop: `q_ms >= backstop_ms`.
    """
    if q_ms >= backstop_ms:
        return True
    if q_ms < min_quiet_ms or smart_turn_prob is None:
        return False
    if sava_prob >= sava_threshold and smart_turn_prob >= smart_turn_threshold:
        return True
    if (
        smart_turn_prob >= rescue_smart_turn_threshold
        and sava_prob >= rescue_sava_threshold
    ):
        return True
    if q_ms >= veto_hold_ms and sava_prob >= veto_sava_threshold:
        return True
    return False


class SmartTurnSavaHybridDetector:
    """Fused CPU-only SAVA streaming prosody + capped-tail Smart Turn v3 detector.

    Drop-in compatible with `expJ/call.py` (`reset_turn`, `push`, `__call__`, `stats`,
    `close`). Eliminates reliance on lagged Nemotron streaming partials by using Smart
    Turn v3's Whisper-tiny encoder directly on the raw audio at `check_start_ms` (200 ms)
    and one optional re-check (`320 ms`, capped at `max_check_quiet_ms=320`).
    """

    name = "smart_turn_v3_sava_hybrid"

    def __init__(
        self,
        *,
        sava_threshold: float = 0.45,
        smart_turn_threshold: float = 0.50,
        rescue_smart_turn_threshold: float = 0.92,
        rescue_sava_threshold: float = 0.40,
        min_quiet_ms: int = 240,
        check_start_ms: int = 200,
        recheck_interval_ms: int = 120,
        max_check_quiet_ms: int = 320,
        veto_hold_ms: int = 900,
        veto_sava_threshold: float = 0.70,
        backstop_ms: int = 1400,
        smart_turn_model_path: str | Path | None = None,
        smart_turn_model: SmartTurnV3Model | None = None,
        sava_weights_path: str | Path | None = None,
        smart_turn_threads: int = 4,
        sava_threads: int = 2,
        sync_mode: bool = False,
    ):
        if EXPM_SITE.is_dir() and str(EXPM_SITE) not in sys.path:
            sys.path.append(str(EXPM_SITE))
        import torch
        from inworld import sava

        wpath = Path(sava_weights_path) if sava_weights_path else find_sava_weights()
        if wpath is None or not wpath.is_file():
            raise RuntimeError("SAVA weights (sava.safetensors) not found")

        torch.set_num_threads(max(1, int(sava_threads)))
        self._sava = sava
        self.sava_weights_path = str(wpath)
        self._sava_model = sava.load(self.sava_weights_path)

        # Warm up SAVA synchronously
        warm = sava.Session(self._sava_model)
        warm.push(np.zeros(640, dtype=np.float32))
        self._sava_session = sava.Session(self._sava_model)

        self._smart_turn = SmartTurnV3Detector(
            threshold=smart_turn_threshold,
            min_quiet_ms=min_quiet_ms,
            check_start_ms=check_start_ms,
            recheck_interval_ms=recheck_interval_ms,
            max_check_quiet_ms=max_check_quiet_ms,
            backstop_ms=backstop_ms,
            model_path=smart_turn_model_path,
            model=smart_turn_model,
            threads=smart_turn_threads,
            sync_mode=sync_mode,
        )

        self.sava_threshold = float(sava_threshold)
        self.smart_turn_threshold = float(smart_turn_threshold)
        self.rescue_smart_turn_threshold = float(rescue_smart_turn_threshold)
        self.rescue_sava_threshold = float(rescue_sava_threshold)
        self.min_quiet_ms = int(min_quiet_ms)
        self.veto_hold_ms = int(veto_hold_ms)
        self.veto_sava_threshold = float(veto_sava_threshold)
        self.backstop_ms = int(backstop_ms)
        self.sync_mode = bool(sync_mode)

        self._sava_buf: list[bytes] = []
        self._sava_jobs: SimpleQueue = SimpleQueue()
        self._sava_lock = threading.Lock()
        self._sava_turn_prob = 0.0
        self._sava_speech_prob = 0.0
        self._sava_step_ms: list[float] = []
        self._closed = False

        self._sava_thread: threading.Thread | None = None
        if not self.sync_mode:
            self._sava_thread = threading.Thread(
                target=self._sava_loop, name="sava-hybrid-worker", daemon=True
            )
            self._sava_thread.start()

    def _run_sava_chunk(self, raw: bytes) -> None:
        wav = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        t0 = perf_counter()
        fr = self._sava_session.push(wav)
        dt_ms = (perf_counter() - t0) * 1000.0
        self._sava_step_ms.append(dt_ms)
        if len(fr.turn):
            tp = float(fr.turn[-1])
            sp = float(fr.speech[-1]) if len(fr.speech) else 0.0
            with self._sava_lock:
                self._sava_turn_prob = tp
                self._sava_speech_prob = sp

    def _sava_loop(self) -> None:
        while not self._closed:
            try:
                job = self._sava_jobs.get(timeout=0.2)
            except Empty:
                continue
            if job is _RESET:
                self._sava_session = self._sava.Session(self._sava_model)
                with self._sava_lock:
                    self._sava_turn_prob = 0.0
                    self._sava_speech_prob = 0.0
                continue
            chunks = [job]
            reset_after = False
            while len(chunks) < 8:
                try:
                    nxt = self._sava_jobs.get_nowait()
                except Empty:
                    break
                if nxt is _RESET:
                    reset_after = True
                    break
                chunks.append(nxt)
            self._run_sava_chunk(b"".join(chunks))
            if reset_after:
                self._sava_session = self._sava.Session(self._sava_model)
                with self._sava_lock:
                    self._sava_turn_prob = 0.0
                    self._sava_speech_prob = 0.0

    def reset_turn(self) -> None:
        self._sava_buf.clear()
        with self._sava_lock:
            self._sava_turn_prob = 0.0
            self._sava_speech_prob = 0.0
        if self.sync_mode:
            self._sava_session = self._sava.Session(self._sava_model)
        else:
            self._sava_jobs.put(_RESET)
        self._smart_turn.reset_turn()

    def push(self, pcm: bytes) -> None:
        self._smart_turn.push(pcm)
        self._sava_buf.append(pcm)
        if len(self._sava_buf) >= SAVA_STEP_FRAMES:
            chunk = b"".join(self._sava_buf[:SAVA_STEP_FRAMES])
            del self._sava_buf[:SAVA_STEP_FRAMES]
            if self.sync_mode:
                self._run_sava_chunk(chunk)
            else:
                self._sava_jobs.put(chunk)

    @property
    def sava_prob(self) -> float:
        with self._sava_lock:
            return self._sava_turn_prob

    @property
    def smart_turn_prob(self) -> float | None:
        return self._smart_turn.smart_turn_prob

    @property
    def turn_prob(self) -> float:
        sp = self.sava_prob
        st = self.smart_turn_prob
        return sp if st is None else min(sp, st)

    def __call__(
        self,
        utterance: list[bytes],
        quiet_frames: int,
        at: float,
        partial_text: str = "",
    ) -> bool:
        if quiet_frames <= 0:
            self._smart_turn._invalidate_quiet_stretch()
            return False

        q_ms = quiet_frames * FRAME_MS
        if q_ms >= self.backstop_ms:
            return True

        self._smart_turn._maybe_schedule(utterance, q_ms)

        return fuse_turn_end_decision(
            q_ms=q_ms,
            sava_prob=self.sava_prob,
            smart_turn_prob=self.smart_turn_prob,
            min_quiet_ms=self.min_quiet_ms,
            sava_threshold=self.sava_threshold,
            smart_turn_threshold=self.smart_turn_threshold,
            rescue_smart_turn_threshold=self.rescue_smart_turn_threshold,
            rescue_sava_threshold=self.rescue_sava_threshold,
            veto_hold_ms=self.veto_hold_ms,
            veto_sava_threshold=self.veto_sava_threshold,
            backstop_ms=self.backstop_ms,
        )

    def stats(self) -> dict:
        st = self._smart_turn.stats()
        s = list(self._sava_step_ms)
        return {
            "detector": self.name,
            "sava_threshold": self.sava_threshold,
            "smart_turn_threshold": self.smart_turn_threshold,
            "rescue_smart_turn_threshold": self.rescue_smart_turn_threshold,
            "rescue_sava_threshold": self.rescue_sava_threshold,
            "min_quiet_ms": self.min_quiet_ms,
            "veto_hold_ms": self.veto_hold_ms,
            "veto_sava_threshold": self.veto_sava_threshold,
            "backstop_ms": self.backstop_ms,
            "sava_steps": len(s),
            "sava_step_ms_p50": _percentile(s, 0.50),
            "sava_step_ms_p95": _percentile(s, 0.95),
            "smart_turn": st,
        }

    def close(self) -> None:
        self._closed = True
        if self._sava_thread is not None:
            self._sava_thread.join(timeout=1.5)
        self._smart_turn.close()


def make_turn_end(spec: str = "smart-turn-sava"):
    """Return `(end_frames, detector)` compatible with `expJ/turn_end.make_turn_end`."""
    if spec in ("smart-turn-sava", "hybrid", "st-sava"):
        return 70, SmartTurnSavaHybridDetector()
    if spec in ("smart-turn", "smart-turn-v3"):
        return 70, SmartTurnV3Detector()
    if spec in ("energy360", "360ms"):
        return 18, None
    if spec in ("energy700", "700ms"):
        return 35, None
    raise ValueError(f"Unknown expV turn-end mode: {spec}")
