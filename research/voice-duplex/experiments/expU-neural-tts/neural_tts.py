"""Drop-in streaming neural TTS adapters for Moneo Voice Lab (expU).

Matches `expJ-live-call/tts_engines.py`'s `SapiTTS` / `PhononStreamingTTS` interface:
  - `engine(text) -> bytes`                 (16 kHz mono int16 PCM, trimmed)
  - `engine.stream(text) -> Iterator[bytes]`(streaming 16 kHz mono int16 PCM chunks)
  - `engine.timed_stream(text) -> (bytes, ttfa_ms, total_synth_ms)`
  - `engine.close() -> None`

All engines run 100% on CPU (0 MiB GPU VRAM) and apply deterministic
`financial_verbalizer` preprocessing by default so neural TTS models never
guess how to read numeric strings like `$160.16`, `€140.90`, or `€1,245.60`.

Engines:
  - `PocketStreamingTTS`: Kyutai Pocket TTS 100M (MIT), true 80 ms incremental
    streaming on CPU with native `stop: threading.Event` barge-in cancellation
    and optional dynamic INT8 quantization (`quantize=True`, ~90 ms TTFA, ~0.30 RTF).
  - `KokoroOnnxTTS`: Kokoro-82M ONNX (Apache 2.0), CPUExecutionProvider ONNX Runtime
    (INT8 or FP32) with clause-chunked streaming and instant barge-in cancellation.
  - `SapiTTS`: Windows SAPI 5 (`Microsoft Zira Desktop`) blocking control.
"""

from __future__ import annotations

from pathlib import Path
import re
import sys
import threading
from time import perf_counter
from typing import Iterator
import warnings

import numpy as np
from scipy.signal import firwin, lfilter, lfilter_zi

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
EXPU_AUDIO = REPO / "audio" / "experiments" / "expU"
EXPU_MODELS = EXPU_AUDIO / "models"
EXPU_VENV_SITE = EXPU_AUDIO / "venv-tts" / "Lib" / "site-packages"

if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from financial_verbalizer import VerbalizedReply, verbalize_financial_text  # noqa: E402

RATE_OUT = 16_000
FRAME_MS = 20
FRAME_SAMPLES = RATE_OUT * FRAME_MS // 1000  # 320 samples = 640 bytes
SEALED_CALLBENCH_VOICES = frozenset({"marius", "cosette"})


def _ensure_expu_site() -> None:
    if EXPU_VENV_SITE.is_dir() and str(EXPU_VENV_SITE) not in sys.path:
        sys.path.append(str(EXPU_VENV_SITE))


def _trim_pcm_i16(pcm: np.ndarray, thr: int = 128) -> np.ndarray:
    nz = np.flatnonzero(np.abs(pcm.astype(np.int32)) >= thr)
    if nz.size == 0:
        return pcm
    return pcm[int(nz[0]) : int(nz[-1]) + 1]


def _float_to_pcm_i16(wav: np.ndarray) -> np.ndarray:
    return np.clip(np.round(wav * 32767.0), -32768, 32767).astype("<i2")


class StreamingResampler24kTo16k:
    """Stateful click-free 24 kHz -> 16 kHz (2/3 ratio) streaming FIR resampler.

    Operates at 48 kHz intermediate rate (upsample by 2, lowpass FIR @ 7.4 kHz,
    downsample by 3). Preserves exact filter state and phase across arbitrary
    streaming chunk sizes with only 0.5 ms group delay.
    """

    def __init__(self, taps: int = 49) -> None:
        self._h = (2.0 * firwin(taps, 7_400.0 / 24_000.0, window=("kaiser", 5.0))).astype(np.float32)
        self._zi_template = np.zeros(len(self._h) - 1, dtype=np.float32)
        self.reset()

    def reset(self) -> None:
        self._zi = self._zi_template.copy()
        self._phase = 0

    def process(self, chunk_24k: np.ndarray) -> np.ndarray:
        x = np.asarray(chunk_24k, dtype=np.float32).reshape(-1)
        if x.size == 0:
            return np.empty(0, dtype=np.float32)
        up = np.zeros(x.size * 2, dtype=np.float32)
        up[0::2] = x
        y, self._zi = lfilter(self._h, [1.0], up, zi=self._zi)
        out = y[self._phase :: 3].astype(np.float32, copy=False)
        self._phase = (self._phase - (y.size % 3)) % 3
        return out

    def flush(self) -> np.ndarray:
        # Drain remaining filter tail (taps // 2 zeros at 48 kHz -> half as many at 24 kHz)
        pad = np.zeros(len(self._h) // 4 + 2, dtype=np.float32)
        return self.process(pad)


def _split_clauses_for_streaming(text: str) -> list[str]:
    """Split a financial utterance into 1-2+ short natural clauses for low-TTFA chunked synthesis.

    Example:
      "Utilities in October: one hundred sixty dollars and sixteen cents."
      -> ["Utilities in October:", "one hundred sixty dollars and sixteen cents."]
      "Sorry, Utilities in October: one hundred sixty dollars and sixteen cents."
      -> ["Sorry, Utilities in October:", "one hundred sixty dollars and sixteen cents."]
    """
    s = text.strip()
    if not s:
        return []
    # Prefer splitting on sentence boundaries (. ! ? ;) or colon (label: figure)
    parts = re.split(r"(?<=[:.!?;])\s+", s)
    clauses = [p.strip() for p in parts if p and p.strip()]
    if len(clauses) <= 1 and len(s) > 48:
        # Fallback: split on first comma if long single-sentence reply
        idx = s.find(", ")
        if 8 <= idx <= len(s) - 12:
            clauses = [s[: idx + 1].strip(), s[idx + 2 :].strip()]
    return clauses


def _iter_framed_chunks(
    pcm: np.ndarray,
    *,
    frame_samples: int | None,
    stop_event: threading.Event | None,
) -> Iterator[bytes]:
    if pcm.size == 0:
        return
    if frame_samples is None or frame_samples <= 0:
        if stop_event is not None and stop_event.is_set():
            return
        yield pcm.tobytes()
        return
    for i in range(0, pcm.size, frame_samples):
        if stop_event is not None and stop_event.is_set():
            return
        yield pcm[i : i + frame_samples].tobytes()


class SapiTTS:
    """Incumbent Windows SAPI 5 blocking synthesizer (16 kHz mono int16 PCM)."""

    name = "sapi"

    def __init__(
        self,
        voice_name: str = "Microsoft Zira Desktop",
        *,
        verbalize: bool = False,
        include_and_in_hundreds: bool = False,
        replace_label_colon: str | None = None,
    ) -> None:
        self.voice_name = voice_name
        self.verbalize = verbalize
        self.include_and_in_hundreds = include_and_in_hundreds
        self.replace_label_colon = replace_label_colon
        self.last_verbalized: VerbalizedReply | None = None

    def _prepare(self, text: str) -> str:
        vr = verbalize_financial_text(
            text,
            include_and_in_hundreds=self.include_and_in_hundreds,
            replace_label_colon=self.replace_label_colon,
        )
        self.last_verbalized = vr
        return vr.spoken_text if self.verbalize else text

    def __call__(self, text: str) -> bytes:
        import pythoncom
        from win32com.client import Dispatch

        spoken = self._prepare(text)
        pythoncom.CoInitialize()
        voice = stream = fmt = None
        try:
            voice = Dispatch("SAPI.SpVoice")
            voice.Voice = voice.GetVoices(f"Name={self.voice_name}").Item(0)
            stream = Dispatch("SAPI.SpMemoryStream")
            fmt = Dispatch("SAPI.SpAudioFormat")
            fmt.Type = 18  # SAFT16kHz16BitMono
            stream.Format = fmt
            voice.AllowAudioOutputFormatChangesOnNextSet = False
            voice.AudioOutputStream = stream
            voice.Speak(spoken)
            pcm = np.frombuffer(bytes(stream.GetData()), dtype="<i2")
            trimmed = _trim_pcm_i16(pcm)
            if trimmed.size == 0:
                raise RuntimeError("SAPI returned silent audio")
            return trimmed.tobytes()
        finally:
            voice = stream = fmt = None
            pythoncom.CoUninitialize()

    def stream(
        self,
        text: str,
        *,
        stop_event: threading.Event | None = None,
        frame_ms: int | None = None,
    ) -> Iterator[bytes]:
        if stop_event is not None and stop_event.is_set():
            return
        pcm = np.frombuffer(self(text), dtype="<i2")
        f_samps = (RATE_OUT * frame_ms // 1000) if frame_ms else None
        yield from _iter_framed_chunks(pcm, frame_samples=f_samps, stop_event=stop_event)

    def timed_stream(self, text: str) -> tuple[bytes, float, float]:
        t0 = perf_counter()
        pcm = self(text)
        tot_ms = round((perf_counter() - t0) * 1000.0, 1)
        return pcm, tot_ms, tot_ms

    def close(self) -> None:
        return


class PocketStreamingTTS:
    """Kyutai Pocket TTS 100M (MIT) true incremental streaming CPU synthesizer.

    Emits 16 kHz mono int16 PCM (resampled click-free from native 24 kHz) in
    80 ms streaming increments with native `stop_event` barge-in cancellation.
    """

    name = "pocket_tts"

    def __init__(
        self,
        voice: str = "azelma",
        *,
        quantize: bool = True,
        threads: int = 4,
        seed: int | None = 42,
        verbalize: bool = True,
        include_and_in_hundreds: bool = True,
        replace_label_colon: str | None = None,
        allow_sealed_voices: bool = False,
        warmup: bool = True,
    ) -> None:
        if not allow_sealed_voices and voice.lower() in SEALED_CALLBENCH_VOICES:
            raise ValueError(
                f"Voice {voice!r} is reserved for sealed CallBench callers; choose e.g. 'azelma' or 'fantine'."
            )
        _ensure_expu_site()
        import torch
        from pocket_tts import TTSModel

        self.voice = voice
        self.quantize = bool(quantize)
        self.threads = int(threads)
        self.seed = seed
        self.verbalize = bool(verbalize)
        self.include_and_in_hundreds = bool(include_and_in_hundreds)
        self.replace_label_colon = replace_label_colon
        self.last_verbalized: VerbalizedReply | None = None
        self.name = "pocket_int8" if self.quantize else "pocket_fp32"

        torch.set_num_threads(self.threads)
        self._torch = torch
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            warnings.simplefilter("ignore", DeprecationWarning)
            self._model = TTSModel.load_model(language="english", quantize=self.quantize)
        self._sr = int(self._model.sample_rate)
        if self._sr != 24_000:
            raise RuntimeError(f"Expected Pocket TTS 24 kHz sample rate, got {self._sr}")
        self._voice_state = self._model.get_state_for_audio_prompt(self.voice)
        self._resampler = StreamingResampler24kTo16k()
        self._lock = threading.Lock()

        if warmup:
            for _ in self.stream("Ready."):
                pass

    def _prepare(self, text: str) -> str:
        vr = verbalize_financial_text(
            text,
            include_and_in_hundreds=self.include_and_in_hundreds,
            replace_label_colon=self.replace_label_colon,
        )
        self.last_verbalized = vr
        return vr.spoken_text if self.verbalize else text

    def stream(
        self,
        text: str,
        *,
        stop_event: threading.Event | None = None,
        frame_ms: int | None = None,
    ) -> Iterator[bytes]:
        """Yield 16 kHz mono int16 PCM chunks as Pocket TTS generates 80 ms frames."""
        spoken = self._prepare(text)
        if not spoken:
            return
        f_samps = (RATE_OUT * frame_ms // 1000) if frame_ms else None
        started = False
        with self._lock:
            self._torch.set_num_threads(self.threads)
            if self.seed is not None:
                self._torch.manual_seed(self.seed)
            self._resampler.reset()
            gen = self._model.generate_audio_stream(
                self._voice_state,
                spoken,
                copy_state=True,
                stop=stop_event,
            )
            try:
                for chunk_t in gen:
                    if stop_event is not None and stop_event.is_set():
                        return
                    w24 = chunk_t.detach().cpu().numpy().astype(np.float32, copy=False).reshape(-1)
                    if w24.size == 0:
                        continue
                    w16 = self._resampler.process(w24)
                    if w16.size == 0:
                        continue
                    pcm = _float_to_pcm_i16(w16)
                    if not started:
                        nz = np.flatnonzero(np.abs(pcm.astype(np.int32)) >= 128)
                        if nz.size == 0:
                            continue
                        pcm = pcm[int(nz[0]) :]
                        started = True
                    yield from _iter_framed_chunks(pcm, frame_samples=f_samps, stop_event=stop_event)
                # Flush resampler tail if not cut
                if started and (stop_event is None or not stop_event.is_set()):
                    tail = self._resampler.flush()
                    if tail.size:
                        yield from _iter_framed_chunks(
                            _float_to_pcm_i16(tail),
                            frame_samples=f_samps,
                            stop_event=stop_event,
                        )
            finally:
                if hasattr(gen, "close"):
                    gen.close()

    def __call__(self, text: str) -> bytes:
        parts = list(self.stream(text))
        if not parts:
            raise RuntimeError("PocketStreamingTTS returned empty audio")
        raw = np.frombuffer(b"".join(parts), dtype="<i2")
        return _trim_pcm_i16(raw).tobytes()

    def timed_stream(self, text: str) -> tuple[bytes, float, float]:
        """Return (trimmed_16k_pcm, ttfa_ms, total_synth_ms)."""
        t0 = perf_counter()
        first_ms: float | None = None
        parts: list[bytes] = []
        for chunk in self.stream(text):
            if first_ms is None:
                first_ms = (perf_counter() - t0) * 1000.0
            parts.append(chunk)
        tot_ms = (perf_counter() - t0) * 1000.0
        if not parts:
            raise RuntimeError("PocketStreamingTTS returned empty audio")
        raw = np.frombuffer(b"".join(parts), dtype="<i2")
        trimmed = _trim_pcm_i16(raw).tobytes()
        return trimmed, round(first_ms if first_ms is not None else tot_ms, 1), round(tot_ms, 1)

    def close(self) -> None:
        return


class KokoroOnnxTTS:
    """Kokoro-82M ONNX (Apache 2.0) CPU synthesizer with clause-chunked streaming.

    Runs strictly on ONNX Runtime `CPUExecutionProvider` (0 MiB GPU VRAM).
    Emits 16 kHz mono int16 PCM (click-free 24 kHz -> 16 kHz FIR resampling).
    """

    name = "kokoro_onnx"

    def __init__(
        self,
        voice: str = "af_heart",
        *,
        quantized: bool = True,
        model_path: str | Path | None = None,
        voices_path: str | Path | None = None,
        speed: float = 1.0,
        lang: str = "en-us",
        threads: int = 4,
        clause_streaming: bool = True,
        clause_pause_ms: int = 80,
        verbalize: bool = True,
        include_and_in_hundreds: bool = False,
        replace_label_colon: str | None = None,
        warmup: bool = True,
    ) -> None:
        _ensure_expu_site()
        import onnxruntime as ort
        from kokoro_onnx import Kokoro

        self.voice = voice
        self.quantized = bool(quantized)
        self.speed = float(speed)
        self.lang = lang
        self.threads = int(threads)
        self.clause_streaming = bool(clause_streaming)
        self.clause_pause_ms = int(clause_pause_ms)
        self.verbalize = bool(verbalize)
        self.include_and_in_hundreds = bool(include_and_in_hundreds)
        self.replace_label_colon = replace_label_colon
        self.last_verbalized: VerbalizedReply | None = None
        self.name = "kokoro_int8" if self.quantized else "kokoro_fp32"

        m_path = Path(model_path) if model_path else (
            EXPU_MODELS / ("kokoro-v1.0.int8.onnx" if self.quantized else "kokoro-v1.0.onnx")
        )
        v_path = Path(voices_path) if voices_path else (EXPU_MODELS / "voices-v1.0.bin")
        if not m_path.is_file():
            raise FileNotFoundError(f"Kokoro ONNX model not found: {m_path}")
        if not v_path.is_file():
            raise FileNotFoundError(f"Kokoro voices file not found: {v_path}")
        self.model_path = m_path
        self.voices_path = v_path

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = self.threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._session = ort.InferenceSession(
            str(m_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self._kokoro = Kokoro.from_session(self._session, str(v_path))
        self._resampler = StreamingResampler24kTo16k()
        self._lock = threading.Lock()

        if warmup:
            self._kokoro.create("Ready.", voice=self.voice, speed=self.speed, lang=self.lang)

    def _prepare(self, text: str) -> str:
        vr = verbalize_financial_text(
            text,
            include_and_in_hundreds=self.include_and_in_hundreds,
            replace_label_colon=self.replace_label_colon,
        )
        self.last_verbalized = vr
        return vr.spoken_text if self.verbalize else text

    def stream(
        self,
        text: str,
        *,
        stop_event: threading.Event | None = None,
        frame_ms: int | None = None,
    ) -> Iterator[bytes]:
        """Yield 16 kHz mono int16 PCM chunks (clause-chunked when `clause_streaming=True`)."""
        spoken = self._prepare(text)
        if not spoken:
            return
        clauses = _split_clauses_for_streaming(spoken) if self.clause_streaming else [spoken]
        f_samps = (RATE_OUT * frame_ms // 1000) if frame_ms else None
        pause_samps = int(RATE_OUT * self.clause_pause_ms / 1000) if self.clause_pause_ms > 0 else 0

        with self._lock:
            for c_idx, clause in enumerate(clauses):
                if stop_event is not None and stop_event.is_set():
                    return
                wav24, sr = self._kokoro.create(
                    clause,
                    voice=self.voice,
                    speed=self.speed,
                    lang=self.lang,
                    trim=True,
                )
                if sr != 24_000:
                    raise RuntimeError(f"Expected Kokoro 24 kHz sample rate, got {sr}")
                self._resampler.reset()
                w16 = np.concatenate([self._resampler.process(wav24), self._resampler.flush()])
                pcm = _trim_pcm_i16(_float_to_pcm_i16(w16))
                if pcm.size == 0:
                    continue
                if c_idx > 0 and pause_samps > 0:
                    gap = np.zeros(pause_samps, dtype="<i2")
                    yield from _iter_framed_chunks(gap, frame_samples=f_samps, stop_event=stop_event)
                yield from _iter_framed_chunks(pcm, frame_samples=f_samps, stop_event=stop_event)

    def __call__(self, text: str) -> bytes:
        parts = list(self.stream(text))
        if not parts:
            raise RuntimeError("KokoroOnnxTTS returned empty audio")
        raw = np.frombuffer(b"".join(parts), dtype="<i2")
        return _trim_pcm_i16(raw).tobytes()

    def timed_stream(self, text: str) -> tuple[bytes, float, float]:
        """Return (trimmed_16k_pcm, ttfa_ms, total_synth_ms)."""
        t0 = perf_counter()
        first_ms: float | None = None
        parts: list[bytes] = []
        for chunk in self.stream(text):
            if first_ms is None:
                first_ms = (perf_counter() - t0) * 1000.0
            parts.append(chunk)
        tot_ms = (perf_counter() - t0) * 1000.0
        if not parts:
            raise RuntimeError("KokoroOnnxTTS returned empty audio")
        raw = np.frombuffer(b"".join(parts), dtype="<i2")
        trimmed = _trim_pcm_i16(raw).tobytes()
        return trimmed, round(first_ms if first_ms is not None else tot_ms, 1), round(tot_ms, 1)

    def close(self) -> None:
        return


def make_neural_tts(name: str = "pocket_int8", **kwargs):
    """Factory returning a drop-in TTS engine matching `expJ-live-call/tts_engines.py`."""
    key = name.lower().strip()
    if key == "sapi":
        return SapiTTS(**kwargs)
    if key in ("pocket", "pocket_tts", "pocket_int8"):
        kwargs.setdefault("quantize", True)
        kwargs.setdefault("replace_label_colon", ", ")
        return PocketStreamingTTS(**kwargs)
    if key == "pocket_fp32":
        kwargs["quantize"] = False
        return PocketStreamingTTS(**kwargs)
    if key in ("kokoro", "kokoro_onnx", "kokoro_int8"):
        kwargs.setdefault("quantized", True)
        return KokoroOnnxTTS(**kwargs)
    if key == "kokoro_fp32":
        kwargs["quantized"] = False
        return KokoroOnnxTTS(**kwargs)
    raise ValueError(f"Unknown neural TTS engine: {name!r}")
