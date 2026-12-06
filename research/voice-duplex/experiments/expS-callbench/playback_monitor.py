"""Causal external playback monitor for S04 figure-phase interventions.

Observes ONLY rendered 20 ms assistant PCM frames (zero peeking at arm internals,
text, or transcripts). Detects assistant speech onset and runs a fast non-blocking
causal word-span tracker on rendered PCM (or energy-cadence fallback) to trigger
S04 interventions at the 4 target phases:
  - `whole_number`: during the whole-number word of A's figure
  - `post_currency`: immediately after the currency unit (euros/dollars)
  - `cents`: during the cents words
  - `post_figure_200ms`: 200 ms after the complete figure ends

Realized overlap phase and offset are independently verified post-hoc by blind
forced alignment in `scorer.py`.
"""

from __future__ import annotations

import re
import threading
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
RATE = 16_000
FRAME_SAMPLES = 320
VOICED_RMS = 0.005

CURRENCY_WORDS = {"euro", "euros", "dollar", "dollars", "pound", "pounds", "€", "$", "£"}
CENTS_WORDS = {"cent", "cents", "penny", "pence"}
NUMBER_WORD_RE = re.compile(
    r"^(?:\d+|[€$£]\d.*|zero|one|two|three|four|five|six|seven|eight|nine|ten|"
    r"eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|"
    r"twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand)$"
)


class CausalPlaybackMonitor:
    """Non-blocking causal monitor observing rendered assistant PCM at 20 ms resolution."""

    def __init__(self, target_phase: str | None) -> None:
        self.target_phase = target_phase
        self._lock = threading.Lock()
        self._buf = bytearray()
        self._voiced_frames = 0
        self._speech_started_at: float | None = None
        self._triggered_at: float | None = None
        self._trigger_reason: str | None = None
        self._post_figure_fire_at: float | None = None
        self._closed = False
        self._parakeet = None
        self._worker_thread: threading.Thread | None = None
        self._last_checked_bytes = 0

        if target_phase is not None:
            self._init_tracker()

    def _init_tracker(self) -> None:
        """Load fast causal CPU word-timestamp tracker (Parakeet Unified Q8, ~33 ms/call) for monitor only."""
        p = REPO / "audio" / "moneo-voice-tests" / "models" / "parakeet-unified-en-0.6b" / "parakeet-unified-en-0.6b-Q8_0.gguf"
        if not p.is_file():
            return
        try:
            import transcribe_cpp as tc
            self._parakeet = tc.Model(str(p), backend="cpu")
        except Exception:
            self._parakeet = None

    def close(self) -> None:
        self._closed = True
        if self._worker_thread is not None and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=2.0)
        if self._parakeet is not None:
            try:
                self._parakeet.close()
            except Exception:
                pass
            self._parakeet = None

    def _scan_loop(self) -> None:
        if self._parakeet is None:
            return
        with self._parakeet.session(n_threads=2) as sess:
            import time
            while not self._closed:
                with self._lock:
                    if self._triggered_at is not None or self._post_figure_fire_at is not None:
                        return
                    n_bytes = len(self._buf)
                    if n_bytes - self._last_checked_bytes < FRAME_SAMPLES * 2 * 5:  # every ~100 ms new audio
                        pcm_copy = None
                    else:
                        pcm_copy = bytes(self._buf)
                        self._last_checked_bytes = n_bytes
                        started_at = self._speech_started_at
                if pcm_copy is None:
                    time.sleep(0.02)
                    continue
                x = np.frombuffer(pcm_copy, dtype="<i2").astype(np.float32) / 32768.0
                try:
                    res = sess.run(x, language="en", timestamps="word")
                except Exception:
                    continue
                words = [re.sub(r"[^a-z0-9€$£]", "", w.text.lower()) for w in (res.words or [])]
                if not words:
                    continue
                hit = self._check_phase(words)
                if hit is not None:
                    now = time.perf_counter()
                    with self._lock:
                        if self._triggered_at is None:
                            if self.target_phase == "post_figure_200ms":
                                self._post_figure_fire_at = now + 0.200
                                self._trigger_reason = f"causal_words:{hit}+200ms"
                            else:
                                self._triggered_at = now
                                self._trigger_reason = f"causal_words:{hit}"
                    return

    def _check_phase(self, words: list[str]) -> str | None:
        has_num = any(NUMBER_WORD_RE.match(w) for w in words)
        has_curr = any(w in CURRENCY_WORDS or w.startswith(("€", "$", "£")) for w in words)
        has_cents = any(w in CENTS_WORDS for w in words)
        # Also detect compact decimal like "5240" or number after currency
        curr_idx = next((i for i, w in enumerate(words) if w in CURRENCY_WORDS), None)
        has_post_curr_num = curr_idx is not None and any(NUMBER_WORD_RE.match(w) for w in words[curr_idx + 1 :])

        if self.target_phase == "whole_number":
            return "whole_number" if has_num else None
        if self.target_phase == "post_currency":
            return "post_currency" if (has_num and has_curr) else None
        if self.target_phase == "cents":
            return "cents" if (has_curr and (has_post_curr_num or has_cents)) else None
        if self.target_phase == "post_figure_200ms":
            return "post_figure" if (has_curr and has_cents) else None
        return None

    def push_frame(self, out_pcm: bytes, at: float) -> bool:
        """Observe one 20 ms rendered assistant PCM frame. Returns True once when phase triggers."""
        if self.target_phase is None:
            return False
        samples = np.frombuffer(out_pcm, dtype="<i2").astype(np.float32) / 32768.0
        rms = float(np.sqrt(np.mean(samples ** 2)))
        with self._lock:
            if self._speech_started_at is None:
                if rms >= VOICED_RMS:
                    self._voiced_frames += 1
                    if self._voiced_frames >= 2:
                        self._speech_started_at = at
                        self._buf.extend(out_pcm)
                        if self._parakeet is not None and self._worker_thread is None:
                            self._worker_thread = threading.Thread(target=self._scan_loop, daemon=True)
                            self._worker_thread.start()
                else:
                    self._voiced_frames = 0
                return False

            self._buf.extend(out_pcm)
            if self._post_figure_fire_at is not None and at >= self._post_figure_fire_at and self._triggered_at is None:
                self._triggered_at = at
                return True
            if self._triggered_at is not None:
                return True

            # Dev-calibrated causal fallback offsets from speech onset if word tracker unavailable
            if self._parakeet is None:
                elapsed = at - self._speech_started_at
                offsets = {
                    "whole_number": 1.65,
                    "post_currency": 2.45,
                    "cents": 2.95,
                    "post_figure_200ms": 3.60,
                }
                if elapsed >= offsets.get(self.target_phase, 2.0):
                    self._triggered_at = at
                    self._trigger_reason = f"causal_offset:{elapsed:.3f}s"
                    return True
            return False

    def info(self) -> dict[str, Any]:
        with self._lock:
            return {
                "target_phase": self.target_phase,
                "speech_started_at": self._speech_started_at,
                "triggered_at": self._triggered_at,
                "trigger_reason": self._trigger_reason,
            }
