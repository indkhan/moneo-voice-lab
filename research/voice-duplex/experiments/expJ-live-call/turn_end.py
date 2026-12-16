"""Pluggable turn-end detectors for expJ / SessionCall (Plan item 6).

Default winner (`sava`): Inworld SAVA (51 MB neural streaming turn-end model, CPU-only, 0 MiB GPU)
running on a dedicated non-blocking worker thread (40 ms frames, ~8 ms p50 / ~14 ms p95 on CPU),
gated by >= 260 ms silence, P(turn) >= 0.55, a zero-cost dangling-word guard on Nemotron's live
partial transcript (< 750 ms), and a 1,400 ms silence backstop.

Also supports fixed-silence controls (`energy360`, `energy700`) via `make_turn_end(spec)`.
"""

from __future__ import annotations

from pathlib import Path
from queue import Empty, SimpleQueue
import re
import sys
import threading
from time import perf_counter

import numpy as np

from call import FRAME_MS

REPO = Path(__file__).resolve().parents[4]
EXPM_SITE = REPO / "audio" / "experiments" / "expM" / "venv" / "Lib" / "site-packages"
SAVA_SNAPSHOT_ROOT = Path.home() / ".cache" / "huggingface" / "hub" / "models--inworld--sava" / "snapshots"

STEP_FRAMES = 2  # 2 x 20 ms = 40 ms SAVA frame
_RESET = object()

HARD_INCOMPLETE_WORDS = frozenset({
    "i", "you", "we", "they", "he", "she",
    "on", "at", "in", "for", "to", "from", "of", "the", "a", "an", "my", "your",
    "did", "do", "does", "is", "are", "was", "were", "have", "has", "can", "could", "would", "should",
    "spend", "spent", "paid", "pay", "transfer", "send", "move", "check", "show", "tell",
    "and", "or", "but", "about", "with", "into", "how", "what", "where", "which", "when", "much",
})


SAVA_LOCAL_WEIGHTS = REPO / "audio" / "experiments" / "expM" / "hf" / "inworld_sava" / "sava.safetensors"


def _find_sava_weights() -> Path | None:
    if SAVA_LOCAL_WEIGHTS.is_file():
        return SAVA_LOCAL_WEIGHTS
    if SAVA_SNAPSHOT_ROOT.is_dir():
        for p in sorted(SAVA_SNAPSHOT_ROOT.glob("*/sava.safetensors")):
            if p.is_file():
                return p
    return None


def _ends_with_dangling_word(partial: str) -> bool:
    if not partial:
        return False
    words = re.findall(r"[a-z]+", partial.lower())
    # Because Nemotron streams in ~1.12 s chunks, a longer complete utterance's lagged partial
    # can momentarily end on a preposition ("...groceries in" while "November" is still buffered).
    # Restrict the lexical veto to short early fragments (<= 5 words) where a mid-clause pause
    # can fool SAVA's prosody head without delaying longer complete requests past a 400 ms gap.
    return bool(words) and len(words) <= 5 and words[-1] in HARD_INCOMPLETE_WORDS


class SavaTurnEndDetector:
    """Non-blocking streaming Inworld SAVA turn-end detector + live-partial dangling-word guard."""

    name = "sava_partial_cpu"

    def __init__(
        self,
        *,
        threshold: float = 0.55,
        min_quiet_ms: int = 260,
        dangling_hold_ms: int = 750,
        backstop_ms: int = 1400,
        weights_path: str | Path | None = None,
        threads: int = 2,
    ):
        if EXPM_SITE.is_dir() and str(EXPM_SITE) not in sys.path:
            sys.path.append(str(EXPM_SITE))
        import torch
        from inworld import sava

        wpath = Path(weights_path) if weights_path else _find_sava_weights()
        if wpath is None or not wpath.is_file():
            raise RuntimeError(f"SAVA weights not found under {SAVA_SNAPSHOT_ROOT}")

        torch.set_num_threads(max(1, int(threads)))
        self._sava = sava
        self.weights_path = str(wpath)
        self.model = sava.load(self.weights_path)
        self.threshold = float(threshold)
        self.min_quiet_ms = int(min_quiet_ms)
        self.dangling_hold_ms = int(dangling_hold_ms)
        self.backstop_ms = int(backstop_ms)

        self._buf: list[bytes] = []
        self._jobs: SimpleQueue = SimpleQueue()
        self._lock = threading.Lock()
        self._turn_prob = 0.0
        self._speech_prob = 0.0
        self._step_ms: list[float] = []
        self._closed = False

        # Warm up once synchronously before starting worker
        warm = sava.Session(self.model)
        warm.push(np.zeros(640, dtype=np.float32))
        self._session = sava.Session(self.model)

        self._thread = threading.Thread(target=self._run, name="sava-turn-end", daemon=True)
        self._thread.start()

    def reset_turn(self) -> None:
        """Reset streaming state at utterance start (non-blocking)."""
        self._buf.clear()
        with self._lock:
            self._turn_prob = 0.0
            self._speech_prob = 0.0
        self._jobs.put(_RESET)

    def push(self, pcm: bytes) -> None:
        """Push one 20 ms int16 PCM frame from the audio thread (non-blocking)."""
        self._buf.append(pcm)
        if len(self._buf) >= STEP_FRAMES:
            chunk = b"".join(self._buf[:STEP_FRAMES])
            del self._buf[:STEP_FRAMES]
            self._jobs.put(chunk)

    def _run(self) -> None:
        while not self._closed:
            try:
                job = self._jobs.get(timeout=0.2)
            except Empty:
                continue
            if job is _RESET:
                self._session = self._sava.Session(self.model)
                with self._lock:
                    self._turn_prob = 0.0
                    self._speech_prob = 0.0
                continue
            # Coalesce backlog chunks if worker ever falls behind, stopping at any RESET marker
            chunks = [job]
            reset_after = False
            while len(chunks) < 8:
                try:
                    nxt = self._jobs.get_nowait()
                except Empty:
                    break
                if nxt is _RESET:
                    reset_after = True
                    break
                chunks.append(nxt)
            raw = b"".join(chunks)
            wav = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
            t0 = perf_counter()
            fr = self._session.push(wav)
            dt_ms = (perf_counter() - t0) * 1000.0
            self._step_ms.append(dt_ms)
            if len(fr.turn):
                tp = float(fr.turn[-1])
                sp = float(fr.speech[-1]) if len(fr.speech) else 0.0
                with self._lock:
                    self._turn_prob = tp
                    self._speech_prob = sp
            if reset_after:
                self._session = self._sava.Session(self.model)
                with self._lock:
                    self._turn_prob = 0.0
                    self._speech_prob = 0.0

    @property
    def turn_prob(self) -> float:
        with self._lock:
            return self._turn_prob

    def __call__(self, utterance: list[bytes], quiet_frames: int, at: float, partial_text: str = "") -> bool:
        q_ms = quiet_frames * FRAME_MS
        if q_ms >= self.backstop_ms:
            return True
        if q_ms >= self.min_quiet_ms and self.turn_prob >= self.threshold:
            if not _ends_with_dangling_word(partial_text) or q_ms >= self.dangling_hold_ms:
                return True
        return False

    def stats(self) -> dict:
        s = sorted(self._step_ms)
        p50 = round(float(s[len(s) // 2]), 2) if s else None
        p95 = round(float(s[min(len(s) - 1, int(len(s) * 0.95))]), 2) if s else None
        return {
            "detector": self.name,
            "threshold": self.threshold,
            "min_quiet_ms": self.min_quiet_ms,
            "dangling_hold_ms": self.dangling_hold_ms,
            "backstop_ms": self.backstop_ms,
            "steps": len(s),
            "step_ms_p50": p50,
            "step_ms_p95": p95,
        }

    def close(self) -> None:
        self._closed = True
        self._thread.join(timeout=1.5)


def make_turn_end(spec: str = "sava"):
    """Return `(end_frames, turn_end_fn)` for the requested turn-end strategy."""
    if spec in ("smart-turn-sava", "st-sava", "hybrid"):
        expv_dir = Path(__file__).resolve().parents[1] / "expV-turn-end"
        if str(expv_dir) not in sys.path:
            sys.path.insert(0, str(expv_dir))
        from smart_turn_v3 import SmartTurnSavaHybridDetector

        return 70, SmartTurnSavaHybridDetector(sava_weights_path=_find_sava_weights())
    if spec in ("smart-turn", "smart-turn-v3"):
        expv_dir = Path(__file__).resolve().parents[1] / "expV-turn-end"
        if str(expv_dir) not in sys.path:
            sys.path.insert(0, str(expv_dir))
        from smart_turn_v3 import SmartTurnV3Detector

        return 70, SmartTurnV3Detector()
    if spec in ("sava", "sava-partial"):
        return 70, SavaTurnEndDetector(threshold=0.45, min_quiet_ms=240, dangling_hold_ms=750, backstop_ms=1400)
    if spec in ("energy360", "360ms"):
        return 18, None
    if spec in ("energy700", "700ms"):
        return 35, None
    raise ValueError(f"Unknown turn-end mode: {spec}")
