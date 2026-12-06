"""CallBench v0 Arm Interface and Backend Contract.

Defines the minimal, clean interface that BOTH the current expJ baseline (`ExpJBaselineArm`)
and the new integrated call (Plan item 4: `SessionCall` + `expL` `LiveSession`) implement
to plug directly into `runner.py`.

`CallBenchBackend` implements `expL-session-engine/protocol.py`'s `Backend` contract
(`capabilities`, `connect`, `submit`, `cancel`, `revise`) plus `poll(at)` and schema-only
`ledger.ontology()` (never exposing gold amounts, scripts, or triggers).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Protocol, runtime_checkable


@dataclass(frozen=True)
class CallContext:
    """Per-call runtime context passed to `arm.start_call(ctx)`.

    Exposes ONLY what a real system is allowed to observe:
    - `call_id`: opaque identifier
    - `sample_rate`: 16000 Hz
    - `frame_ms`: 20 ms (320 samples / 640 bytes int16 LE mono)
    - `backend`: deterministic `CallBenchBackend` (expL `protocol.Backend` compatible)
    - `ontology`: schema-only metadata (`categories`, `periods`, `accounts`, `currencies`, `default_currency`)
    - `initial_ledger_version`: starting ledger snapshot version (`1`)

    NEVER exposes gold transcripts, gold task IDs, expected amounts, or intervention triggers.
    """

    call_id: str
    sample_rate: int
    frame_ms: int
    backend: Any
    ontology: dict[str, Any]
    initial_ledger_version: int = 1


@runtime_checkable
class CallBenchArm(Protocol):
    """Contract implemented by every local arm evaluated on CallBench v0."""

    arm_id: str
    metadata: dict[str, Any]

    def start_call(self, ctx: CallContext) -> None:
        """Initialize fresh per-call session state for one call."""
        ...

    def step(self, mic_pcm: bytes, at: float) -> bytes:
        """Accept one 20 ms caller PCM frame (640 bytes int16 mono) at monotonic `at`.

        Return one 20 ms assistant PCM frame (640 bytes int16 mono) to render.
        Must execute well within the 20 ms audio-thread budget (no blocking I/O or inference).
        """
        ...

    def on_ledger_update(self, ledger_version: int, at: float) -> None:
        """Immediate notification when the synthetic ledger snapshot advances (e.g. S06)."""
        ...

    def drain_events(self) -> list[dict[str, Any]]:
        """Drain optional diagnostic events emitted since the last call.

        Recognized optional event names used by the runner for observability/triggers:
        - `speech_start`, `endpoint`, `barge_in`, `reply`, `output_start`, `output_end`
        - `clarify_prompt`, `proposal_prompt` (optional; runner also detects prompt end from PCM!)
        """
        ...

    def end_call(self) -> dict[str, Any]:
        """Release per-call workers/resources and return optional arm telemetry."""
        ...
