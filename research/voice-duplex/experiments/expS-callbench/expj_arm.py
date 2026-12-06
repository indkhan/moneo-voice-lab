"""Baseline arm wrapping the unmodified expJ live call (`expJ-live-call/call.py`).

Preserves ALL incumbent expJ behavior verbatim without editing any file under expJ:
  - 360 ms energy silence endpoint (`END_FRAMES = 18`, `threshold = 0.009`)
  - Cancel-on-barge-in `cut()` (drops pending worker on interruption)
  - Single worker thread for recognition + tool + blocking SAPI TTS (`Microsoft Zira Desktop`)
  - Streaming Nemotron 3.5 0.6B Q8_0 (CPU, 4 threads)
  - Promoted Q3 barge-in student (`transformer64-l2`, CPU, 2 threads, threshold 0.5)
  - Narrow two-regex interpreter (`SPENDING`, `BALANCE`, `WRITE`) with zero help for
    corrections, non-expJ categories/months/accounts, ambiguity, ledger updates, or writes.

Routes matched `SPENDING` / `BALANCE` regex queries through `ctx.backend` so expJ sees
the exact same synthetic fixture ledger and shared backend delays as every other arm.
"""

from __future__ import annotations

import hashlib
import json
import sys
import threading
import time
from pathlib import Path
from time import perf_counter
from typing import Any

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
EXPJ_DIR = REPO / "research" / "voice-duplex" / "experiments" / "expJ-live-call"
EXPL_DIR = REPO / "research" / "voice-duplex" / "experiments" / "expL-session-engine"
EXPQ_DIR = REPO / "research" / "voice-duplex" / "experiments" / "expQ-controller-distill"

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(EXPJ_DIR))
sys.path.insert(0, str(EXPL_DIR))
sys.path.insert(0, str(EXPQ_DIR))

from arm_interface import CallContext  # noqa: E402
from audio import NemotronRecognizer, speak  # noqa: E402
from call import BALANCE, SPENDING, WRITE, Call, Reply, euros  # noqa: E402
from ledger_backend import format_money  # noqa: E402
from protocol import BackendEvent, Request  # noqa: E402

NEMOTRON_PATH = REPO / "audio" / "moneo-voice-tests" / "models" / "nemotron-3.5-asr-streaming-0.6b" / "nemotron-3.5-asr-streaming-0.6b-Q8_0.gguf"
Q3_LOCK_PATH = REPO / "audio" / "experiments" / "expQ" / "q3" / "lock.json"


def _file_sha16(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()[:16]


class _ExpJBackedCall(Call):
    """Subclass of expJ `Call` binding ONLY its regex tool lookups to CallBench `ctx.backend`."""

    def __init__(self, ctx: CallContext, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._ctx = ctx
        self._attempt_seq = 0
        self._wait_lock = threading.Lock()
        self._waiters: dict[str, tuple[threading.Event, list[BackendEvent]]] = {}
        self._ctx.backend.connect(self._on_backend_event)

    def _on_backend_event(self, ev: BackendEvent) -> None:
        if ev.kind == "ledger":
            # Incumbent expJ has no ledger fence or re-query logic.
            return
        with self._wait_lock:
            entry = self._waiters.get(ev.attempt_id)
            if entry is not None:
                done_ev, box = entry
                box.append(ev)
                done_ev.set()

    def _query_backend(self, op: str, slots: dict[str, Any], cancelled: threading.Event) -> dict[str, Any] | None:
        self._attempt_seq += 1
        aid = f"expj_a{self._attempt_seq}"
        done_ev = threading.Event()
        box: list[BackendEvent] = []
        with self._wait_lock:
            self._waiters[aid] = (done_ev, box)
        req = Request(
            task_id=f"expj_t{self._attempt_seq}",
            revision=1,
            attempt_id=aid,
            kind="read",
            text=f"{op} {slots}",
            slots=tuple({"op": op, **slots}.items()),
        )
        self._ctx.backend.submit(req)
        try:
            while not done_ev.wait(timeout=0.01):
                if cancelled.is_set():
                    self._ctx.backend.cancel(aid)
                    return None
            if cancelled.is_set() or not box:
                return None
            ev = box[0]
            return ev.payload if ev.kind == "result" else None
        finally:
            with self._wait_lock:
                self._waiters.pop(aid, None)

    def _expj_finance_answer(self, transcript: str, cancelled: threading.Event) -> dict[str, Any] | None:
        request = " ".join(transcript.lower().replace("\u2019", "'").split()).rstrip(".?!")
        if match := SPENDING.fullmatch(request):
            category, month = match.groups()
            month = month.title()
            payload = self._query_backend("sum_spending", {"category": category, "period": month}, cancelled)
            if cancelled.is_set():
                return None
            if payload is None:
                return {
                    "tool": "unsupported",
                    "speech": "Try asking how much you spent on groceries in November, or ask for your checking balance.",
                }
            total = int(payload["cents"])
            curr = str(payload.get("currency", "EUR")).upper()
            amounts = payload.get("amounts", [])
            amt_str = euros(total) if curr == "EUR" else format_money(total, curr)
            if self.phrasing == "label-first":
                speech = f"{category.title()} in {month}: {amt_str}."
            elif self.phrasing == "figure-first":
                speech = f"{amt_str}. That is your sample {category} spending in {month}."
            else:
                speech = f"In {month}, your sample {category} spending was {amt_str}."
            if len(amounts) > 1:
                fmt_fn = euros if curr == "EUR" else (lambda c: format_money(c, curr))
                speech += " The individual transaction amounts were " + ", ".join(map(fmt_fn, amounts)) + "."
            return {
                "tool": "sum_spending", "category": category, "month": month,
                "amount_cents": total, "currency": curr, "speech": speech,
            }
        if match := BALANCE.fullmatch(request):
            account = match[1]
            payload = self._query_backend("get_balance", {"account": account}, cancelled)
            if cancelled.is_set():
                return None
            if payload is None:
                return {
                    "tool": "unsupported",
                    "speech": "Try asking how much you spent on groceries in November, or ask for your checking balance.",
                }
            amount = int(payload["cents"])
            curr = str(payload.get("currency", "EUR")).upper()
            amt_str = euros(amount) if curr == "EUR" else format_money(amount, curr)
            return {
                "tool": "get_balance", "account": account, "amount_cents": amount, "currency": curr,
                "speech": f"Your sample {account} balance is {amt_str}.",
            }
        if WRITE.match(request):
            return {"tool": "refused_write", "speech": "This demo uses sample data and cannot make changes."}
        return {
            "tool": "unsupported",
            "speech": "Try asking how much you spent on groceries in November, or ask for your checking balance.",
        }

    def speak_reply(self, transcript: str, stt_ms: float, cancelled: threading.Event):
        if cancelled.is_set() or not transcript:
            return None
        answer = self._expj_finance_answer(transcript, cancelled)
        if answer is None or cancelled.is_set():
            return None
        start = perf_counter()
        output = self.synthesize(answer["speech"])
        if cancelled.is_set():
            return None
        return Reply(transcript, answer, output, stt_ms, round((perf_counter() - start) * 1_000, 1))


class ExpJBaselineArm:
    """Incumbent expJ live call arm (Nemotron 3.5 + Q3 student + SAPI Zira + two-regex grammar)."""

    def __init__(
        self,
        *,
        phrasing: str = "label-first",
        threshold: float = 0.009,
        controller_threads: int = 2,
        controller_threshold: float = 0.5,
        use_controller: bool = True,
    ) -> None:
        self.arm_id = f"expJ_baseline_{phrasing}"
        self.phrasing = phrasing
        self.threshold = threshold
        self.controller_threads = controller_threads
        self.controller_threshold = controller_threshold
        self.use_controller = use_controller

        self._nemotron = NemotronRecognizer(NEMOTRON_PATH)
        self._controller_spec: str | None = None
        self._controller_sha: str | None = None
        if use_controller:
            lock = json.loads(Q3_LOCK_PATH.read_text(encoding="utf-8"))
            export_path = Q3_LOCK_PATH.parent / "fit" / lock["export"]
            self._controller_spec = f"student:{export_path}"
            self._controller_sha = lock["sha"]

        self.metadata = {
            "arm_id": self.arm_id,
            "asr": "nemotron-3.5-asr-streaming-0.6b-Q8_0",
            "asr_sha16": _file_sha16(NEMOTRON_PATH),
            "tts": "SAPI:Microsoft Zira Desktop",
            "phrasing": phrasing,
            "endpoint_silence_ms": 360,
            "vad_threshold": threshold,
            "interpreter": "expJ two-regex (SPENDING/BALANCE/WRITE)",
            "barge_in_cancels": True,
            "ledger_fence": False,
            "controller": "expQ-Q3-transformer64-l2" if use_controller else "energy-only",
            "controller_sha": self._controller_sha,
            "controller_threads": controller_threads if use_controller else 0,
            "gpu_used": False,
        }
        self._call: _ExpJBackedCall | None = None
        self._controller = None

    def close_models(self) -> None:
        self._nemotron.close()

    def start_call(self, ctx: CallContext) -> None:
        self._controller = None
        if self._controller_spec is not None:
            from q_adapter import ExperimentController
            self._controller = ExperimentController(
                self._controller_spec,
                threshold=self.controller_threshold,
                threads=self.controller_threads,
            )
        self._call = _ExpJBackedCall(
            ctx,
            recognize=None,
            synthesize=speak,
            threshold=self.threshold,
            phrasing=self.phrasing,
            stream_recognize=self._nemotron,
            controller=self._controller,
        )

    def step(self, mic_pcm: bytes, at: float) -> bytes:
        assert self._call is not None
        out, _turn = self._call.step(mic_pcm, at)
        return out

    def on_ledger_update(self, ledger_version: int, at: float) -> None:
        # Incumbent expJ does not subscribe to ledger updates.
        return

    def drain_events(self) -> list[dict[str, Any]]:
        if self._call is None:
            return []
        return self._call.drain_events()

    def end_call(self) -> dict[str, Any]:
        stats: dict[str, Any] = {}
        if self._call is not None:
            self._call.close()
            self._call = None
        if self._controller is not None:
            try:
                stats["controller_stats"] = self._controller.stats()
            except Exception:
                pass
            self._controller.close()
            self._controller = None
        return stats
