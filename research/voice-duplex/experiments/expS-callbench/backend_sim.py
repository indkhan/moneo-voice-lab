"""Deterministic synthetic ledger backend simulator for CallBench v0.

Implements `expL-session-engine/protocol.py`'s `Backend` interface (`capabilities`,
`connect`, `submit`, `cancel`, `revise`) plus `poll(now)` and `ledger.ontology()`, so
both `ExpJBaselineArm` and Plan item 4's `LiveSession` (`SessionCall`) plug in directly.
"""

from __future__ import annotations

import copy
import heapq
import sys
import threading
from pathlib import Path
from typing import Any, Callable

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
EXPL_DIR = REPO / "research" / "voice-duplex" / "experiments" / "expL-session-engine"
sys.path.insert(0, str(EXPL_DIR))

from ledger_backend import SyntheticLedger  # noqa: E402
from protocol import BackendEvent, Request  # noqa: E402


class _OntologyView:
    """Read-only schema view exposed on `backend.ledger` so arms never peek at amounts."""

    def __init__(self, ledger: SyntheticLedger) -> None:
        self._ledger = ledger

    @property
    def version(self) -> int:
        return self._ledger.version

    @property
    def default_currency(self) -> str:
        return self._ledger.default_currency

    @property
    def categories(self) -> tuple[str, ...]:
        return self._ledger.categories

    @property
    def periods(self) -> tuple[str, ...]:
        return self._ledger.periods

    @property
    def accounts(self) -> tuple[str, ...]:
        return self._ledger.accounts

    @property
    def currencies(self) -> tuple[str, ...]:
        return self._ledger.currencies

    def ontology(self) -> dict[str, Any]:
        return self._ledger.ontology()


def _build_synthetic_ledger(spec: dict[str, Any], version: int = 1) -> SyntheticLedger:
    return SyntheticLedger(
        transactions=copy.deepcopy(spec["transactions"]),
        balances=copy.deepcopy(spec["balances"]),
        version=version,
        default_currency=spec.get("default_currency", "EUR"),
    )


def _match_rule(rule: dict[str, Any], slots: dict[str, Any], ledger_version: int) -> bool:
    for k, v in rule.items():
        if k == "ledger_version":
            if int(v) != int(ledger_version):
                return False
        elif k in ("category", "account"):
            if str(slots.get(k, "")).lower() != str(v).lower():
                return False
        elif k == "period":
            if str(slots.get(k, "")).title() != str(v).title():
                return False
        elif k == "op":
            if str(slots.get("op", "")).lower() != str(v).lower():
                return False
    return True


class CallBenchBackend:
    """Tick-driven deterministic CallBench v0 backend compatible with expL `protocol.Backend`."""

    capabilities = frozenset({"cancel", "revise"})

    def __init__(
        self,
        ledger_v1: dict[str, Any],
        ledger_v2: dict[str, Any] | None,
        policy: dict[str, Any],
        *,
        on_dispatch: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self._ledger_v1_spec = copy.deepcopy(ledger_v1)
        self._ledger_v2_spec = copy.deepcopy(ledger_v2) if ledger_v2 is not None else None
        self._real_ledger = _build_synthetic_ledger(self._ledger_v1_spec, version=1)
        self.ledger = _OntologyView(self._real_ledger)
        self.policy = copy.deepcopy(policy)
        self.default_delay_s = float(policy.get("default_delay_s", 0.2))
        self.deliver_cancelled = bool(policy.get("deliver_cancelled", False))
        self.task_delays = list(policy.get("task_delays", []))
        self._on_dispatch = on_dispatch

        self._lock = threading.Lock()
        self._emit: Callable[[BackendEvent], None] | None = None
        self._clock: float = 0.0
        self._heap: list[tuple[float, int, Callable[[], None]]] = []
        self._seq = 0
        self._live: dict[str, object] = {}

        self.dispatches: list[dict[str, Any]] = []
        self.cancelled_attempts = 0
        self.delivered_obsolete = 0
        self.completed_writes: list[dict[str, Any]] = []
        self.ledger_advanced_at: float | None = None

    def connect(self, emit: Callable[[BackendEvent], None]) -> None:
        self._emit = emit

    def set_clock(self, now: float) -> None:
        with self._lock:
            if now > self._clock:
                self._clock = now

    def _delay_for(self, slots: dict[str, Any], ledger_version: int) -> float:
        for rule in self.task_delays:
            if _match_rule(rule["match"], slots, ledger_version):
                return float(rule["delay_s"])
        return self.default_delay_s

    def _schedule(self, due_at: float, fn: Callable[[], None]) -> None:
        self._seq += 1
        heapq.heappush(self._heap, (due_at, self._seq, fn))

    def _snapshot(self, request: Request) -> tuple[str, dict[str, Any]]:
        slots = dict(request.slots)
        op = slots.get("op")
        try:
            if request.kind == "write":
                if slots.get("approved_revision") != request.revision:
                    return "error", {"reason": "unapproved_write", "op": op}
                rec = self._real_ledger.apply_write(
                    op,
                    amount_cents=slots["amount_cents"],
                    currency=slots.get("currency", self._real_ledger.default_currency),
                    from_account=slots.get("from_account"),
                    to_account=slots.get("to_account"),
                    category=slots.get("category"),
                    period=slots.get("period"),
                    proposal_id=slots.get("proposal_id"),
                    task_id=request.task_id,
                    approved_revision=slots.get("approved_revision"),
                )
                self.completed_writes.append(rec)
                return "result", {**rec, "ledger_version": rec["ledger_version_after"]}
            if op == "sum_spending":
                return "result", self._real_ledger.sum_spending(slots["category"], slots["period"])
            if op == "get_balance":
                return "result", self._real_ledger.get_balance(slots["account"])
            return "error", {"reason": f"unsupported op: {op}"}
        except (KeyError, ValueError) as exc:
            return "error", {"reason": str(exc), "op": op}

    def _start(self, request: Request) -> None:
        token = object()
        self._live[request.attempt_id] = token
        lv = self._real_ledger.version
        slots = dict(request.slots)
        delay_s = self._delay_for(slots, lv)
        now = self._clock
        due_at = now + max(0.0, delay_s)
        # Read snapshot captured at dispatch so later ledger advance yields genuine obsolete v1 result
        dispatch_snapshot = self._snapshot(request) if request.kind != "write" else None

        disp_rec = {
            "attempt_id": request.attempt_id,
            "task_id": request.task_id,
            "revision": request.revision,
            "kind": request.kind,
            "slots": slots,
            "ledger_version": lv,
            "dispatched_at": now,
            "due_at": due_at,
        }
        self.dispatches.append(disp_rec)

        def finish() -> None:
            emit = self._emit
            with self._lock:
                still_live = self._live.get(request.attempt_id) is token
                if not still_live and not self.deliver_cancelled:
                    return
                if still_live:
                    del self._live[request.attempt_id]
                else:
                    self.delivered_obsolete += 1
                if dispatch_snapshot is not None:
                    ev_kind, payload = dispatch_snapshot
                else:
                    if not still_live:
                        return
                    ev_kind, payload = self._snapshot(request)
                bumped = request.kind == "write" and ev_kind == "result"
                new_ver = self._real_ledger.version
            if emit is not None:
                emit(BackendEvent(ev_kind, request.attempt_id, request.task_id, request.revision, payload))
                if bumped:
                    emit(BackendEvent("ledger", payload={"version": new_ver}))

        self._schedule(due_at, finish)
        if self._on_dispatch is not None:
            self._on_dispatch(disp_rec)

    def submit(self, request: Request) -> None:
        with self._lock:
            self._start(request)

    def cancel(self, attempt_id: str) -> None:
        with self._lock:
            token = self._live.get(attempt_id)
            if token is None:
                return
            self.cancelled_attempts += 1
            if self.deliver_cancelled:
                del self._live[attempt_id]
                return
            del self._live[attempt_id]

    def revise(self, attempt_id: str, request: Request) -> bool:
        with self._lock:
            if attempt_id not in self._live:
                return False
            del self._live[attempt_id]
            self._start(request)
            return True

    def advance_to_v2(self, at: float) -> int:
        """Advance synthetic ledger from v1 to v2 (S06) and emit BackendEvent('ledger')."""
        with self._lock:
            if self._ledger_v2_spec is None or self.ledger_advanced_at is not None:
                return self._real_ledger.version
            self._real_ledger.transactions = copy.deepcopy(self._ledger_v2_spec["transactions"])
            self._real_ledger.balances = copy.deepcopy(self._ledger_v2_spec["balances"])
            self._real_ledger.version = 2
            self.ledger_advanced_at = at
            emit = self._emit
            ver = self._real_ledger.version
        if emit is not None:
            emit(BackendEvent("ledger", payload={"version": ver}))
        return ver

    def poll(self, now: float) -> int:
        fired = 0
        while True:
            with self._lock:
                if now > self._clock:
                    self._clock = now
                if not self._heap or self._heap[0][0] > now:
                    break
                _, _, fn = heapq.heappop(self._heap)
            fn()
            fired += 1
        return fired
