"""Simulated expL Backend over a configurable synthetic financial ledger.

Implements `protocol.Backend` using integer minor units (cents), explicit
currency, ledger version tracking, configurable per-request delays, optional
obsolete-event delivery after cancel (for fencing stress tests), and
approval-gated sandbox writes.
"""

from dataclasses import dataclass, field
import heapq
import threading
from time import perf_counter
from typing import Callable

from protocol import BackendEvent, Request


CURRENCY_UNITS = {
    "EUR": ("euro", "euros", "cent", "cents"),
    "USD": ("dollar", "dollars", "cent", "cents"),
    "GBP": ("pound", "pounds", "penny", "pence"),
}


def format_money(cents: int, currency: str = "EUR") -> str:
    """Format integer minor units as spoken English without floating-point rounding."""
    sign = "minus " if cents < 0 else ""
    whole, frac = divmod(abs(int(cents)), 100)
    maj_s, maj_p, min_s, min_p = CURRENCY_UNITS.get(currency.upper(), ("euro", "euros", "cent", "cents"))
    maj = maj_s if whole == 1 else maj_p
    if frac:
        minor = min_s if frac == 1 else min_p
        return f"{sign}{whole} {maj} and {frac} {minor}"
    return f"{sign}{whole} {maj}"


@dataclass
class SyntheticLedger:
    """In-memory synthetic ledger with integer minor units and version tracking."""

    transactions: list[dict] = field(default_factory=list)
    balances: dict[str, dict] = field(default_factory=dict)
    version: int = 0
    default_currency: str = "EUR"
    executed_writes: list[dict] = field(default_factory=list)

    @classmethod
    def default(cls) -> "SyntheticLedger":
        """Classic expJ fixture ledger (EUR, integer cents)."""
        return cls(
            transactions=[
                {"period": "November", "category": "groceries", "cents": 2_310, "currency": "EUR"},
                {"period": "November", "category": "groceries", "cents": 1_780, "currency": "EUR"},
                {"period": "November", "category": "groceries", "cents": 1_150, "currency": "EUR"},
                {"period": "November", "category": "transport", "cents": 1_120, "currency": "EUR"},
                {"period": "November", "category": "transport", "cents": 700, "currency": "EUR"},
                {"period": "October", "category": "groceries", "cents": 4_125, "currency": "EUR"},
                {"period": "October", "category": "transport", "cents": 2_320, "currency": "EUR"},
            ],
            balances={
                "checking": {"cents": 124_560, "currency": "EUR"},
                "savings": {"cents": 250_000, "currency": "EUR"},
            },
            version=0,
            default_currency="EUR",
        )

    @property
    def categories(self) -> tuple[str, ...]:
        return tuple(sorted({tx["category"].lower() for tx in self.transactions}))

    @property
    def periods(self) -> tuple[str, ...]:
        return tuple(sorted({tx["period"].title() for tx in self.transactions}))

    @property
    def accounts(self) -> tuple[str, ...]:
        return tuple(sorted(k.lower() for k in self.balances))

    @property
    def currencies(self) -> tuple[str, ...]:
        found = {self.default_currency.upper()}
        found.update(tx.get("currency", self.default_currency).upper() for tx in self.transactions)
        found.update(bal.get("currency", self.default_currency).upper() for bal in self.balances.values())
        return tuple(sorted(found))

    def ontology(self) -> dict:
        """Schema-only metadata for interpreters (never exposes amounts)."""
        return {
            "categories": self.categories,
            "periods": self.periods,
            "accounts": self.accounts,
            "currencies": self.currencies,
            "default_currency": self.default_currency.upper(),
        }

    def sum_spending(self, category: str, period: str) -> dict:
        cat = category.lower()
        per = period.title()
        if cat not in self.categories:
            raise KeyError(f"Unknown category: {category}")
        if per not in self.periods:
            raise KeyError(f"Unknown period: {period}")
        matches = [
            tx for tx in self.transactions
            if tx["category"].lower() == cat and tx["period"].title() == per
        ]
        currency = matches[0].get("currency", self.default_currency) if matches else self.default_currency
        amounts = [int(tx["cents"]) for tx in matches]
        return {
            "op": "sum_spending",
            "category": cat,
            "period": per,
            "cents": sum(amounts),
            "currency": currency.upper(),
            "amounts": amounts,
            "ledger_version": self.version,
        }

    def get_balance(self, account: str) -> dict:
        acc = account.lower()
        if acc not in self.balances:
            raise KeyError(f"Unknown account: {account}")
        entry = self.balances[acc]
        return {
            "op": "get_balance",
            "account": acc,
            "cents": int(entry["cents"]),
            "currency": entry.get("currency", self.default_currency).upper(),
            "ledger_version": self.version,
        }

    def apply_write(self, op: str, **slots) -> dict:
        """Apply an approved sandbox write atomically and bump ledger version."""
        amount_cents = int(slots["amount_cents"])
        if amount_cents <= 0:
            raise ValueError("Write amount must be positive integer minor units")
        currency = str(slots.get("currency") or self.default_currency).upper()
        version_before = self.version

        if op == "transfer":
            src = str(slots.get("from_account") or "checking").lower()
            dst = str(slots["to_account"]).lower()
            if src not in self.balances or dst not in self.balances:
                raise KeyError(f"Unknown transfer account: {src} -> {dst}")
            if src == dst:
                raise ValueError("Source and destination accounts must differ")
            if self.balances[src]["cents"] < amount_cents:
                raise ValueError(f"Insufficient funds in {src}")
            self.balances[src]["cents"] -= amount_cents
            self.balances[dst]["cents"] += amount_cents
            self.version += 1
            record = {
                "write_id": f"w{len(self.executed_writes) + 1}",
                "op": "transfer",
                "amount_cents": amount_cents,
                "currency": currency,
                "from_account": src,
                "to_account": dst,
                "proposal_id": slots.get("proposal_id"),
                "task_id": slots.get("task_id"),
                "approved_revision": slots.get("approved_revision"),
                "ledger_version_before": version_before,
                "ledger_version_after": self.version,
            }
            self.executed_writes.append(record)
            return record

        if op == "log_expense":
            cat = str(slots["category"]).lower()
            period = str(slots.get("period") or (self.periods[-1] if self.periods else "November")).title()
            self.transactions.append({
                "period": period,
                "category": cat,
                "cents": amount_cents,
                "currency": currency,
            })
            if "checking" in self.balances:
                self.balances["checking"]["cents"] -= amount_cents
            self.version += 1
            record = {
                "write_id": f"w{len(self.executed_writes) + 1}",
                "op": "log_expense",
                "amount_cents": amount_cents,
                "currency": currency,
                "category": cat,
                "period": period,
                "proposal_id": slots.get("proposal_id"),
                "task_id": slots.get("task_id"),
                "approved_revision": slots.get("approved_revision"),
                "ledger_version_before": version_before,
                "ledger_version_after": self.version,
            }
            self.executed_writes.append(record)
            return record

        raise ValueError(f"Unsupported write op: {op}")

    def update_balance(self, account: str, cents: int) -> int:
        acc = account.lower()
        if acc not in self.balances:
            self.balances[acc] = {"cents": int(cents), "currency": self.default_currency}
        else:
            self.balances[acc]["cents"] = int(cents)
        self.version += 1
        return self.version

    def add_transaction(self, period: str, category: str, cents: int, currency: str | None = None) -> int:
        self.transactions.append({
            "period": period.title(),
            "category": category.lower(),
            "cents": int(cents),
            "currency": (currency or self.default_currency).upper(),
        })
        self.version += 1
        return self.version


class LedgerBackend:
    """Tick-driven or real-time expL Backend backed by a SyntheticLedger.

    When driven by `poll(now)` on each 20 ms audio frame, execution is
    deterministic with exact monotonic timing and zero extra threads.
    """

    capabilities = frozenset({"cancel", "revise"})

    def __init__(
        self,
        ledger: SyntheticLedger | None = None,
        *,
        default_delay_ms: float = 200.0,
        delays: dict | None = None,
        delay_fn: Callable[[Request], float] | None = None,
        revise_factor: float = 0.6,
        cancel_ms: float = 20.0,
        deliver_cancelled: bool = False,
        now_fn: Callable[[], float] | None = None,
    ):
        self.ledger = ledger if ledger is not None else SyntheticLedger.default()
        self.default_delay_ms = float(default_delay_ms)
        self.delays = dict(delays or {})
        self.delay_fn = delay_fn
        self.revise_factor = float(revise_factor)
        self.cancel_ms = float(cancel_ms)
        self.deliver_cancelled = bool(deliver_cancelled)
        self._now_fn = now_fn or perf_counter
        self._clock: float | None = None
        self._emit: Callable[[BackendEvent], None] | None = None
        self._lock = threading.Lock()
        self._heap: list[tuple[float, int, Callable[[], None]]] = []
        self._seq = 0
        self._live: dict[str, object] = {}
        self.submitted = 0
        self.cancelled_attempts = 0
        self.delivered_obsolete = 0
        self.completed_writes: list[dict] = []

    def _now(self) -> float:
        return self._clock if self._clock is not None else self._now_fn()

    def connect(self, emit: Callable[[BackendEvent], None]) -> None:
        self._emit = emit

    def _delay_ms(self, request: Request) -> float:
        if self.delay_fn is not None:
            return float(self.delay_fn(request))
        slots = dict(request.slots)
        op = slots.get("op")
        cat = slots.get("category")
        period = slots.get("period")
        acc = slots.get("account")
        for key in (
            (op, cat, period),
            (op, cat),
            (op, acc),
            request.task_id,
            cat,
            acc,
            op,
            request.kind,
        ):
            if key is not None and key in self.delays:
                val = self.delays[key]
                return float(val(request)) if callable(val) else float(val)
        return self.default_delay_ms

    def _schedule(self, due_at: float, fn: Callable[[], None]) -> None:
        self._seq += 1
        heapq.heappush(self._heap, (due_at, self._seq, fn))

    def _snapshot_answer(self, request: Request) -> tuple[str, dict]:
        """Compute read snapshot at dispatch/completion time, or execute write on completion."""
        slots = dict(request.slots)
        op = slots.get("op")
        try:
            if request.kind == "write":
                if slots.get("approved_revision") != request.revision:
                    return "error", {"reason": "unapproved_write", "op": op}
                record = self.ledger.apply_write(
                    op,
                    amount_cents=slots["amount_cents"],
                    currency=slots.get("currency", self.ledger.default_currency),
                    from_account=slots.get("from_account"),
                    to_account=slots.get("to_account"),
                    category=slots.get("category"),
                    period=slots.get("period"),
                    proposal_id=slots.get("proposal_id"),
                    task_id=request.task_id,
                    approved_revision=slots.get("approved_revision"),
                )
                self.completed_writes.append(record)
                return "result", {**record, "ledger_version": record["ledger_version_after"]}

            if op == "sum_spending":
                return "result", self.ledger.sum_spending(slots["category"], slots["period"])
            if op == "get_balance":
                return "result", self.ledger.get_balance(slots["account"])
            return "error", {"reason": f"unsupported op: {op}"}
        except (KeyError, ValueError) as exc:
            return "error", {"reason": str(exc), "op": op}

    def _start(self, request: Request, delay_ms: float) -> None:
        token = object()
        self._live[request.attempt_id] = token
        self.submitted += 1
        due_at = self._now() + max(0.0, delay_ms) / 1_000.0
        # Capture read snapshot at dispatch time so a later ledger advance produces
        # a genuine obsolete-snapshot result for the engine's ledger fence to catch.
        dispatch_snapshot = self._snapshot_answer(request) if request.kind != "write" else None

        def finish():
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
                        # Never execute a cancelled write even when deliver_cancelled=True.
                        return
                    ev_kind, payload = self._snapshot_answer(request)
                ledger_bumped = request.kind == "write" and ev_kind == "result"
                new_version = self.ledger.version

            if emit is not None:
                emit(BackendEvent(ev_kind, request.attempt_id, request.task_id, request.revision, payload))
                if ledger_bumped:
                    emit(BackendEvent("ledger", payload={"version": new_version}))

        self._schedule(due_at, finish)

    def submit(self, request: Request) -> None:
        with self._lock:
            self._start(request, self._delay_ms(request))

    def cancel(self, attempt_id: str) -> None:
        with self._lock:
            token = self._live.get(attempt_id)
            if token is None:
                return
            self.cancelled_attempts += 1
            if self.deliver_cancelled:
                # Remove from live map immediately, while finish() still delivers the obsolete event.
                del self._live[attempt_id]
                return
            due_at = self._now() + max(0.0, self.cancel_ms) / 1_000.0

            def drop():
                with self._lock:
                    if self._live.get(attempt_id) is token:
                        del self._live[attempt_id]

            self._schedule(due_at, drop)

    def revise(self, attempt_id: str, request: Request) -> bool:
        with self._lock:
            if attempt_id not in self._live:
                return False
            del self._live[attempt_id]
            self._start(request, self._delay_ms(request) * self.revise_factor)
            return True

    def notify_ledger_change(self, mutator: Callable[[SyntheticLedger], None] | None = None, *, at: float | None = None) -> int:
        """Advance the synthetic ledger and immediately emit a ledger version event."""
        with self._lock:
            if mutator is not None:
                mutator(self.ledger)
            else:
                self.ledger.version += 1
            version = self.ledger.version
            emit = self._emit
            if at is not None and (self._clock is None or at > self._clock):
                self._clock = at
        if emit is not None:
            emit(BackendEvent("ledger", payload={"version": version}))
        return version

    def poll(self, now: float) -> int:
        """Advance backend clock to `now` and fire all due callbacks."""
        fired = 0
        while True:
            with self._lock:
                self._clock = now
                if not self._heap or self._heap[0][0] > now:
                    break
                _, _, fn = heapq.heappop(self._heap)
            fn()
            fired += 1
        return fired
