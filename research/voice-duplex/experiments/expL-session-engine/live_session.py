"""Live-capable expL session manager for the integrated duplex call.

Keeps three lifecycles separate:
  1. Speech playback (may be cut on barge-in without cancelling tasks)
  2. Background tasks (identity, revision, attempt, cancel/resume, concurrency)
  3. Result delivery & approval gating (revision + ledger fence before speech,
     redelivery of cut results, explicit revision-bound approval for writes)
"""

from dataclasses import dataclass, field
from queue import Empty, SimpleQueue
from typing import Callable

from ledger_backend import format_money
from protocol import Backend, BackendEvent, Request


PRIORITY = {
    "clarify": 0,
    "approval_prompt": 0,
    "write_result": 1,
    "write_declined": 1,
    "refused_write": 1,
    "reply": 1,
    "abstain": 1,
    "fail": 2,
    "status": 3,
    "ack": 4,
}


@dataclass(frozen=True)
class SessionPolicy:
    name: str = "integrated"
    concurrency: int = 6
    fence: bool = True
    redeliver: bool = True
    interrupt_cancels: bool = False
    order: str = "completion"          # "completion", "request", "focus"
    ambiguous: str = "clarify"         # "clarify" (never guess in production)
    keep_late: bool = True
    ack: str = "none"                  # "none", "brief", "each"
    allow_writes: bool = True          # approval-gated sandbox writes; False = read-only refusal
    phrasing: str = "label-first"      # "label-first", "context-first", "figure-first"
    repair_prefix: bool = True         # prefix redelivered/revised answers after a mid-figure cut
    include_details: bool = False      # append individual transaction amounts
    revise_in_place: bool = True
    gap_s: float = 0.0
    inter_reply_gap_s: float = 0.0
    answer_wait_s: float = 2.0


@dataclass
class SessionTask:
    id: str
    op: str
    slots: dict
    kind: str                          # "read", "write"
    created_at: float
    revision: int = 1
    cancelled: bool = False
    engine_cancelled: bool = False
    failed: bool = False
    attempt: str | None = None
    attempts: int = 0
    retries: int = 0
    result: dict | None = None
    late: dict = field(default_factory=dict)
    delivered_rev: int = 0
    heard_any: bool = False
    was_cut_mid_figure: bool = False
    parent: str | None = None
    owner_turn: int = 0


@dataclass
class PendingWriteProposal:
    proposal_id: str
    task_id: str
    revision: int
    op: str
    slots: dict
    ledger_version: int
    created_at: float
    state: str = "awaiting_approval"   # awaiting_approval, approved, declined, superseded, executed


@dataclass
class PendingClarification:
    clarification_id: str
    kind: str                          # "referent", "missing_slot"
    pending_intent: str
    candidates: tuple[str, ...]
    pending_changes: dict
    created_at: float


@dataclass
class SpeechPlan:
    speech_id: int
    kind: str
    text: str
    task_id: str | None = None
    revision: int = 0
    ledger_version: int = 0
    result: dict | None = None
    meta: dict = field(default_factory=dict)


class LiveSession:
    """Backend-agnostic foreground session engine driven by monotonic ticks."""

    def __init__(
        self,
        backend: Backend,
        policy: SessionPolicy | None = None,
        *,
        ontology: dict | None = None,
        initial_ledger_version: int | None = None,
        emit_event: Callable[[str, float, dict], None] | None = None,
    ):
        self.backend = backend
        self.policy = policy or SessionPolicy()
        self._ontology = dict(ontology) if ontology is not None else (
            backend.ledger.ontology() if hasattr(backend, "ledger") else {
                "categories": ("groceries", "transport"),
                "periods": ("October", "November"),
                "accounts": ("checking", "savings"),
                "currencies": ("EUR",),
                "default_currency": "EUR",
            }
        )
        self._emit_event = emit_event
        self._backend_events: SimpleQueue[BackendEvent] = SimpleQueue()
        self.backend.connect(self._enqueue_backend_event)

        self.tasks: dict[str, SessionTask] = {}
        self.attempt_task: dict[str, tuple[str, int]] = {}
        self.live: set[str] = set()
        self.pending: list[str] = []
        self.ready: list[str] = []
        self.immediate: list[SpeechPlan] = []
        self.mentions: list[str] = []
        self.focus: str | None = None
        self.known_ledger: int = (
            int(initial_ledger_version)
            if initial_ledger_version is not None
            else getattr(getattr(backend, "ledger", None), "version", 0)
        )
        self.pending_clarification: PendingClarification | None = None
        self.pending_approval: PendingWriteProposal | None = None
        self.proposals: list[PendingWriteProposal] = []
        self._speech_seq = 0
        self._write_seq = 0
        self._clarify_seq = 0
        self.quiet_until: float = 0.0
        self.stats: dict[str, int] = {
            "attempts": 0,
            "clarifications": 0,
            "barge_stops": 0,
            "engine_cancels": 0,
            "fenced_results": 0,
            "fenced_speech": 0,
            "resubmits_ledger": 0,
            "redelivered": 0,
            "proposals": 0,
            "approved_writes": 0,
            "declined_writes": 0,
            "refused_writes": 0,
            "rejected_approvals": 0,
            "abstentions": 0,
            "small_talk": 0,
        }

    def _log(self, event: str, at: float, **fields) -> None:
        if self._emit_event is not None:
            self._emit_event(event, at, fields)

    def _enqueue_backend_event(self, ev: BackendEvent) -> None:
        self._backend_events.put(ev)

    def _next_speech_id(self) -> int:
        self._speech_seq += 1
        return self._speech_seq

    # ---- context for interpreter & verifier --------------------------------
    def context(self) -> dict:
        active = []
        for task in sorted(self.tasks.values(), key=lambda t: t.created_at):
            status = (
                "cancelled" if task.cancelled
                else "failed" if task.failed
                else "delivered" if task.delivered_rev == task.revision
                else "ready" if task.id in self.ready
                else "pending"
            )
            active.append({
                "id": task.id,
                "op": task.op,
                "kind": task.kind,
                "slots": dict(task.slots),
                "revision": task.revision,
                "status": status,
                "created_at": task.created_at,
            })
        clar = None
        if self.pending_clarification is not None:
            clar = {
                "clarification_id": self.pending_clarification.clarification_id,
                "kind": self.pending_clarification.kind,
                "pending_intent": self.pending_clarification.pending_intent,
                "candidates": list(self.pending_clarification.candidates),
                "pending_changes": dict(self.pending_clarification.pending_changes),
            }
        appr = None
        if self.pending_approval is not None and self.pending_approval.state == "awaiting_approval":
            appr = {
                "proposal_id": self.pending_approval.proposal_id,
                "task_id": self.pending_approval.task_id,
                "revision": self.pending_approval.revision,
                "op": self.pending_approval.op,
                "slots": dict(self.pending_approval.slots),
                "ledger_version": self.pending_approval.ledger_version,
                "state": self.pending_approval.state,
            }
        return {
            "ontology": dict(self._ontology),
            "ledger_version": self.known_ledger,
            "active_tasks": active,
            "recent_task_id": self.mentions[-1] if self.mentions else None,
            "focus_task_id": self.focus,
            "pending_clarification": clar,
            "pending_approval": appr,
        }

    # ---- tick & backend event draining -------------------------------------
    def tick(self, now: float) -> None:
        if hasattr(self.backend, "poll"):
            self.backend.poll(now)
        while True:
            try:
                ev = self._backend_events.get_nowait()
            except Empty:
                break
            self._handle_backend_event(ev, now)

    def _handle_backend_event(self, ev: BackendEvent, now: float) -> None:
        if ev.kind == "ledger":
            self._on_ledger(int(ev.payload["version"]), now)
        elif ev.kind == "result":
            self._on_result(ev, now)
        elif ev.kind == "error":
            self._on_error(ev, now)

    def _on_result(self, ev: BackendEvent, now: float) -> None:
        task_id, revision = self.attempt_task.get(ev.attempt_id, (None, None))
        task = self.tasks.get(task_id)
        if task is None:
            return
        result = {**ev.payload, "revision": revision}
        current = ev.attempt_id in self.live
        if self.policy.fence and (not current or revision != task.revision or task.cancelled):
            self.stats["fenced_results"] += 1
            self._log(
                "fenced_result", now,
                task_id=task.id, attempt_id=ev.attempt_id,
                result_revision=revision, current_revision=task.revision,
                cancelled=task.cancelled, current_attempt=current,
            )
            if self.policy.keep_late and revision == task.revision and task.kind == "read":
                task.late[revision] = result
            return

        if current:
            self._release_slot(ev.attempt_id, now)
        if task.cancelled:
            if task.kind == "read":
                task.late[revision] = result
            return

        if task.kind == "write":
            task.result = result
            task.delivered_rev = revision
            for prop in self.proposals:
                if prop.task_id == task.id and prop.revision == revision:
                    prop.state = "executed"
            self._log("write_executed", now, task_id=task.id, revision=revision, write=result)
            text = self._format_write_done(result)
            self._queue_immediate(SpeechPlan(
                self._next_speech_id(), "write_result", text,
                task_id=task.id, revision=revision,
                ledger_version=result.get("ledger_version", self.known_ledger),
                result=result,
            ))
            return

        task.result = result
        result_ledger = int(result.get("ledger_version", self.known_ledger))
        if self.policy.fence and result_ledger != self.known_ledger:
            self.stats["fenced_results"] += 1
            self.stats["resubmits_ledger"] += 1
            self._log(
                "fenced_result", now,
                task_id=task.id, attempt_id=ev.attempt_id,
                reason="stale_ledger",
                result_ledger=result_ledger, known_ledger=self.known_ledger,
            )
            task.result = None
            self._submit(task, now)
            return

        self._log(
            "backend_result", now,
            task_id=task.id, attempt_id=ev.attempt_id, revision=revision,
            ledger_version=result_ledger, amount_cents=result.get("cents"),
            currency=result.get("currency"),
        )
        self._mark_ready(task)

    def _on_error(self, ev: BackendEvent, now: float) -> None:
        task_id, _ = self.attempt_task.get(ev.attempt_id, (None, None))
        task = self.tasks.get(task_id)
        if task is None or ev.attempt_id not in self.live:
            return
        self._release_slot(ev.attempt_id, now)
        reason = ev.payload.get("reason", "error")
        if task.kind == "read" and task.retries < 1 and not reason.startswith("Unknown"):
            task.retries += 1
            self._submit(task, now)
            return
        task.failed = True
        self._log("task_failed", now, task_id=task.id, reason=reason)
        self._queue_immediate(SpeechPlan(
            self._next_speech_id(), "fail", f"Sorry, I could not complete {task.id}.",
            task_id=task.id, revision=task.revision, meta={"reason": reason},
        ))

    def _on_ledger(self, version: int, now: float) -> None:
        if version <= self.known_ledger:
            return
        old = self.known_ledger
        self.known_ledger = version
        self._log("ledger_advanced", now, old_version=old, new_version=version)
        # Invalidate any unapproved write proposal bound to the old ledger snapshot.
        if (
            self.pending_approval is not None
            and self.pending_approval.state == "awaiting_approval"
            and self.pending_approval.ledger_version != version
        ):
            self.pending_approval.state = "superseded"
            self.pending_approval = None
        for task in self.tasks.values():
            if task.kind != "read" or task.cancelled or task.failed:
                continue
            if task.delivered_rev == task.revision:
                continue
            result = task.result
            if self.policy.fence and result is not None and int(result.get("ledger_version", version)) != version:
                self.stats["resubmits_ledger"] += 1
                task.result = None
                self._unready(task)
                if task.attempt not in self.live:
                    self._submit(task, now)

    # ---- verified caller action handlers -----------------------------------
    def apply_action(self, action: dict, at: float, *, turn: int = 0) -> None:
        """Apply a deterministically verified caller action."""
        self.quiet_until = max(self.quiet_until, at + self.policy.gap_s)
        kind = action["kind"]

        if kind == "backchannel":
            self._log("backchannel", at, turn=turn)
            return

        if kind == "stop":
            self._log("explicit_stop", at, turn=turn)
            return

        if kind == "chat":
            self.stats["small_talk"] += 1
            reply_text = action.get("reply") or "Sure, happy to help. What would you like to check?"
            self._queue_immediate(SpeechPlan(
                self._next_speech_id(), "reply", reply_text,
                meta={"turn": turn, "tool": "chat"},
            ))
            return

        if kind == "abstain":
            self.stats["abstentions"] += 1
            msg = action.get("speech") or (
                "I do not have that information in this sample ledger."
            )
            self._queue_immediate(SpeechPlan(
                self._next_speech_id(), "abstain", msg,
                meta={"turn": turn, "tool": "unsupported", "reason": action.get("reason", "")},
            ))
            return

        if kind == "clarify":
            self.stats["clarifications"] += 1
            self._clarify_seq += 1
            candidates = tuple(action.get("candidates") or ())
            clar = PendingClarification(
                clarification_id=f"c{self._clarify_seq}",
                kind=action.get("clarify_kind", "referent"),
                pending_intent=action.get("pending_intent", "correct"),
                candidates=candidates,
                pending_changes=dict(action.get("pending_changes") or {}),
                created_at=at,
            )
            self.pending_clarification = clar
            prompt = action.get("prompt") or self._format_clarify(clar)
            self._log(
                "clarification_requested", at, turn=turn,
                clarification_id=clar.clarification_id,
                candidates=list(candidates), pending_changes=clar.pending_changes,
            )
            self._queue_immediate(SpeechPlan(
                self._next_speech_id(), "clarify", prompt,
                meta={"turn": turn, "clarification_id": clar.clarification_id, "candidates": list(candidates)},
            ))
            return

        if kind == "read_spending":
            self.pending_clarification = None
            category = str(action["category"]).lower()
            period = str(action["period"]).title()
            slots = {"op": "sum_spending", "category": category, "period": period}
            self._start_or_update_read(category, "sum_spending", slots, at, turn)
            return

        if kind == "read_balance":
            self.pending_clarification = None
            account = str(action["account"]).lower()
            slots = {"op": "get_balance", "account": account}
            self._start_or_update_read(account, "get_balance", slots, at, turn)
            return

        if kind == "correct":
            self.pending_clarification = None
            task_id = action.get("task_id")
            changes = dict(action.get("changes") or {})
            task = self.tasks.get(task_id) if task_id else None
            if task is None:
                self.stats["abstentions"] += 1
                self._queue_immediate(SpeechPlan(
                    self._next_speech_id(), "abstain",
                    "I do not have an active request to update.",
                    meta={"turn": turn, "reason": "no_target_task"},
                ))
                return
            self._mention(task.id)
            self.focus = task.id
            if task.kind == "write":
                self._revise_write_proposal(task, changes, at, turn)
                return
            new_slots = {**task.slots, **changes}
            if "category" in changes:
                new_slots["category"] = str(changes["category"]).lower()
            if "period" in changes:
                new_slots["period"] = str(changes["period"]).title()
            if "account" in changes:
                new_slots["account"] = str(changes["account"]).lower()
            if task.engine_cancelled:
                task.cancelled = task.engine_cancelled = False
            self._revise(task, new_slots, at, turn)
            self._maybe_ack(task, "Got it, updating")
            return

        if kind == "branch":
            self.pending_clarification = None
            base = self.tasks.get(action.get("task_id") or "")
            if base is None:
                self.stats["abstentions"] += 1
                self._queue_immediate(SpeechPlan(
                    self._next_speech_id(), "abstain",
                    "Which request would you like me to branch from?",
                    meta={"turn": turn, "reason": "no_branch_base"},
                ))
                return
            changes = dict(action.get("changes") or {})
            new_slots = {**base.slots, **changes}
            suffix = changes.get("period") or changes.get("category") or changes.get("account") or str(len(self.tasks) + 1)
            new_id = f"{base.id}_{str(suffix).lower()}"
            if new_id in self.tasks:
                new_id = f"{new_id}_{len(self.tasks) + 1}"
            task = SessionTask(new_id, base.op, new_slots, "read", at, parent=base.id, owner_turn=turn)
            self.tasks[task.id] = task
            self._mention(task.id)
            self.focus = task.id
            self._log("task_created", at, turn=turn, task_id=task.id, revision=task.revision, slots=dict(task.slots), parent=base.id)
            self._submit(task, at)
            self._maybe_ack(task, "Sure, also checking")
            return

        if kind == "cancel":
            self.pending_clarification = None
            task_id = action.get("task_id")
            if task_id == "all":
                for task in self.tasks.values():
                    self._cancel(task, at)
                if self.pending_approval is not None and self.pending_approval.state == "awaiting_approval":
                    self.pending_approval.state = "declined"
                    self.pending_approval = None
                self._queue_immediate(SpeechPlan(
                    self._next_speech_id(), "ack", "Okay, I cancelled everything.", meta={"turn": turn},
                ))
                return
            task = self.tasks.get(task_id) if task_id else None
            if task is not None:
                self._cancel(task, at)
                if self.pending_approval is not None and self.pending_approval.task_id == task.id:
                    self.pending_approval.state = "declined"
                    self.pending_approval = None
                self._queue_immediate(SpeechPlan(
                    self._next_speech_id(), "ack", f"Okay, I dropped {task.id}.",
                    task_id=task.id, meta={"turn": turn},
                ))
            return

        if kind == "resume":
            self.pending_clarification = None
            task = self.tasks.get(action.get("task_id") or "")
            if task is None:
                return
            task.cancelled = task.engine_cancelled = False
            late = task.late.get(task.revision)
            if self.policy.keep_late and late and int(late.get("ledger_version", -1)) == self.known_ledger:
                task.result = late
                self._mark_ready(task)
            elif task.attempt not in self.live:
                self._submit(task, at)
            self._queue_immediate(SpeechPlan(
                self._next_speech_id(), "ack", f"Okay, back on {task.id}.",
                task_id=task.id, meta={"turn": turn},
            ))
            return

        if kind == "status":
            task = self.tasks.get(action.get("task_id") or "")
            if task is None:
                self._queue_immediate(SpeechPlan(
                    self._next_speech_id(), "status", "There are no active requests right now.", meta={"turn": turn},
                ))
                return
            self.focus = task.id
            if task.id in self.ready:
                return
            if task.delivered_rev == task.revision and task.result is not None and not task.cancelled:
                self._mark_ready(task)
                return
            self._queue_immediate(SpeechPlan(
                self._next_speech_id(), "status", f"Still working on {task.id}.",
                task_id=task.id, meta={"turn": turn},
            ))
            return

        if kind == "write_request":
            self.pending_clarification = None
            if not self.policy.allow_writes:
                self.stats["refused_writes"] += 1
                self._queue_immediate(SpeechPlan(
                    self._next_speech_id(), "refused_write",
                    "This demo uses sample data and cannot make changes.",
                    meta={"turn": turn, "tool": "refused_write"},
                ))
                return
            self._create_write_proposal(action, at, turn)
            return

        if kind == "approve_write":
            self._approve_write(action, at, turn)
            return

        if kind == "decline_write":
            self._decline_write(at, turn)
            return

    # ---- internal task operations ------------------------------------------
    def _mention(self, task_id: str) -> None:
        if task_id in self.mentions:
            self.mentions.remove(task_id)
        self.mentions.append(task_id)

    def _start_or_update_read(self, task_id: str, op: str, slots: dict, at: float, turn: int) -> None:
        self._mention(task_id)
        self.focus = task_id
        task = self.tasks.get(task_id)
        if task is None:
            task = SessionTask(task_id, op, dict(slots), "read", at, owner_turn=turn)
            self.tasks[task_id] = task
            self._log("task_created", at, turn=turn, task_id=task.id, revision=task.revision, slots=dict(task.slots))
            self._submit(task, at)
            self._maybe_ack(task, "Okay, checking")
            return
        if task.cancelled or task.failed:
            task.cancelled = task.engine_cancelled = task.failed = False
            task.retries = 0
        if task.slots != slots:
            self._revise(task, slots, at, turn)
            self._maybe_ack(task, "Okay, checking")
            return
        if (
            task.result is not None
            and task.result.get("revision") == task.revision
            and int(task.result.get("ledger_version", self.known_ledger)) == self.known_ledger
        ):
            self._mark_ready(task)
        elif task.attempt not in self.live and task.id not in self.pending:
            self._submit(task, at)

    def _create_write_proposal(self, action: dict, at: float, turn: int) -> None:
        if self.pending_approval is not None and self.pending_approval.state == "awaiting_approval":
            self.pending_approval.state = "superseded"
        self._write_seq += 1
        task_id = f"write_{self._write_seq}"
        op = action["op"]
        slots = {
            "op": op,
            "amount_cents": int(action["amount_cents"]),
            "currency": str(action.get("currency") or self._ontology.get("default_currency", "EUR")).upper(),
        }
        if op == "transfer":
            slots["from_account"] = str(action.get("from_account") or "checking").lower()
            slots["to_account"] = str(action["to_account"]).lower()
        elif op == "log_expense":
            slots["category"] = str(action["category"]).lower()
            slots["period"] = str(action.get("period") or "November").title()

        task = SessionTask(task_id, op, slots, "write", at, owner_turn=turn)
        self.tasks[task_id] = task
        self._mention(task_id)
        self.focus = task_id
        prop_id = f"p{self._write_seq}_r{task.revision}"
        if hasattr(self.backend, "propose_write"):
            prop_id = str(self.backend.propose_write(task_id, task.revision, dict(slots)))
        proposal = PendingWriteProposal(
            proposal_id=prop_id,
            task_id=task_id,
            revision=task.revision,
            op=op,
            slots=dict(slots),
            ledger_version=self.known_ledger,
            created_at=at,
        )
        self.pending_approval = proposal
        self.proposals.append(proposal)
        self.stats["proposals"] += 1
        self._log(
            "approval_requested", at, turn=turn,
            proposal_id=proposal.proposal_id, task_id=task_id,
            revision=task.revision, ledger_version=self.known_ledger,
            slots=dict(slots),
        )
        self._queue_immediate(SpeechPlan(
            self._next_speech_id(), "approval_prompt",
            self._format_approval_prompt(proposal),
            task_id=task_id, revision=task.revision, ledger_version=self.known_ledger,
            meta={"turn": turn, "proposal_id": proposal.proposal_id, "tool": "write_proposal", **slots},
        ))

    def _revise_write_proposal(self, task: SessionTask, changes: dict, at: float, turn: int) -> None:
        if self.pending_approval is not None and self.pending_approval.task_id == task.id:
            self.pending_approval.state = "superseded"
        task.revision += 1
        task.slots = {**task.slots, **changes}
        prop_id = f"{task.id}_r{task.revision}"
        if hasattr(self.backend, "propose_write"):
            prop_id = str(self.backend.propose_write(task.id, task.revision, dict(task.slots)))
        proposal = PendingWriteProposal(
            proposal_id=prop_id,
            task_id=task.id,
            revision=task.revision,
            op=task.op,
            slots=dict(task.slots),
            ledger_version=self.known_ledger,
            created_at=at,
        )
        self.pending_approval = proposal
        self.proposals.append(proposal)
        self.stats["proposals"] += 1
        self._log(
            "approval_requested", at, turn=turn,
            proposal_id=proposal.proposal_id, task_id=task.id,
            revision=task.revision, ledger_version=self.known_ledger,
            slots=dict(task.slots), revised=True,
        )
        self._queue_immediate(SpeechPlan(
            self._next_speech_id(), "approval_prompt",
            self._format_approval_prompt(proposal),
            task_id=task.id, revision=task.revision, ledger_version=self.known_ledger,
            meta={"turn": turn, "proposal_id": proposal.proposal_id, "tool": "write_proposal", **task.slots},
        ))

    def _approve_write(self, action: dict, at: float, turn: int) -> None:
        prop = self.pending_approval
        if prop is None or prop.state != "awaiting_approval":
            self.stats["rejected_approvals"] += 1
            self._log("approval_rejected", at, turn=turn, reason="no_pending_proposal")
            self._queue_immediate(SpeechPlan(
                self._next_speech_id(), "abstain",
                "There is no pending change waiting for approval.",
                meta={"turn": turn, "reason": "no_pending_proposal"},
            ))
            return
        task = self.tasks.get(prop.task_id)
        if (
            task is None
            or task.cancelled
            or prop.revision != task.revision
            or (action.get("proposal_id") and action["proposal_id"] != prop.proposal_id)
            or (action.get("revision") is not None and int(action["revision"]) != prop.revision)
            or (action.get("amount_cents") is not None and int(action["amount_cents"]) != prop.slots["amount_cents"])
            or prop.ledger_version != self.known_ledger
        ):
            self.stats["rejected_approvals"] += 1
            self._log(
                "approval_rejected", at, turn=turn,
                proposal_id=prop.proposal_id, reason="stale_or_mismatched_revision",
            )
            self._queue_immediate(SpeechPlan(
                self._next_speech_id(), "abstain",
                "That proposal changed. Please confirm the latest details first.",
                meta={"turn": turn, "reason": "stale_proposal"},
            ))
            return

        prop.state = "approved"
        self.pending_approval = None
        self.stats["approved_writes"] += 1
        self._log(
            "approval_granted", at, turn=turn,
            proposal_id=prop.proposal_id, task_id=task.id, revision=task.revision,
        )
        task.slots["approved_revision"] = task.revision
        task.slots["proposal_id"] = prop.proposal_id
        if hasattr(self.backend, "confirm_write"):
            res = self.backend.confirm_write(prop.proposal_id)
            if isinstance(res, dict):
                result = {**task.slots, **res, "revision": task.revision}
                task.result = result
                task.delivered_rev = task.revision
                prop.state = "executed"
                self._log("write_executed", at, task_id=task.id, revision=task.revision, write=result)
                self._queue_immediate(SpeechPlan(
                    self._next_speech_id(), "write_result", self._format_write_done(result),
                    task_id=task.id, revision=task.revision,
                    ledger_version=int(result.get("ledger_version", self.known_ledger)),
                    result=result,
                ))
                return
        self._submit(task, at)

    def _decline_write(self, at: float, turn: int) -> None:
        prop = self.pending_approval
        if prop is None or prop.state != "awaiting_approval":
            return
        prop.state = "declined"
        self.pending_approval = None
        self.stats["declined_writes"] += 1
        if hasattr(self.backend, "decline_write"):
            self.backend.decline_write(prop.proposal_id)
        task = self.tasks.get(prop.task_id)
        if task is not None:
            task.cancelled = True
        self._log("approval_declined", at, turn=turn, proposal_id=prop.proposal_id, task_id=prop.task_id)
        self._queue_immediate(SpeechPlan(
            self._next_speech_id(), "write_declined",
            "Okay, I cancelled that change.",
            task_id=prop.task_id,
            meta={"turn": turn, "proposal_id": prop.proposal_id, "tool": "write_declined"},
        ))

    def _build_request(self, task: SessionTask) -> Request:
        task.attempts += 1
        attempt_id = f"{task.id}@{task.revision}#{task.attempts}"
        self.attempt_task[attempt_id] = (task.id, task.revision)
        slots = tuple(sorted(task.slots.items()))
        if task.op == "sum_spending":
            text = f"Total {task.slots.get('category')} spending for {task.slots.get('period')}"
        elif task.op == "get_balance":
            text = f"Current balance for {task.slots.get('account')}"
        else:
            text = f"Approved {task.op} {task.slots}"
        return Request(task.id, task.revision, attempt_id, task.kind, text, slots)

    def _submit(self, task: SessionTask, at: float) -> None:
        if task.id in self.pending:
            return
        if len(self.live) >= self.policy.concurrency:
            self.pending.append(task.id)
            return
        req = self._build_request(task)
        task.attempt = req.attempt_id
        self.live.add(req.attempt_id)
        self.stats["attempts"] += 1
        self._log(
            "backend_submit", at,
            task_id=task.id, revision=task.revision, attempt_id=req.attempt_id,
            kind=req.kind, slots=dict(task.slots),
        )
        self.backend.submit(req)

    def _release_slot(self, attempt_id: str, at: float) -> None:
        self.live.discard(attempt_id)
        while self.pending and len(self.live) < self.policy.concurrency:
            task = self.tasks[self.pending.pop(0)]
            if not task.cancelled and not task.failed:
                self._submit(task, at)

    def _revise(self, task: SessionTask, new_slots: dict, at: float, turn: int) -> None:
        old_rev = task.revision
        task.revision += 1
        task.slots = dict(new_slots)
        task.result = None
        self._unready(task)
        self._log(
            "task_revised", at, turn=turn,
            task_id=task.id, old_revision=old_rev, new_revision=task.revision,
            slots=dict(task.slots),
        )
        old_attempt = task.attempt
        if old_attempt in self.live:
            if self.policy.revise_in_place and "revise" in self.backend.capabilities:
                req = self._build_request(task)
                if self.backend.revise(old_attempt, req):
                    self.live.discard(old_attempt)
                    self.live.add(req.attempt_id)
                    task.attempt = req.attempt_id
                    self.stats["attempts"] += 1
                    self._log(
                        "backend_revise", at,
                        task_id=task.id, revision=task.revision,
                        old_attempt=old_attempt, attempt_id=req.attempt_id,
                        slots=dict(task.slots),
                    )
                    return
            self.backend.cancel(old_attempt)
            self._release_slot(old_attempt, at)
        if task.id in self.pending:
            return
        self._submit(task, at)

    def _cancel(self, task: SessionTask, at: float, *, by_engine: bool = False) -> None:
        if task.cancelled:
            return
        task.cancelled = True
        task.engine_cancelled = by_engine
        if by_engine:
            self.stats["engine_cancels"] += 1
        self._unready(task)
        if task.id in self.pending:
            self.pending.remove(task.id)
        if task.attempt in self.live:
            self.backend.cancel(task.attempt)
            self._release_slot(task.attempt, at)
        self._log("task_cancelled", at, task_id=task.id, revision=task.revision, by_engine=by_engine)

    def _unready(self, task: SessionTask) -> None:
        while task.id in self.ready:
            self.ready.remove(task.id)

    def _mark_ready(self, task: SessionTask) -> None:
        if task.id not in self.ready or not self.policy.fence:
            self.ready.append(task.id)

    def _valid(self, task: SessionTask, result: dict | None) -> bool:
        if not self.policy.fence:
            return result is not None
        if task.cancelled or result is None:
            return False
        if result.get("revision") != task.revision:
            return False
        return int(result.get("ledger_version", self.known_ledger)) == self.known_ledger

    # ---- speech planning, fencing, and barge-in ----------------------------
    def on_barge_in(self, at: float) -> None:
        """Barge-in stops playback only; tasks continue (unless interrupt_cancels ablation)."""
        self.stats["barge_stops"] += 1
        if self.policy.interrupt_cancels:
            for task in self.tasks.values():
                if not task.cancelled and task.delivered_rev != task.revision:
                    self._cancel(task, at, by_engine=True)

    def is_speech_valid(self, plan: SpeechPlan) -> bool:
        """Revision and ledger fence checked before and during playback."""
        if plan.kind == "result":
            task = self.tasks.get(plan.task_id or "")
            if task is None:
                return False
            if (
                self.pending_clarification is not None
                and task.id in self.pending_clarification.candidates
            ):
                return False
            if not self.policy.fence:
                return True
            ok = (
                not task.cancelled
                and plan.revision == task.revision
                and plan.ledger_version == self.known_ledger
            )
            if not ok:
                self.stats["fenced_speech"] += 1
            return ok
        if plan.kind == "approval_prompt":
            pid = plan.meta.get("proposal_id")
            return (
                self.pending_approval is not None
                and self.pending_approval.proposal_id == pid
                and self.pending_approval.state == "awaiting_approval"
                and self.pending_approval.ledger_version == self.known_ledger
            )
        if plan.kind == "clarify":
            cid = plan.meta.get("clarification_id")
            return self.pending_clarification is not None and self.pending_clarification.clarification_id == cid
        return True

    def next_speech(self, now: float) -> SpeechPlan | None:
        """Pop the next valid speech plan to synthesize and play."""
        if now < self.quiet_until:
            return None
        while self.immediate:
            best = min(
                range(len(self.immediate)),
                key=lambda i: (PRIORITY.get(self.immediate[i].kind, 5), i),
            )
            plan = self.immediate.pop(best)
            if self.is_speech_valid(plan):
                return plan
        task = self._take_ready_task()
        if task is None:
            return None
        result = dict(task.result)
        text = self._format_result_speech(task, result)
        return SpeechPlan(
            speech_id=self._next_speech_id(),
            kind="result",
            text=text,
            task_id=task.id,
            revision=int(result["revision"]),
            ledger_version=int(result.get("ledger_version", self.known_ledger)),
            result=result,
            meta={
                "tool": result.get("op"),
                "category": result.get("category"),
                "month": result.get("period"),
                "period": result.get("period"),
                "account": result.get("account"),
                "amount_cents": result.get("cents"),
                "currency": result.get("currency"),
            },
        )

    def on_speech_complete(self, plan: SpeechPlan, at: float) -> None:
        if plan.kind in ("clarify", "approval_prompt"):
            self.quiet_until = max(self.quiet_until, at + self.policy.answer_wait_s)
        elif plan.kind in ("result", "write_result", "write_declined") and self.policy.inter_reply_gap_s > 0:
            self.quiet_until = max(self.quiet_until, at + self.policy.inter_reply_gap_s)
        if plan.kind == "result" and plan.task_id in self.tasks:
            task = self.tasks[plan.task_id]
            task.delivered_rev = plan.revision
            task.heard_any = True
            task.was_cut_mid_figure = False
            if self.focus == task.id:
                self.focus = None
            self._log(
                "task_delivered", at,
                task_id=task.id, revision=plan.revision,
                ledger_version=plan.ledger_version,
                amount_cents=plan.result.get("cents") if plan.result else None,
            )

    def on_speech_cut(self, plan: SpeechPlan, reason: str, at: float, *, figure_heard: bool = False) -> None:
        if plan.kind != "result" or plan.task_id not in self.tasks:
            return
        task = self.tasks[plan.task_id]
        if figure_heard:
            task.delivered_rev = plan.revision
            task.heard_any = True
            return
        task.was_cut_mid_figure = True
        if reason == "fence":
            self.quiet_until = max(self.quiet_until, at + 0.30)
            return
        if reason == "barge" and self.policy.redeliver and self._valid(task, plan.result):
            task.result = plan.result
            if task.id not in self.ready:
                self.ready.insert(0, task.id)
                self.stats["redelivered"] += 1
                self._log("task_redeliver_queued", at, task_id=task.id, revision=plan.revision)

    def _take_ready_task(self) -> SessionTask | None:
        while True:
            task = self._peek_ready_task()
            if task is None:
                return None
            if self.policy.fence and not self._valid(task, task.result):
                self._unready(task)
                continue
            self.ready.remove(task.id)
            return task

    def _peek_ready_task(self) -> SessionTask | None:
        # Hold back reads while an approved write is in flight so we don't start speaking
        # a pre-write balance milliseconds before the write commits and advances the ledger.
        if any(t.kind == "write" and t.attempt in self.live for t in self.tasks.values()):
            return None
        # Hold back tasks whose referent is under active clarification so we never speak a candidate
        # the caller is trying to revise before they tell us which task they meant.
        blocked = set(self.pending_clarification.candidates) if self.pending_clarification is not None else set()
        eligible = [tid for tid in self.ready if tid not in blocked]
        if not eligible:
            return None
        if self.policy.order == "request":
            open_tasks = [
                t for t in sorted(self.tasks.values(), key=lambda t: t.created_at)
                if t.kind == "read" and not t.cancelled and not t.failed and t.delivered_rev != t.revision
            ]
            for task in open_tasks:
                if task.id in eligible:
                    return task
                if task.result is None or task.id in blocked:
                    return None
            return None
        if self.policy.order == "focus" and self.focus in eligible:
            return self.tasks[self.focus]
        return self.tasks[eligible[0]]

    def _queue_immediate(self, plan: SpeechPlan) -> None:
        self.immediate.append(plan)

    def _maybe_ack(self, task: SessionTask, verb: str) -> None:
        if self.policy.ack == "none":
            return
        text = "On it." if self.policy.ack == "brief" else f"{verb} {task.id}."
        self._queue_immediate(SpeechPlan(
            self._next_speech_id(), "ack", text, task_id=task.id, revision=task.revision,
        ))

    def _format_clarify(self, clar: PendingClarification) -> str:
        opts = " or ".join(clar.candidates)
        if clar.pending_changes:
            detail = ", ".join(f"{v}" for v in clar.pending_changes.values())
            return f"Which one should I update to {detail}: {opts}?"
        return f"Which one did you mean: {opts}?"

    def _format_approval_prompt(self, prop: PendingWriteProposal) -> str:
        money = format_money(prop.slots["amount_cents"], prop.slots["currency"])
        if prop.op == "transfer":
            return (
                f"Please confirm transferring {money} from {prop.slots['from_account']} "
                f"to {prop.slots['to_account']}."
            )
        return (
            f"Please confirm logging {money} for {prop.slots['category']} in {prop.slots['period']}."
        )

    def _format_write_done(self, result: dict) -> str:
        if result["op"] == "transfer":
            return f"Transfer from {result['from_account']} to {result['to_account']} is complete."
        return f"Logged your {result['category']} expense for {result['period']}."

    def _format_result_speech(self, task: SessionTask, result: dict) -> str:
        if self.policy.repair_prefix and task.was_cut_mid_figure:
            prefix = "Sorry, "
        elif task.heard_any:
            prefix = "Sorry, "
        else:
            prefix = ""
        money = format_money(result["cents"], result.get("currency", "EUR"))
        phrasing = self.policy.phrasing
        if result["op"] == "sum_spending":
            cat = result["category"]
            period = result["period"]
            if phrasing == "label-first":
                speech = f"{prefix}{cat.title()} in {period}: {money}."
            elif phrasing == "figure-first":
                speech = f"{prefix}{money}. That is your sample {cat} spending in {period}."
            else:
                speech = f"{prefix}In {period}, your sample {cat} spending was {money}."
            amounts = result.get("amounts") or []
            if self.policy.include_details and len(amounts) > 1:
                cur = result.get("currency", "EUR")
                speech += " The individual transaction amounts were " + ", ".join(
                    format_money(a, cur) for a in amounts
                ) + "."
            return speech

        account = result["account"]
        if phrasing == "label-first":
            return f"{prefix}{account.title()} balance: {money}."
        if phrasing == "figure-first":
            return f"{prefix}{money}. That is your sample {account} balance."
        return f"{prefix}Your sample {account} balance is {money}."

    def has_pending_work(self) -> bool:
        return bool(self.live or self.pending or self.ready or self.immediate)
