"""Discrete-event replay of typed intent updates and synthetic read workers."""

from dataclasses import dataclass
from hashlib import blake2s
from heapq import heappop, heappush
from itertools import count


READ_TOOLS = frozenset({"spending_total"})
AMOUNT_PLAYBACK_MS = 120


@dataclass(frozen=True)
class Intent:
    subject: str
    period: str = "this_month"
    view: str = "total"
    owner: str = "owner-a"
    tool: str = "spending_total"

    def read_key(self, source_revision):
        return ReadKey(self.owner, self.tool, self.subject, self.period, source_revision)


@dataclass(frozen=True)
class ReadKey:
    owner: str
    tool: str
    subject: str
    period: str
    source_revision: int


def synthetic_read(key):
    if key.tool not in READ_TOOLS:
        raise PermissionError(f"Read worker cannot run {key.tool}")
    # Stable, distinguishable fictional totals. This is not a financial calculation.
    payload = f"{key.owner}:{key.tool}:{key.subject}:{key.period}:{key.source_revision}"
    return 100 + int.from_bytes(blake2s(payload.encode(), digest_size=4).digest(), "big") % 500_000


@dataclass(frozen=True)
class Event:
    at_ms: int
    kind: str
    task: str | None = None
    version: int = 0
    intent: Intent | None = None


@dataclass(frozen=True)
class Policy:
    name: str
    stability_ms: int | None = None
    reserved_slots: int = 0
    serial: bool = False
    check_at_delivery: bool = True


POLICIES = (
    Policy("final_serial", serial=True),
    Policy("final_only"),
    Policy("eager", stability_ms=0),
    Policy("stable", stability_ms=250),
    Policy("guarded", stability_ms=250, reserved_slots=1),
    Policy("unchecked_delivery", stability_ms=250, reserved_slots=1, check_at_delivery=False),
)


@dataclass
class Task:
    version: int = 0
    intent: Intent | None = None
    updated_ms: int = 0
    final_ms: int | None = None
    cancelled: bool = False
    published_version: int = 0


@dataclass
class Job:
    id: int
    key: ReadKey
    started_ms: int
    ready_ms: int
    speculative: bool
    cancel_requested: bool = False
    stopped_ms: int | None = None
    completed: bool = False


@dataclass(frozen=True)
class Answer:
    task: str
    version: int
    intent: Intent
    job_id: int
    key: ReadKey
    cents: int


class Replay:
    def __init__(self, events, policy, slots, cancel_ms, read_duration, trace=False):
        self.policy = policy
        self.slots = 1 if policy.serial else slots
        self.cancel_ms = cancel_ms
        self.read_duration = read_duration
        self.source_revision = 1
        self.tasks = {}
        self.cache = {}
        self.running = {}
        self.jobs = []
        self.deliveries = []
        self.peak_workers = 0
        self.gate_drops = 0
        self.blocked_intents = 0
        self.statuses = []
        self.cancelled_tasks = []
        self.clarifications = []
        self.user_speaking = False
        self.pending_amount = None
        self.tokens = count()
        self.queue = []
        self.trace = [] if trace else None
        for event in events:
            self.schedule(event.at_ms, 0, "input", event)

    def schedule(self, at_ms, priority, kind, data=None):
        token = next(self.tokens)
        heappush(self.queue, (at_ms, priority, token, kind, data))
        return token

    def log(self, kind, **fields):
        if self.trace is not None:
            self.trace.append({"at_ms": self.now, "kind": kind, **fields})

    def run(self):
        while self.queue:
            self.now = self.queue[0][0]
            # Input events win exact ties with completions and amount playback.
            while self.queue and self.queue[0][0] == self.now:
                _, _, token, kind, data = heappop(self.queue)
                if kind == "input":
                    self.receive(data)
                elif kind in {"complete", "abort"}:
                    self.finish(data, complete=kind == "complete")
                elif kind == "speak":
                    self.speak(token, data)
            self.schedule_work()
            self.schedule_amount()
        return self

    def receive(self, event):
        self.log("input", event=event)
        if event.kind in {"partial", "final"}:
            if event.task is None:
                self.clarifications.append(event.kind)
                self.log("clarify", command=event.kind)
            else:
                self.update_task(event)
        elif event.kind in {"cancel", "status"}:
            task = self.tasks.get(event.task)
            if task is None:
                self.clarifications.append(event.kind)
                self.log("clarify", command=event.kind)
            elif event.kind == "status":
                state = self.task_status(task)
                self.statuses.append((event.task, state))
                self.log("status", task=event.task, state=state)
            elif not task.cancelled:
                task.cancelled = True
                self.cancelled_tasks.append(event.task)
                self.log("cancel_task", task=event.task)
        elif event.kind == "speech_start":
            self.user_speaking = True
            if self.pending_amount is not None:
                self.log("stop_playback")
                self.pending_amount = None
        elif event.kind == "speech_end":
            self.user_speaking = False
        elif event.kind == "source" and event.version > self.source_revision:
            self.source_revision = event.version
            self.cache.clear()

    def update_task(self, event):
        task = self.tasks.setdefault(event.task, Task())
        if task.cancelled or event.version < task.version:
            self.log("ignore_update", task=event.task, version=event.version)
            return
        if event.version == task.version:
            if task.final_ms is not None or event.intent != task.intent:
                self.log("ignore_update", task=event.task, version=event.version)
                return
        else:
            if event.intent != task.intent:
                task.updated_ms = self.now
            task.version = event.version
            task.intent = event.intent
            task.final_ms = None
            if event.intent is not None and event.intent.tool not in READ_TOOLS:
                self.blocked_intents += 1
                self.log("outside_read_path", task=event.task, tool=event.intent.tool)
        if event.kind == "final":
            task.final_ms = self.now
        elif self.policy.stability_ms:
            due = task.updated_ms + self.policy.stability_ms
            if due > self.now:
                self.schedule(due, 1, "wake")

    def task_status(self, task):
        if task.cancelled:
            return "cancelled"
        if task.published_version == task.version:
            return "answered"
        if task.intent is None or task.intent.tool not in READ_TOOLS:
            return "outside_read_path"
        key = task.intent.read_key(self.source_revision)
        if key in self.cache:
            return "ready" if task.final_ms is not None else "waiting_for_final"
        if any(job.key == key and not job.cancel_requested for job in self.running.values()):
            return "working"
        return "queued" if task.final_ms is not None else "listening"

    def live_reads(self):
        for task_id, task in self.tasks.items():
            if task.cancelled or task.published_version == task.version:
                continue
            if task.intent is not None and task.intent.tool in READ_TOOLS:
                yield task_id, task, task.intent.read_key(self.source_revision)

    def schedule_work(self):
        confirmed = {}
        speculative = {}
        retainable = set()
        for _, task, key in self.live_reads():
            if key in self.cache:
                continue
            if task.final_ms is not None:
                confirmed[key] = min(confirmed.get(key, task.final_ms), task.final_ms)
            elif self.policy.stability_ms is not None:
                retainable.add(key)
                if self.now >= task.updated_ms + self.policy.stability_ms:
                    speculative[key] = None

        demands = dict.fromkeys(sorted(confirmed, key=confirmed.get))
        demands.update(speculative)
        running_keys = set()
        for job in self.running.values():
            if job.cancel_requested:
                continue
            if job.key in demands or job.key in retainable:
                running_keys.add(job.key)
            else:
                job.cancel_requested = True
                self.schedule(self.now + self.cancel_ms, 1, "abort", job.id)
                self.log("request_read_cancel", job=job.id)

        speculative_limit = self.slots - self.policy.reserved_slots
        speculative_active = sum(job.key not in confirmed for job in self.running.values())
        for key in demands:
            if len(self.running) == self.slots:
                break
            if key in running_keys:
                continue
            is_speculative = key not in confirmed
            if is_speculative and speculative_active >= speculative_limit:
                break
            job = Job(len(self.jobs), key, self.now, self.now + self.read_duration(key), is_speculative)
            self.jobs.append(job)
            self.running[job.id] = job
            self.peak_workers = max(self.peak_workers, len(self.running))
            self.schedule(job.ready_ms, 1, "complete", job.id)
            self.log("start_read", job=job.id, key=key, speculative=is_speculative)
            speculative_active += is_speculative

    def finish(self, job_id, complete):
        job = self.running.pop(job_id, None)
        if job is None:
            return
        job.stopped_ms = self.now
        job.completed = complete
        if complete and job.key.source_revision == self.source_revision:
            self.cache.setdefault(job.key, (job.id, synthetic_read(job.key)))
        self.log("complete_read" if complete else "abort_read", job=job_id,
                 after_cancel=job.cancel_requested, source_revision=job.key.source_revision)

    def schedule_amount(self):
        if self.user_speaking or self.pending_amount is not None:
            return
        ready = [(task_id, task, key) for task_id, task, key in self.live_reads()
                 if task.final_ms is not None and key in self.cache]
        if not ready:
            return
        task_id, task, key = min(ready, key=lambda item: item[1].final_ms)
        job_id, cents = self.cache[key]
        answer = Answer(task_id, task.version, task.intent, job_id, key, cents)
        self.pending_amount = self.schedule(self.now + AMOUNT_PLAYBACK_MS, 2, "speak", answer)
        self.log("prepare_amount", answer=answer)

    def speak(self, token, answer):
        if self.pending_amount != token:
            return
        self.pending_amount = None
        task = self.tasks[answer.task]
        if self.policy.check_at_delivery and (
            task.cancelled or task.final_ms is None or task.version != answer.version
            or task.intent != answer.intent or answer.key != task.intent.read_key(self.source_revision)
        ):
            self.gate_drops += 1
            self.log("drop_amount", answer=answer)
            return
        task.published_version = answer.version
        self.deliveries.append((self.now, answer))
        self.log("deliver_amount", answer=answer)
