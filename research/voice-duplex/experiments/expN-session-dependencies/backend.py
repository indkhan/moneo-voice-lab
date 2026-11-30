"""Synthetic ledger adapter for expL's unchanged task and playback engine."""

from collections import deque
from graphlib import TopologicalSorter

from protocol import BackendEvent


POLICIES = ("serial_restart", "parallel_restart", "flat_reuse", "graph_reuse")


class FlatJoin:
    """One level of reads feeding an explicit completion counter."""

    def __init__(self, keys, launch, finish, serial):
        self.pending = deque(keys)
        self.values = {}
        self.remaining = len(keys)
        self.launch = launch
        self.finish = finish
        self.serial = serial

    def start(self):
        if self.serial:
            self.launch(self.pending.popleft(), self.done)
            return
        while self.pending:
            self.launch(self.pending.popleft(), self.done)

    def done(self, key, cents):
        self.values[key] = cents
        self.remaining -= 1
        if not self.remaining:
            self.finish(self.values)
        elif self.serial:
            self.start()


class GraphJoin:
    """Release a sum node only when its captured input nodes are complete."""

    SUM = object()

    def __init__(self, keys, launch, finish):
        self.order = TopologicalSorter({self.SUM: keys})
        self.order.prepare()
        self.values = {}
        self.launch = launch
        self.finish = finish

    def start(self):
        for key in self.order.get_ready():
            if key is self.SUM:
                self.order.done(key)
                self.finish(self.values)
            else:
                self.launch(key, self.done)

    def done(self, key, cents):
        self.values[key] = cents
        self.order.done(key)
        self.start()


class LedgerBackend:
    capabilities = frozenset({"cancel"})

    def __init__(self, loop, policy, fixture, speed):
        self.loop, self.policy = loop, policy
        self.fixture, self.speed = fixture, speed
        self.ledger_version = 0
        self.waiting = deque()
        self.active = 0
        self.jobs = []
        self.shared = {}
        self.cancelled = set()
        self.late_results = 0

    def connect(self, emit):
        self.emit = emit

    def submit(self, request):
        attempt = request.attempt_id
        period = request.slot("period")
        keys = tuple((self.ledger_version, period, member) for member in request.slot("members"))
        if not keys or len(set(keys)) != len(keys):
            raise ValueError("Expected distinct inputs to a nonempty subtotal")

        def finish(values):
            # Tag the aggregate with the snapshot captured at submission, not completion.
            payload = {"cents": sum(values.values()), "category": request.slot("category"),
                       "period": period, "ledger_version": keys[0][0]}
            if attempt in self.cancelled:
                self.late_results += 1
            self.emit(BackendEvent("result", attempt, request.task_id, request.revision, payload))

        def launch(key, done):
            self.read(request, key, done)

        if self.policy == "graph_reuse":
            join = GraphJoin(keys, launch, finish)
        else:
            join = FlatJoin(keys, launch, finish, serial=self.policy == "serial_restart")
        join.start()

    def revise(self, attempt_id, request):
        return False

    def cancel(self, attempt_id):
        # A read-only connector with non-abortable calls. Both queued and in-flight
        # work still finish; this intentionally exercises late result fencing.
        self.cancelled.add(attempt_id)

    def change_ledger(self):
        self.ledger_version += 1
        self.emit(BackendEvent("ledger", payload={"version": self.ledger_version}))

    def read(self, request, key, done):
        reuse = self.policy in ("flat_reuse", "graph_reuse")
        scoped = (request.task_id, key)
        job = self.shared.get(scoped) if reuse else None
        if job is None:
            job = {"key": key, "started": None, "ended": None,
                   "value": None, "consumers": []}
            self.jobs.append(job)
            self.waiting.append(job)
            if reuse:
                self.shared[scoped] = job
        if job["ended"] is not None:
            self.loop.after(0, done, key, job["value"])
        else:
            job["consumers"].append(done)
        self.pump()

    def pump(self):
        while self.active < 3 and self.waiting:
            job = self.waiting.popleft()
            self.active += 1
            job["started"] = self.loop.now
            self.loop.after(self.fixture[job["key"]][1] * self.speed, self.finish_read, job)

    def finish_read(self, job):
        job["ended"] = self.loop.now
        key = job["key"]
        job["value"] = self.fixture[key][0]
        self.active -= 1
        consumers, job["consumers"] = job["consumers"], []
        for done in consumers:
            done(key, job["value"])
        self.pump()
