"""Foreground controller and session manager for a backend-agnostic duplex voice engine.

The engine consumes labelled listening events (speech onset, partial and final
utterances), talks through a single playback lane and delegates work to any
`protocol.Backend`. Speech, tasks and delivery have separate lifecycles.
Behaviour that competes in the experiment is set by `Policy`.
"""

from dataclasses import dataclass, field, replace

from protocol import Request
from sim import fmt_cents, unit


@dataclass(frozen=True)
class Policy:
    name: str
    concurrency: int = 6              # attempts in flight; 1 = serial
    foreground_local: bool = True     # small talk answered locally instead of via the backend
    speculative: bool = False         # submit on a partial request
    revise: bool = False              # use backend.revise() when a request changes
    fence: bool = True                # revision/cancel/ledger checks at accept, start and figure
    redeliver: bool = True            # re-speak a result whose figure was cut
    interrupt_cancels: bool = False   # control: barge-in cancels outstanding work
    barge: str = "classifier"         # "naive": any speech stops playback; "classifier": backchannels don't
    order: str = "completion"         # "completion", "request", "focus"
    ambiguous: str = "clarify"        # "clarify" or "guess" (most recent task)
    keep_late: bool = True            # keep results that land after cancel for a later resume
    ack: str = "each"                 # "each", "skip_ready", "coalesce" pending start acks, "none"
    priority: str = "fifo"            # "fifo" or "conversation_first" for non-result speech
    batch: int = 1                    # results per utterance when several are ready
    local_ms: float = 250.0           # foreground reply time for small talk
    gap_ms: float = 150.0             # pause after the user's endpoint before speaking
    answer_wait_ms: float = 1500.0    # floor held open after asking a question
    yield_ms: float = 0.0             # pause between the engine's own utterances to let the caller in
    naive_ms: float = 200.0
    classifier_ms: float = 300.0
    bc_false_stop: float = 0.0        # classifier errors: a backchannel stops playback
    floor_miss: float = 0.0           # classifier errors: a floor-take is talked through


@dataclass
class Task:
    id: str
    slots: dict
    kind: str
    created: float
    revision: int = 1
    final: bool = False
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
    parent: str | None = None


class Engine:
    def __init__(self, loop, backend, speaker, policy):
        self.loop, self.backend, self.speaker, self.p = loop, backend, speaker, policy
        backend.connect(self.on_backend)
        self.tasks: dict[str, Task] = {}
        self.attempt_task = {}            # attempt_id -> (task_id, revision)
        self.live = set()                 # attempts the engine still wants
        self.pending = []                 # task ids waiting for a slot
        self.immediate = []               # non-result utterances, FIFO
        self.ready = []                   # task ids with a result to deliver, in arrival order
        self.mentions = []                # most recent last
        self.focus = None
        self.known_ledger = 0
        self.user_speaking = None         # id of the utterance being spoken
        self.awaiting = set()             # utterances spoken but not yet final
        self.quiet_until = 0.0
        self.speaking = {}                # label -> (task, result) in playback
        self.stats = {"attempts": 0, "clarifications": 0, "guessed": 0, "barge_stops": 0,
                      "engine_cancels": 0, "fenced_results": 0, "gated": 0, "resubmits_ledger": 0, "reasked": 0}
        self._pump_at = None
        self.preparing = 0                # local replies being generated

    # ---- listening side -------------------------------------------------
    def on_user_start(self, utt_id, backchannel):
        self.user_speaking = utt_id
        self.awaiting.add(utt_id)
        if self.speaker.speaking:
            if self.p.barge == "naive":
                self.loop.after(self.p.naive_ms, self._barge_check, utt_id)
            else:
                draw = unit("barge", utt_id, self.loop.now)
                stop = draw < self.p.bc_false_stop if backchannel else draw >= self.p.floor_miss
                if stop:
                    self.loop.after(self.p.classifier_ms, self._barge_check, utt_id)

    def _barge_check(self, utt_id):
        if self.user_speaking == utt_id and self.speaker.speaking:
            self.stats["barge_stops"] += 1
            self.speaker.stop("barge")
            if self.p.interrupt_cancels:
                for task in self.tasks.values():
                    if not task.cancelled and task.delivered_rev != task.revision:
                        self._cancel(task, by_engine=True)

    def on_user_end(self, utt_id):
        if self.user_speaking == utt_id:
            self.user_speaking = None

    def on_user_partial(self, utt):
        if self.p.speculative and utt["kind"] == "request" and utt["label"] not in self.tasks:
            task = Task(utt["label"], dict(utt["slots"]), utt.get("task_kind", "read"), self.loop.now)
            self.tasks[task.id] = task
            self._submit(task)

    def on_user_final(self, utt):
        self.awaiting.discard(utt["id"])
        self.quiet_until = self.loop.now + self.p.gap_ms
        getattr(self, "_u_" + utt["kind"])(utt)
        self.pump()

    # ---- utterance handlers ----------------------------------------------
    def _u_backchannel(self, utt):
        pass

    def _u_stop(self, utt):
        if self.speaker.speaking:
            self.speaker.stop("barge")

    def _u_chat(self, utt):
        if self.p.foreground_local:
            self.preparing += 1
            self.loop.after(self.p.local_ms, self._reply, utt["id"])
        else:
            task = Task("chat:" + utt["id"], {"reply_to": utt["id"]}, "chat", self.loop.now, final=True)
            self.tasks[task.id] = task
            self._submit(task)

    def _reply(self, reply_to):
        self.preparing -= 1
        self._say_now({"kind": "reply", "parts": [("Sure, happy to help with that.", None)],
                       "meta": {"reply_to": reply_to}})

    def _u_request(self, utt):
        label, slots = utt["label"], dict(utt["slots"])
        self._mention(label)
        task = self.tasks.get(label)
        if task is None:
            task = Task(label, slots, utt.get("task_kind", "read"), self.loop.now, final=True)
            self.tasks[label] = task
            self._submit(task)
        else:
            task.final = True
            if task.slots != slots:
                self._revise(task, slots)
            elif task.result and task.result["revision"] == task.revision:
                self._mark_ready(task)
        self._ack(task, "Okay, checking")

    def _u_correct(self, utt):
        task = self._resolve(utt)
        if task is None:
            return
        self._revive(task)
        self._revise(task, {**task.slots, **utt["changes"]})
        self._ack(task, "Got it,")

    def _u_cancel(self, utt):
        task = self._resolve(utt)
        if task is not None:
            self._cancel(task)
            self._say_now(self._plain("ack", f"Okay, I've dropped {task.id}.", task))

    def _u_cancel_all(self, utt):
        for task in self.tasks.values():
            self._cancel(task)
        self._say_now(self._plain("ack", "Okay, I've stopped everything.", None))

    def _u_resume(self, utt):
        task = self._resolve(utt)
        if task is None:
            return
        task.cancelled = task.engine_cancelled = False
        late = task.late.get(task.revision)
        if self.p.keep_late and late and late["ledger_version"] == self.known_ledger:
            task.result = late
            self._mark_ready(task)
        elif task.attempt not in self.live:
            self._submit(task)
        self._say_now(self._plain("ack", f"Okay, back on {task.id}.", task))

    def _u_status(self, utt):
        task = self._resolve(utt)
        if task is None:
            return
        self._revive(task)
        if task.id in self.ready:
            self.focus = task.id
        elif task.delivered_rev == task.revision and not task.cancelled:
            self.focus = task.id
            self._mark_ready(task)        # repeat the delivered answer on request
        else:
            self._say_now(self._plain("status", f"Still working on {task.id}.", task))
            self.focus = task.id

    def _u_branch(self, utt):
        base = self._resolve(utt)
        if base is None:
            return
        task = Task(utt["label"], {**base.slots, **utt["changes"]}, base.kind, self.loop.now,
                    final=True, parent=base.id)
        self.tasks[task.id] = task
        self._mention(task.id)
        self._submit(task)
        self._ack(task, "Sure, also checking")

    # ---- task mechanics ----------------------------------------------------
    def _mention(self, label):
        if label in self.mentions:
            self.mentions.remove(label)
        self.mentions.append(label)

    def _resolve(self, utt):
        ref = utt.get("ref")
        if ref == "ambiguous":
            if self.p.ambiguous == "clarify":
                self.stats["clarifications"] += 1
                options = " or ".join(utt["candidates"])
                self._say_now({"kind": "clarify", "parts": [(f"Which one, {options}?", None)],
                               "meta": {"for": utt["id"]}})
                return None
            self.stats["guessed"] += 1
            ref = "last"
        if ref == "last":
            ref = self.mentions[-1] if self.mentions else None
        task = self.tasks.get(ref)
        if task is not None:
            self._mention(task.id)
            self.focus = task.id
        return task

    def _revive(self, task):
        if task.engine_cancelled:
            task.cancelled = task.engine_cancelled = False
            if task.attempt not in self.live:
                self._submit(task)

    def _request(self, task):
        task.attempts += 1
        attempt = f"{task.id}@{task.revision}#{task.attempts}"
        self.attempt_task[attempt] = (task.id, task.revision)
        slots = tuple(sorted(task.slots.items()))
        text = (f"Total {task.slots.get('category')} spending for {task.slots.get('period')}"
                if task.kind != "chat" else "Reply to the caller's small talk")
        return Request(task.id, task.revision, attempt, task.kind, text, slots)

    def _submit(self, task):
        if task.id in self.pending:
            return
        if len(self.live) >= self.p.concurrency:
            self.pending.append(task.id)
            return
        request = self._request(task)
        task.attempt = request.attempt_id
        self.live.add(request.attempt_id)
        self.stats["attempts"] += 1
        self.backend.submit(request)

    def _release_slot(self, attempt):
        self.live.discard(attempt)
        while self.pending and len(self.live) < self.p.concurrency:
            task = self.tasks[self.pending.pop(0)]
            if not task.cancelled and not task.failed:
                self._submit(task)

    def _revise(self, task, slots):
        task.revision += 1
        task.slots = slots
        task.result = None
        self._unready(task)
        if self.p.fence and task.id in self.speaking:
            self.speaker.stop("superseded")
        old = task.attempt
        if old in self.live:
            if self.p.revise and "revise" in self.backend.capabilities:
                request = self._request(task)
                if self.backend.revise(old, request):
                    self.live.discard(old)
                    self.live.add(request.attempt_id)
                    task.attempt = request.attempt_id
                    self.stats["attempts"] += 1
                    return
            self.backend.cancel(old)
            self._release_slot(old)
        if task.id in self.pending:
            return
        self._submit(task)

    def _cancel(self, task, by_engine=False):
        if task.cancelled:
            return
        task.cancelled = True
        task.engine_cancelled = by_engine
        self.stats["engine_cancels"] += by_engine
        self._unready(task)
        if task.id in self.pending:
            self.pending.remove(task.id)
        if task.attempt in self.live:
            self.backend.cancel(task.attempt)
            self._release_slot(task.attempt)
        if task.id in self.speaking:
            self.speaker.stop("cancelled")

    def _unready(self, task):
        while task.id in self.ready:
            self.ready.remove(task.id)

    def _mark_ready(self, task):
        if task.id not in self.ready or not self.p.fence:
            self.ready.append(task.id)

    def _valid(self, task, result):
        if not self.p.fence:
            return True
        return (not task.cancelled and task.final and result is not None
                and result["revision"] == task.revision
                and result["ledger_version"] == self.known_ledger)

    # ---- backend side ------------------------------------------------------
    def on_backend(self, ev):
        if ev.kind == "ledger":
            self._ledger(ev.payload["version"])
        elif ev.kind == "result":
            self._result(ev)
        elif ev.kind == "error":
            self._error(ev)
        self.pump()

    def _result(self, ev):
        task_id, revision = self.attempt_task.get(ev.attempt_id, (None, None))
        task = self.tasks.get(task_id)
        if task is None:
            return
        if task.kind == "chat":
            if ev.attempt_id in self.live:
                self._release_slot(ev.attempt_id)
                self._say_now({"kind": "reply", "parts": [("Sure, happy to help with that.", None)],
                               "meta": {"reply_to": task.slots["reply_to"]}})
            return
        result = {**ev.payload, "revision": revision}
        current = ev.attempt_id in self.live
        if self.p.fence and (not current or revision != task.revision or task.cancelled):
            self.stats["fenced_results"] += 1
            if self.p.keep_late and revision == task.revision:
                task.late[revision] = result
            return
        if current:
            self._release_slot(ev.attempt_id)
        if task.cancelled:
            task.late[revision] = result
            return
        task.result = result
        if self.p.fence and result["ledger_version"] != self.known_ledger:
            self.stats["resubmits_ledger"] += 1
            task.result = None
            self._submit(task)
            return
        if task.final:
            self._mark_ready(task)

    def _error(self, ev):
        task_id, _ = self.attempt_task.get(ev.attempt_id, (None, None))
        task = self.tasks.get(task_id)
        if task is None or ev.attempt_id not in self.live:
            return
        self._release_slot(ev.attempt_id)
        if task.retries < 1:
            task.retries += 1
            self._submit(task)
        else:
            task.failed = True
            self._say_now(self._plain("fail", f"Sorry, I couldn't get {task.id}.", task))

    def _ledger(self, version):
        self.known_ledger = version
        for task in self.tasks.values():
            result = task.result
            if self.p.fence and result and result["ledger_version"] != version and not task.cancelled \
                    and task.delivered_rev != task.revision:
                self.stats["resubmits_ledger"] += 1
                task.result = None
                self._unready(task)
                if task.attempt not in self.live:
                    self._submit(task)

    # ---- speaking side -----------------------------------------------------
    def _plain(self, kind, text, task):
        return {"kind": kind, "parts": [(text, None)], "meta": {"label": task.id if task else None}}

    def _ack(self, task, verb):
        if self.p.ack == "none":
            return
        period = task.slots.get("period")
        text = "On it." if self.p.ack == "brief" else f"{verb} {task.id} for {period}."
        utt = self._plain("ack", text, task)
        utt["meta"]["start_ack"] = verb == "Okay, checking"
        self._say_now(utt)

    PRIORITY = {"clarify": 0, "reply": 1, "fail": 2, "status": 3, "ack": 4}

    def _pop_immediate(self):
        if not self.immediate:
            return None
        if self.p.priority == "conversation_first":
            best = min(range(len(self.immediate)),
                       key=lambda i: (self.PRIORITY[self.immediate[i]["kind"]], i))
            utt = self.immediate.pop(best)
        else:
            utt = self.immediate.pop(0)
        if utt["kind"] != "ack" or not utt["meta"].get("start_ack"):
            return utt
        if self.p.ack == "coalesce":
            group = [utt] + [u for u in self.immediate if u["kind"] == "ack" and u["meta"].get("start_ack")]
            self.immediate = [u for u in self.immediate if u not in group]
            labels = []
            for u in group:
                t = self.tasks.get(u["meta"]["label"])
                if t and not t.cancelled and t.id not in self.ready and t.id not in labels:
                    labels.append(t.id)
            if not labels:
                return self._pop_immediate()
            names = labels[0] if len(labels) == 1 else ", ".join(labels[:-1]) + " and " + labels[-1]
            return {"kind": "ack", "parts": [(f"Okay, checking {names}.", None)], "meta": {"labels": labels}}
        task = self.tasks.get(utt["meta"]["label"])
        if self.p.ack == "skip_ready" and task is not None and (task.cancelled or task.id in self.ready):
            return self._pop_immediate()
        return utt

    def _say_now(self, utt):
        self.immediate.append(utt)
        self.pump()

    def _next_result(self):
        order = self.p.order
        if order == "request":
            open_tasks = [t for t in sorted(self.tasks.values(), key=lambda t: t.created)
                          if t.kind != "chat" and not t.cancelled and not t.failed and t.final
                          and t.delivered_rev != t.revision]
            for task in open_tasks:
                if task.id in self.ready:
                    return task
                if task.result is None:
                    return None            # head-of-line wait
            return None
        if order == "focus" and self.focus in self.ready:
            return self.tasks[self.focus]
        return self.tasks[self.ready[0]] if self.ready else None

    def _take_result(self):
        while True:
            task = self._next_result()
            if task is None:
                return None
            if self.p.fence and not self._valid(task, task.result):
                self._unready(task)
                continue
            self.ready.remove(task.id)
            return task

    def _figure(self, task, result, style):
        period = result["period"]
        prefix = "Update, " if task.heard_any else ""
        meta = {"label": task.id, "category": result["category"], "period": period,
                "cents": result["cents"], "revision": result["revision"]}
        if style == "full":
            return [(f"{prefix}{task.id} for {period}: ", None), (fmt_cents(result["cents"]), meta), (". ", None)]
        return [(f"{prefix}{task.id}, ", None), (fmt_cents(result["cents"]), meta), ("; ", None)]

    def pump(self):
        if self.speaker.speaking or self.user_speaking or self.awaiting:
            return
        now = self.loop.now
        if now < self.quiet_until:
            if self._pump_at != self.quiet_until:
                self._pump_at = self.quiet_until
                self.loop.at(self.quiet_until, self.pump)
            return
        utt = self._pop_immediate()
        if utt is not None:
            self.speaker.say(utt, self._spoken)
            return
        if self.preparing and self.p.priority == "conversation_first":
            return                        # the reply is seconds away from being due; keep the floor for it
        first = self._take_result()
        if first is None:
            return
        batch = [(first, first.result)]
        while len(batch) < self.p.batch:
            task = self._take_result()
            if task is None:
                break
            batch.append((task, task.result))
        periods = {r["period"] for _, r in batch}
        if len(batch) > 1 and len(periods) == 1:
            # a shared period is said once; each figure keeps its own label
            parts = [(f"For {periods.pop()}: ", None)]
            for task, result in batch:
                parts += self._figure(task, result, "compact")
        else:
            parts = [p for task, result in batch for p in self._figure(task, result, "full")]
        utt = {"kind": "result", "parts": parts, "meta": {"labels": [t.id for t, _ in batch]}}
        self.speaking = {t.id: (t, r) for t, r in batch}
        self.speaker.say(utt, self._result_spoken, self._gate if self.p.fence else None)

    def _gate(self, meta):
        task, result = self.speaking[meta["label"]]
        ok = self._valid(task, result)
        if not ok:
            self.stats["gated"] += 1
        return ok

    def _spoken(self, entry):
        self.quiet_until = max(self.quiet_until, self.loop.now + self.p.yield_ms)
        if entry["kind"] == "clarify" and entry["completed"]:
            self.quiet_until = self.loop.now + self.p.answer_wait_ms   # leave room for the answer
        if entry["cut"] == "barge" and self.p.redeliver and entry["kind"] in ("clarify", "fail"):
            self.stats["reasked"] += 1
            self.immediate.insert(0, {"kind": entry["kind"], "parts": [(entry["text"], None)],
                                      "meta": entry["meta"]})
        self.pump()

    def _result_spoken(self, entry):
        self.quiet_until = max(self.quiet_until, self.loop.now + self.p.yield_ms)
        speaking, self.speaking = self.speaking, {}
        heard = {f["meta"]["label"] for f in entry["figures"] if f["heard"]}
        requeue = []
        for label, (task, result) in speaking.items():
            if label in heard:
                task.delivered_rev = result["revision"]
                task.heard_any = True
                if self.focus == task.id:
                    self.focus = None
            elif entry["cut"] is not None and (self.p.redeliver or entry["cut"] != "barge") \
                    and self._valid(task, result) and not task.cancelled:
                task.result = result
                requeue.append(task.id)
        self.ready[0:0] = requeue
        self.pump()


POLICIES = (
    # controls
    Policy("serial", concurrency=1),
    Policy("interrupt_cancels", interrupt_cancels=True),
    Policy("concurrent_unfenced", fence=False),
    Policy("delegate_everything", foreground_local=False),
    Policy("concurrent_naive_barge", barge="naive"),
    Policy("concurrent_no_redeliver", redeliver=False),
    Policy("concurrent_guess_ref", ambiguous="guess"),
    # reference and one-knob alternatives
    Policy("concurrent"),
    Policy("ack_skip_ready", ack="skip_ready"),
    Policy("ack_coalesce", ack="coalesce"),
    Policy("ack_none", ack="none"),
    Policy("ack_brief", ack="brief"),
    Policy("conversation_first", priority="conversation_first"),
    Policy("order_request", order="request"),
    Policy("order_focus", order="focus"),
    Policy("batch3", batch=3),
    Policy("yield700", yield_ms=700),
    Policy("speculative", speculative=True),
    Policy("speculative_revise", speculative=True, revise=True),
    # combinations
    Policy("combined", ack="coalesce", priority="conversation_first", batch=3, order="focus",
           speculative=True, revise=True, yield_ms=700),
    Policy("combined_no_batch", ack="coalesce", priority="conversation_first", order="focus",
           speculative=True, revise=True, yield_ms=700),
    Policy("combined_no_yield", ack="coalesce", priority="conversation_first", batch=3, order="focus",
           speculative=True, revise=True),
    Policy("lean", ack="brief", priority="conversation_first", speculative=True, revise=True),
)


def policy(name):
    return next(p for p in POLICIES if p.name == name)


__all__ = ["Engine", "Policy", "POLICIES", "policy", "replace"]
