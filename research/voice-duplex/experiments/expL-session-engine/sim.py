"""Deterministic discrete-event clock, simulated backend, speaker and synthetic ledger."""

import heapq
import math
from hashlib import blake2s

from protocol import BackendEvent


def unit(*parts):
    """Stable value in (0, 1) from any hashable parts."""
    digest = blake2s(repr(parts).encode(), digest_size=8).digest()
    return (int.from_bytes(digest, "big") + 0.5) / 2**64


def lognormal(median, sigma, *parts):
    u = unit(*parts)
    # inverse normal via Acklam-free approximation: Box-Muller on two hashed uniforms
    v = unit("v", *parts)
    z = math.sqrt(-2 * math.log(u)) * math.cos(2 * math.pi * v)
    return median * math.exp(sigma * z)


def ledger_cents(category, period, version):
    """Synthetic ledger: total spending in cents for a category and period."""
    return 500 + int(unit("ledger", category, period, version) * 40_000)


class Loop:
    def __init__(self):
        self.now = 0.0
        self._heap = []
        self._seq = 0

    def at(self, t, fn, *args):
        self._seq += 1
        heapq.heappush(self._heap, (max(t, self.now), self._seq, fn, args))

    def after(self, dt, fn, *args):
        self.at(self.now + dt, fn, *args)

    def run(self, until=600_000):
        while self._heap and self._heap[0][0] <= until:
            t, _, fn, args = heapq.heappop(self._heap)
            self.now = t
            fn(*args)
        return self.now


class SimBackend:
    """A generic reasoning backend with heavy-tailed, out-of-order completion.

    Service time depends only on the episode seed and the work requested, so
    every policy sees the same time for the same query. Cancellation takes
    effect after `cancel_ms`; a result that completes before then is still
    emitted, as real connectors do. Duplicate results and failures are injected
    from the same hashed stream.
    """

    capabilities = frozenset({"cancel", "revise"})
    MEDIANS = {"read": 900.0, "investigate": 2800.0, "chat": 700.0}

    def __init__(self, loop, seed, *, cancel_ms=150, dup_p=0.05, fail_p=0.03,
                 revise_factor=0.6, sigma=0.6, speed=1.0):
        self.loop, self.seed = loop, seed
        self.cancel_ms, self.dup_p, self.fail_p = cancel_ms, dup_p, fail_p
        self.revise_factor, self.sigma, self.speed = revise_factor, sigma, speed
        self.ledger_version = 0
        self.live = {}                 # attempt_id -> token
        self.busy_ms = 0.0
        self.submitted = 0
        self._emit = None

    def connect(self, emit):
        self._emit = emit

    def _service(self, request, salt):
        key = (self.seed, request.kind, request.slots, request.text if request.kind == "chat" else "", salt)
        return lognormal(self.MEDIANS[request.kind] * self.speed, self.sigma, *key)

    def _start(self, request, duration):
        token = object()
        self.live[request.attempt_id] = token
        self.submitted += 1
        started = self.loop.now
        fail = unit(self.seed, "fail", request.attempt_id) < self.fail_p
        dup = unit(self.seed, "dup", request.attempt_id) < self.dup_p

        def finish():
            if self.live.get(request.attempt_id) is not token:
                return
            del self.live[request.attempt_id]
            self.busy_ms += self.loop.now - started
            if fail:
                self._emit(BackendEvent("error", request.attempt_id, request.task_id, request.revision,
                                        {"reason": "simulated failure"}))
                return
            payload = self._answer(request)
            event = BackendEvent("result", request.attempt_id, request.task_id, request.revision, payload)
            self._emit(event)
            if dup:
                self.loop.after(40, self._emit, event)

        self.loop.after(duration, finish)

    def _answer(self, request):
        if request.kind == "chat":
            return {"text": "reply", "reply_to": request.slot("reply_to")}
        cents = ledger_cents(request.slot("category"), request.slot("period"), self.ledger_version)
        return {"cents": cents, "ledger_version": self.ledger_version,
                "category": request.slot("category"), "period": request.slot("period")}

    def submit(self, request):
        n = int(request.attempt_id.rsplit("#", 1)[-1]) if "#" in request.attempt_id else 0
        self._start(request, self._service(request, n))

    def cancel(self, attempt_id):
        token = self.live.get(attempt_id)
        if token is None:
            return

        def drop():
            if self.live.get(attempt_id) is token:
                del self.live[attempt_id]
                self.busy_ms += self.cancel_ms

        self.loop.after(self.cancel_ms, drop)

    def revise(self, attempt_id, request):
        """Reuse partial work: the revised query costs `revise_factor` of a fresh one."""
        if attempt_id not in self.live:
            return False
        del self.live[attempt_id]
        self._start(request, self._service(request, "rev") * self.revise_factor)
        return True

    def change_ledger(self, notify_delay=80):
        self.ledger_version += 1
        version = self.ledger_version
        self.loop.after(notify_delay, self._emit, BackendEvent("ledger", payload={"version": version}))


def fmt_cents(cents):
    euros, rest = divmod(cents, 100)
    return f"{euros} euros and {rest} cents" if rest else f"{euros} euros"


class Speaker:
    """Single playback lane. Logs exactly which spans, and which figures, reached the listener.

    An utterance is dict(kind, parts=[(text, figure_meta_or_None)], meta). Each figure is
    gated just before its first sample; a failed gate stops playback there.
    """

    def __init__(self, loop, *, chars_per_s=15.0, first_audio_ms=120.0, stop_ms=40.0):
        self.loop = loop
        self.cps, self.first_audio_ms, self.stop_ms = chars_per_s, first_audio_ms, stop_ms
        self.log = []
        self.current = None
        self.listeners = []
        self._token = None

    @property
    def speaking(self):
        return self.current is not None

    def say(self, utt, on_done, gate=None):
        token = object()
        self._token = token
        t = self.loop.now + self.first_audio_ms
        entry = {"kind": utt["kind"], "meta": dict(utt.get("meta", {})), "start": t, "end": None,
                 "completed": False, "cut": None, "figures": [],
                 "text": "".join(p for p, _ in utt["parts"])}
        self.current = (entry, on_done)
        self.log.append(entry)
        for text, fig in utt["parts"]:
            dur = 1000.0 * len(text) / self.cps
            if fig is not None:
                f = {"meta": dict(fig), "start": None, "end": None, "planned": (t, t + dur),
                     "heard": False, "truncated": False}
                entry["figures"].append(f)
                self.loop.at(t, self._figure_start, token, entry, f, gate)
                self.loop.at(t + dur, self._figure_end, token, f)
            t += dur
        self.loop.at(t, self._finish, token, entry)

    def _figure_start(self, token, entry, f, gate):
        if token is not self._token:
            return
        if gate is not None and not gate(f["meta"]):
            self.stop("gated")
            return
        f["start"] = self.loop.now
        for listener in self.listeners:
            listener("figure_start", entry, f)

    def _figure_end(self, token, f):
        if token is not self._token:
            return
        f["end"] = self.loop.now
        f["heard"] = True

    def _finish(self, token, entry):
        if token is not self._token:
            return
        entry["end"] = self.loop.now
        entry["completed"] = True
        _, on_done = self.current
        self.current = None
        self._token = None
        for listener in self.listeners:
            listener("done", entry, None)
        on_done(entry)

    def stop(self, reason):
        if self.current is None:
            return None
        entry, on_done = self.current
        cut_at = self.loop.now + (self.stop_ms if reason != "gated" else 0)
        entry["end"] = max(entry["start"], cut_at)
        entry["cut"] = reason
        for f in entry["figures"]:
            if f["start"] is not None and not f["heard"]:
                if f["planned"][1] <= cut_at:
                    f["end"], f["heard"] = f["planned"][1], True
                else:
                    f["truncated"] = True
        self.current = None
        self._token = None
        on_done(entry)
        return entry
