"""Audio-frame turn taking and read-only finance tools for the local call."""

import re
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from queue import Empty, SimpleQueue
from threading import Event
from time import perf_counter

import numpy as np


RATE = 16_000
FRAME_MS = 20
FRAME = RATE * FRAME_MS // 1_000
SILENCE = bytes(FRAME * 2)
START_FRAMES = 3
END_FRAMES = 18
MAX_FRAMES = 8_000 // FRAME_MS
STREAM_FRAMES = 160 // FRAME_MS
RETAIN_QUIET_FRAMES = 4

TRANSACTIONS = (
    ("November", "groceries", 2_310),
    ("November", "groceries", 1_780),
    ("November", "groceries", 1_150),
    ("November", "transport", 1_120),
    ("November", "transport", 700),
    ("October", "groceries", 4_125),
    ("October", "transport", 2_320),
)
BALANCES = {"checking": 124_560, "savings": 250_000}
SPENDING = re.compile(
    r"(?:how much did i spend on|show spending on) (groceries|transport) in (october|november)"
)
BALANCE = re.compile(r"(?:what is my|what's my|show my) (checking|savings) balance")
WRITE = re.compile(r"^(?:please )?(?:transfer|send|pay|add|delete|edit|move)\b")


def euros(cents):
    whole, fraction = divmod(cents, 100)
    return f"{whole} euros and {fraction} cents" if fraction else f"{whole} euros"


PHRASINGS = ("context-first", "figure-first", "label-first")


def finance_answer(transcript, phrasing="context-first"):
    request = " ".join(transcript.lower().replace("’", "'").split()).rstrip(".?!")
    if match := SPENDING.fullmatch(request):
        category, month = match.groups()
        month = month.title()
        amounts = [cents for period, name, cents in TRANSACTIONS if (period, name) == (month, category)]
        total = sum(amounts)
        if phrasing == "label-first":
            speech = f"{category.title()} in {month}: {euros(total)}."
        elif phrasing == "figure-first":
            speech = f"{euros(total)}. That is your sample {category} spending in {month}."
        else:
            speech = f"In {month}, your sample {category} spending was {euros(total)}."
        if len(amounts) > 1:
            speech += " The individual transaction amounts were " + ", ".join(map(euros, amounts)) + "."
        return {
            "tool": "sum_spending", "category": category, "month": month, "amount_cents": total,
            "speech": speech,
        }
    if match := BALANCE.fullmatch(request):
        account = match[1]
        amount = BALANCES[account]
        return {
            "tool": "get_balance", "account": account, "amount_cents": amount,
            "speech": f"Your sample {account} balance is {euros(amount)}.",
        }
    if WRITE.match(request):
        return {"tool": "refused_write", "speech": "This demo uses sample data and cannot make changes."}
    return {
        "tool": "unsupported",
        "speech": "Try asking how much you spent on groceries in November, or ask for your checking balance.",
    }


def voiced(pcm, threshold):
    samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32)
    return np.dot(samples, samples) >= len(samples) * (threshold * 32768) ** 2


@dataclass
class Reply:
    transcript: str
    answer: dict
    pcm: bytes
    stt_ms: float
    tts_ms: float


class Call:
    """Own audio state on the frame thread. One worker owns recognition and synthesis."""

    def __init__(self, recognize, synthesize, threshold=0.009, phrasing="context-first", *, stream_recognize=None):
        self.phrasing = phrasing
        self.recognize = recognize
        self.synthesize = synthesize
        self.threshold = threshold
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.events = SimpleQueue()
        self.turn = 0
        self.pending = None
        self.playback = b""
        self.offset = 0
        self.pre_roll = deque(maxlen=6)
        self.utterance = None
        self.stream_recognize = stream_recognize
        self.stream_queue = None
        self.stream_job = None
        self.stream_sent = 0
        self.overlong = False
        self.streak = 0
        self.quiet = 0
        self.last_voice = None
        self.onset = None

    def close(self):
        if self.stream_queue is not None:
            self.discard_stream()
        if self.pending is not None:
            self.pending[0].set()
        self.worker.shutdown(wait=True, cancel_futures=True)

    def emit(self, event, at, **fields):
        self.events.put(dict(event=event, at=at, turn=self.turn, **fields))

    def drain_events(self):
        events = []
        while True:
            try:
                events.append(self.events.get_nowait())
            except Empty:
                return events

    def make_reply(self, pcm, cancelled):
        start = perf_counter()
        transcript = self.recognize(pcm)
        stt_ms = round((perf_counter() - start) * 1_000, 1)
        return self.speak_reply(transcript, stt_ms, cancelled)

    def make_stream_reply(self, chunks, cancelled):
        def queued_audio():
            while (chunk := chunks.get()) is not None:
                if cancelled.is_set():
                    return
                yield chunk

        transcript, compute_ms = self.stream_recognize(queued_audio(), cancelled)
        return self.speak_reply(transcript, compute_ms, cancelled)

    def speak_reply(self, transcript, stt_ms, cancelled):
        if cancelled.is_set() or not transcript:
            return None
        answer = finance_answer(transcript, self.phrasing)
        start = perf_counter()
        output = self.synthesize(answer["speech"])
        return Reply(transcript, answer, output, stt_ms, round((perf_counter() - start) * 1_000, 1))

    def feed_stream(self, stop, *, last=False):
        # Hold back provisional tail silence so both decoders see identical PCM.
        while self.stream_sent < stop:
            end = min(self.stream_sent + STREAM_FRAMES, stop)
            if not last and end - self.stream_sent < STREAM_FRAMES:
                break
            self.stream_queue.put(b"".join(self.utterance[self.stream_sent : end]))
            self.stream_sent = end

    def finish_stream(self):
        self.stream_queue.put(None)
        self.stream_queue = None
        job, self.stream_job = self.stream_job, None
        return job

    def discard_stream(self):
        cancelled, future = self.stream_job
        cancelled.set()
        self.finish_stream()
        future.cancel()

    def listen(self, pcm, at):
        active = voiced(pcm, self.threshold)
        if active:
            self.last_voice = at
            self.quiet = 0
        else:
            self.quiet += 1

        if self.overlong:
            if self.quiet >= END_FRAMES:
                self.overlong = False
            return

        if self.utterance is not None:
            self.utterance.append(pcm)
            if self.quiet >= END_FRAMES:
                stop = len(self.utterance) - (END_FRAMES - RETAIN_QUIET_FRAMES)
                if self.stream_queue is None:
                    audio = b"".join(self.utterance[:stop])
                    cancelled = Event()
                    self.pending = (cancelled, self.worker.submit(self.make_reply, audio, cancelled))
                else:
                    self.feed_stream(stop, last=True)
                    self.pending = self.finish_stream()
                self.utterance = None
                self.emit("endpoint", at, last_voiced_at=self.last_voice)
            elif len(self.utterance) >= MAX_FRAMES:
                if self.stream_queue is not None:
                    self.discard_stream()
                self.utterance = None
                self.overlong = True
                self.emit("utterance_too_long", at)
            elif self.stream_queue is not None:
                stop = len(self.utterance) - max(0, self.quiet - RETAIN_QUIET_FRAMES)
                self.feed_stream(stop)
            return

        self.pre_roll.append(pcm)
        if not active:
            self.streak = 0
            return
        if not self.streak:
            self.onset = at
        self.streak += 1
        if self.streak < START_FRAMES:
            return

        if self.playback or self.pending is not None:
            self.emit("barge_in", at, onset_at=self.onset, played_ms=self.offset // len(SILENCE) * FRAME_MS)
            if self.pending is not None:
                cancelled, future = self.pending
                cancelled.set()
                future.cancel()
            self.pending = None
            self.playback = b""
            self.offset = 0

        self.turn += 1
        self.emit("speech_start", at, onset_at=self.onset)
        self.utterance = list(self.pre_roll)
        self.pre_roll.clear()
        self.streak = 0
        if self.stream_recognize is not None:
            self.stream_queue = SimpleQueue()
            cancelled = Event()
            future = self.worker.submit(self.make_stream_reply, self.stream_queue, cancelled)
            self.stream_job = (cancelled, future)
            self.stream_sent = 0

    def step(self, pcm, at):
        """Accept a fixed frame and render the next frame on the same tick."""
        pending = self.pending
        self.listen(pcm, at)
        if pending is not None and self.pending is pending and pending[1].done() and not self.streak:
            self.pending = None
            try:
                reply = pending[1].result()
            except Exception as error:
                self.emit("reply_error", at, detail=str(error))
            else:
                if reply is None:
                    self.emit("no_transcript", at)
                else:
                    self.playback = reply.pcm
                    self.offset = 0
                    self.emit(
                        "reply", at, transcript=reply.transcript,
                        stt_ms=reply.stt_ms, tts_ms=reply.tts_ms, **reply.answer,
                    )
                    self.emit("output_start", at)

        if not self.playback:
            return SILENCE, None
        frame = self.playback[self.offset : self.offset + len(SILENCE)]
        self.offset += len(frame)
        if self.offset == len(self.playback):
            self.playback = b""
            self.offset = 0
            self.emit("output_end", at)
        return frame.ljust(len(SILENCE), b"\0"), self.turn
