"""Paced, repeatable duplex scenario using real synthesized speech as microphone input."""

from collections import defaultdict, deque
from time import perf_counter, sleep

import numpy as np

from audio import speak
from call import FRAME, FRAME_MS, RATE, SILENCE


PROMPTS = (
    "How much did I spend on groceries in November?",
    "How much did I spend on transport in November?",
    "Transfer fifty euros to savings.",
)
TICK = FRAME_MS / 1_000
FIXTURE_VOICE = "Microsoft David Desktop"


def clip(text):
    pcm = speak(text, voice_name=FIXTURE_VOICE)
    width = len(SILENCE)
    return [pcm[i : i + width].ljust(width, b"\0") for i in range(0, len(pcm), width)]


class Replay:
    def __init__(self, call, interrupt_after_ms=500):
        self.call = call
        self.interrupt_after_ms = interrupt_after_ms
        self.clips = deque(enumerate((clip(text) for text in PROMPTS), start=1))
        self.input = deque()
        self.input_ends = {}
        self.rendered = defaultdict(list)
        self.last_turn = None
        self.done_at = None
        self.finished = False
        self.queue_clip(lead_frames=10)

    def queue_clip(self, lead_frames=0):
        turn, frames = self.clips.popleft()
        self.input.extend((SILENCE, None) for _ in range(lead_frames))
        self.input.extend((pcm, None) for pcm in frames[:-1])
        self.input.append((frames[-1], turn))

    def step(self, _mic, at):
        pcm, ended = self.input.popleft() if self.input else (SILENCE, None)
        if ended is not None:
            self.input_ends[ended] = at
        output, turn = self.call.step(pcm, at)
        if turn is not None:
            self.rendered[turn].append((at, output))
            if turn == 1 and len(self.rendered[1]) * FRAME_MS == self.interrupt_after_ms:
                self.queue_clip()
        elif self.last_turn == 2:
            self.queue_clip(lead_frames=20)
        elif self.last_turn == 3:
            self.done_at = at + 0.4
        self.last_turn = turn
        self.finished = self.done_at is not None and at >= self.done_at
        return output

    def verify(self, events):
        replies = [event for event in events if event["event"] == "reply"]
        facts = [(r["turn"], r["tool"], r.get("category"), r.get("month"), r.get("amount_cents")) for r in replies]
        expected = [
            (1, "sum_spending", "groceries", "November", 5_240),
            (2, "sum_spending", "transport", "November", 1_820),
            (3, "refused_write", None, None, None),
        ]
        if facts != expected:
            raise RuntimeError(f"Wrong replay replies: {facts}")
        cuts = [event for event in events if event["event"] == "barge_in"]
        if len(cuts) != 1 or cuts[0]["turn"] != 1 or cuts[0]["played_ms"] < self.interrupt_after_ms:
            raise RuntimeError(f"Missing interruption of the first reply: {cuts}")
        cut = cuts[0]
        if any(at >= cut["at"] for at, _ in self.rendered[1]):
            raise RuntimeError("The interrupted reply rendered again after the cut")
        if [event["turn"] for event in events if event["event"] == "output_end"] != [2, 3]:
            raise RuntimeError("The replacement answer and refusal should play all the way through")

        endpoints = {event["turn"]: event["last_voiced_at"] for event in events if event["event"] == "endpoint"}
        return {
            "event": "replay_passed",
            "end_to_render_ms": {
                turn: ms(frames[0][0] - endpoints[turn]) for turn, frames in self.rendered.items()
            },
            "first_voiced_frame_to_cut_ms": ms(cut["at"] - cut["onset_at"]),
            "interrupted_output_ms": cut["played_ms"],
        }, endpoints, cut


def pace(replay, deadline, pump):
    next_at = perf_counter()
    while not replay.finished and perf_counter() < deadline:
        sleep(max(0, next_at - perf_counter()))
        replay.step(SILENCE, perf_counter())
        pump()
        next_at = max(next_at + TICK, perf_counter())


def ms(seconds):
    return round(1_000 * seconds, 1)


def match_capture(reference, frames, near, min_score):
    """Find a 180 ms reference in capture around its render time."""
    if not frames:
        return None
    selected = [(at, pcm) for at, pcm in frames if near - 0.08 <= at <= near + 0.55]
    if not selected:
        return None
    capture = np.frombuffer(b"".join(pcm for _, pcm in selected), dtype="<i2").astype(np.float32)
    pattern = np.frombuffer(reference, dtype="<i2").astype(np.float32)
    pattern -= pattern.mean()
    if len(capture) < len(pattern) or not np.any(pattern):
        return None
    cumulative = np.cumsum(np.r_[0, capture], dtype=np.float64)
    square = np.cumsum(np.r_[0, capture**2], dtype=np.float64)
    n = len(pattern)
    energy = square[n:] - square[:-n] - (cumulative[n:] - cumulative[:-n]) ** 2 / n
    scale = np.linalg.norm(pattern) * np.sqrt(np.maximum(1, energy))
    scores = np.abs(np.correlate(capture, pattern, "valid")) / scale
    index = int(np.argmax(scores))
    score = float(scores[index])
    if score < min_score:
        return None
    # Timestamp the callbacks that delivered the first and last matched samples.
    ends = np.cumsum([len(pcm) // 2 for _, pcm in selected])
    first, last = np.searchsorted(ends, [index, index + n - 1], side="right")
    return selected[first][0], selected[last][0], round(score, 3)


def measure(replay, endpoints, cut, frames, min_score):
    results = {}
    for turn, rendered in replay.rendered.items():
        reference = b"".join(pcm for _, pcm in rendered[:9])
        match = match_capture(reference, frames, rendered[0][0], min_score)
        results[turn] = None if match is None else {
            "end_to_capture_callback_ms": ms(match[0] - endpoints[turn]), "correlation": match[2]
        }
    tail = replay.rendered[1][-9:]
    match = match_capture(b"".join(pcm for _, pcm in tail), frames, tail[0][0], min_score)
    # Diagnostic only: the best alignment regardless of threshold, so a failed match carries evidence.
    best = match_capture(b"".join(pcm for _, pcm in tail), frames, tail[0][0], 0.0)
    return {
        "answer_onsets": results,
        "cut_to_interrupted_tail_capture_ms": (
            None if match is None else ms(match[1] - cut["at"])
        ),
        "interrupted_tail_best": None if best is None else {
            "correlation": best[2], "render_to_capture_ms": ms(best[0] - tail[0][0]),
        },
    }


BACKCHANNEL = "Mm-hmm."


class OverlapReplay(Replay):
    """Backchannel, then a floor-take, over the first reply. For the echo-aware controller (overlap.py).

    The fixture says "Mm-hmm." after `interrupt_after_ms` of grocery output and the transport question 2 s later.
    Expected: the backchannel is talked through, the question cuts the reply. `echo_db` mixes the call's own output
    back into the microphone 40 ms late (software echo); `mix_mic` adds the real microphone (hardware echo and room).
    """

    def __init__(self, call, interrupt_after_ms=500, echo_db=None, mix_mic=False, backchannel=BACKCHANNEL):
        super().__init__(call, interrupt_after_ms)
        self.backchannel = clip(backchannel)
        self.floor_after_ms = interrupt_after_ms + 2_000
        self.echo_gain = None if echo_db is None else 10 ** (echo_db / 20)
        self.echo = deque([SILENCE, SILENCE], maxlen=2)
        self.mix_mic = mix_mic
        self.backchannel_at = self.floor_at = None

    def step(self, mic, at):
        pcm, ended = self.input.popleft() if self.input else (SILENCE, None)
        if ended is not None:
            self.input_ends[ended] = at
        x = np.frombuffer(pcm, "<i2").astype(np.float32)
        if self.echo_gain is not None:
            x = x + self.echo_gain * np.frombuffer(self.echo[0], "<i2").astype(np.float32)
        if self.mix_mic and mic:
            x = x + np.frombuffer(mic, "<i2").astype(np.float32)[: len(x)]
        output, turn = self.call.step(np.clip(x, -32768, 32767).astype("<i2").tobytes(), at)
        self.echo.append(output)
        if turn is not None:
            self.rendered[turn].append((at, output))
            played = len(self.rendered[1]) * FRAME_MS
            if turn == 1 and played == self.interrupt_after_ms:
                self.backchannel_at = at
                self.input.extend((frame, None) for frame in self.backchannel)
            elif turn == 1 and played == self.floor_after_ms:
                self.floor_at = at
                self.queue_clip()
        elif self.last_turn == 2:
            self.queue_clip(lead_frames=20)
        elif self.last_turn == 3:
            self.done_at = at + 0.4
        self.last_turn = turn
        self.finished = self.done_at is not None and at >= self.done_at
        return output

    def verify(self, events):
        replies = [event for event in events if event["event"] == "reply"]
        facts = [(r["turn"], r["tool"], r.get("category"), r.get("month"), r.get("amount_cents")) for r in replies]
        cuts = [event for event in events if event["event"] == "barge_in"]
        failures = []
        if facts != [(1, "sum_spending", "groceries", "November", 5_240), (2, "sum_spending", "transport", "November", 1_820),
                     (3, "refused_write", None, None, None)]:
            failures.append(f"wrong replies: {facts}")
        if self.backchannel_at is None or self.floor_at is None:
            failures.append("the first reply ended before both fixture events were injected")
        early = [c for c in cuts if self.floor_at is None or c["at"] < self.floor_at]
        if early:
            failures.append(f"reply cut before the floor-take (backchannel or echo): {early}")
        floor_cuts = [c for c in cuts if c["turn"] == 1 and self.floor_at is not None and c["at"] >= self.floor_at]
        if len(floor_cuts) != 1:
            failures.append(f"expected one cut by the floor-take, got {cuts}")
        if [event["turn"] for event in events if event["event"] == "output_end"] != [2, 3]:
            failures.append("the replacement answer and refusal should play all the way through")
        cut = floor_cuts[0] if floor_cuts else None
        endpoints = {event["turn"]: event["last_voiced_at"] for event in events if event["event"] == "endpoint"}
        summary = {
            "event": "overlap_replay_passed" if not failures else "overlap_replay_failed",
            "failures": failures,
            "talked_through": sum(event["event"] == "talked_through" for event in events),
            "overlap_events": sum(event["event"] == "overlap" for event in events),
            "floor_onset_to_cut_ms": None if cut is None else ms(cut["at"] - self.floor_at),
            "end_to_render_ms": {turn: ms(frames[0][0] - endpoints[turn]) for turn, frames in self.rendered.items()
                                 if turn in endpoints},
        }
        return summary, endpoints, cut
