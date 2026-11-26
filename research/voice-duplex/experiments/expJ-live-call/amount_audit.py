"""Measure spoken fixture totals from PCM with offline recognition."""

import re
from dataclasses import dataclass

import numpy as np

from call import FRAME, FRAME_MS
from replay import match_capture, ms


TOTAL = re.compile(
    r"\bnovember[, ]+your sample (grocery|groceries|transport) spending was "
    r"(?:(\d+) euros? and (\d{1,2}) cents?\b|€\s*(\d+)[.,](\d{2})(?!\d))"
)
LABELLED = re.compile(
    r"\b(grocery|groceries|transport),? in november\W+"
    r"(?:(\d+) euros? and (\d{1,2}) cents?\b|€\s*(\d+)[.,](\d{2})(?!\d))"
)
FIGURE = re.compile(r"^\W*(?:(\d+) euros? and (\d{1,2}) cents?|€\s*(\d+)[.,](\d{2}))\W*$")
CONTEXT = re.compile(r"\b(?:that is|that's) your sample (grocery|groceries|transport) spending in november\b")
EXPECTED = {"groceries": (1, 5_240), "transport": (2, 1_820)}
GAP_FRAMES = 33
PAD_FRAMES = 6
AUDIT_RMS = 0.001


@dataclass
class SpeechWindow:
    frames: list
    last_frame: int
    transcript: str
    total: tuple | None
    confirmed_at: float | None = None

    @property
    def at(self):
        return self.frames[self.last_frame][0]


def read_total(transcript):
    text = transcript.lower()
    match = TOTAL.search(text) or LABELLED.search(text)
    if match is None:
        return None
    category, euros, cents, compact_euros, compact_cents = match.groups()
    if category == "grocery":
        category = "groceries"
    return category, 100 * int(euros or compact_euros) + int(cents or compact_cents)


def read_figure(transcript):
    match = FIGURE.match(transcript.lower())
    if match is None:
        return None
    euros, cents, compact_euros, compact_cents = match.groups()
    return 100 * int(euros or compact_euros) + int(cents or compact_cents)


def pair_figures(windows):
    """Credit a bare leading figure only when the next window confirms category and month."""
    for figure, context in zip(windows, windows[1:]):
        cents = read_figure(figure.transcript)
        match = CONTEXT.search(context.transcript.lower())
        if figure.total is None and cents is not None and match and figure.frames is context.frames:
            category = "groceries" if match[1] == "grocery" else match[1]
            figure.total = (category, cents)
            figure.confirmed_at = context.at
    return windows


def speech_windows(frames, decode):
    """Decode groups of voiced blocks and map their last active samples to callbacks."""
    if not frames:
        return []
    samples = np.frombuffer(b"".join(pcm for _, pcm in frames), dtype="<i2")
    boundaries = np.cumsum([len(pcm) // 2 for _, pcm in frames])
    blocks = samples[: len(samples) // FRAME * FRAME].reshape(-1, FRAME).astype(np.float32)
    active = np.flatnonzero(np.mean(blocks**2, axis=1) >= (32768 * AUDIT_RMS)**2)
    if not active.size:
        return []
    groups = np.split(active, np.flatnonzero(np.diff(active) > GAP_FRAMES) + 1)
    windows = []
    for group in groups:
        first, last = int(group[0]), int(group[-1])
        start = max(0, first - PAD_FRAMES) * FRAME
        end = (last + PAD_FRAMES + 1) * FRAME
        lead = np.zeros(max(0, PAD_FRAMES * FRAME - (first * FRAME - start)), dtype="<i2")
        transcript = decode(np.concatenate([lead, samples[start:end]]).tobytes())
        callback = int(np.searchsorted(boundaries, (last + 1) * FRAME - 1, side="right"))
        windows.append(SpeechWindow(frames, callback, transcript, read_total(transcript)))
    return pair_figures(windows)


def audit_amounts(replay, endpoints, cut, decode, device, digital):
    failures = []
    software = [window for frames in replay.rendered.values() for window in speech_windows(frames, decode)]
    capture = [] if device is None else speech_windows(device.monitor_frames, decode)

    def find(windows, category, source):
        hits = [window for window in windows if window.total and window.total[0] == category]
        if len(hits) > 1:
            failures.append(f"{source}: found {len(hits)} totals for {category}")
            return None
        if not hits:
            if category == "transport":
                failures.append(f"{source}: no completed transport total recognized")
            return None
        turn, expected = EXPECTED[category]
        if hits[0].total[1] != expected:
            failures.append(f"{source}: wrong total for {category}: {hits[0].total[1]} cents")
            return None
        if hits[0].at < replay.input_ends[turn]:
            failures.append(f"{source}: {category} total preceded its input endpoint")
            return None
        return hits[0]

    def timing(hit, category):
        if hit is None:
            return None
        turn, _ = EXPECTED[category]
        return {
            "amount_cents": hit.total[1],
            "from_fixture_end_ms": ms(hit.at - replay.input_ends[turn]),
            "from_last_voiced_input_ms": ms(hit.at - endpoints[turn]),
            "from_interruption_onset_ms": ms(hit.at - cut["onset_at"]) if category == "groceries" else None,
            "from_confirmed_cut_ms": ms(hit.at - cut["at"]) if category == "groceries" else None,
            "transcript": hit.transcript,
            "context_confirmed_ms": None if hit.confirmed_at is None else ms(hit.confirmed_at - replay.input_ends[turn]),
        }

    if device is not None:
        if device.monitor_error or not device.monitor_frames or device.monitor_flags or device.callback_flags:
            failures.append("WASAPI reported missing capture, an error, or callback flags")
        if digital["cut_to_interrupted_tail_capture_ms"] is None:
            failures.append("WASAPI: could not match the interrupted reply tail")
    amounts = {}
    for category in EXPECTED:
        rendered = find(software, category, "software")
        heard = None if device is None else find(capture, category, "WASAPI")
        loopback_result = timing(heard, category)
        turn, _ = EXPECTED[category]
        if rendered and rendered.frames is not replay.rendered[turn]:
            failures.append(f"software: {category} total rendered in the wrong turn")
        if category == "groceries" and rendered and rendered.last_frame == len(rendered.frames) - 1:
            failures.append("software: grocery speech meets the cut, so the ending is uncertain")
        if device is not None and (rendered is None) != (heard is None):
            failures.append(f"software and WASAPI disagree on the completed {category} total")
        if rendered and heard:
            tail = rendered.frames[max(0, rendered.last_frame - 8) : rendered.last_frame + 1]
            match = match_capture(
                b"".join(pcm for _, pcm in tail), device.monitor_frames, tail[0][0], min_score=0.8
            )
            if match is None or abs(match[1] - heard.at) > 2 * FRAME_MS / 1_000:
                failures.append(f"WASAPI: unconfirmed final waveform for {category}")
            if match is not None:
                loopback_result["final_waveform_correlation"] = match[2]
                loopback_result["end_vs_waveform_ms"] = ms(heard.at - match[1])
        amounts[category] = {"software": timing(rendered, category), "wasapi": loopback_result}
    return {
        "event": "amount_audit",
        "interrupt_after_render_ms": replay.interrupt_after_ms,
        "amounts": amounts,
        "software_transcripts": [window.transcript for window in software],
        "wasapi_transcripts": [window.transcript for window in capture] if device is not None else None,
        "fixture_end_to_vad_last_voiced_ms": {
            turn: ms(endpoints[turn] - at) for turn, at in replay.input_ends.items()
        },
        "failures": failures,
    }
