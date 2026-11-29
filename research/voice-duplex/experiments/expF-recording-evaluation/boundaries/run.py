"""Compare acoustic segmentation against authored turn labels on stock SAPI speech."""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from faster_whisper.vad import VadOptions, get_speech_timestamps

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "expJ-live-call"))
from audio import speak
from call import FRAME, FRAME_MS, RATE, START_FRAMES, voiced

VOICES = ("Microsoft David Desktop", "Microsoft Zira Desktop")
GAPS_MS = (200, 600, 1200)
SILENCES_MS = (360, 850)
CASES = (
    (False, "Log a purchase at Lidl for", "twenty euros and fifty cents."),
    (False, "I paid thirty", "dollars and twelve cents at Amazon."),
    (True, "How much did I spend at Lidl last month?", "Log a purchase at Rewe for ten euros."),
    (True, "Log five pounds at Starbucks.", "How much did I spend at Uber this month?"),
)


def silence(ms):
    return np.zeros(RATE * ms // 1000, dtype="<i2")


def energy_segments(samples, silence_ms):
    """Replay expJ-style onset and endpoint gating without the call worker."""
    start = None
    streak = quiet = 0
    listening_from = 0
    quiet_frames = (silence_ms + FRAME_MS - 1) // FRAME_MS
    for index in range(0, len(samples), FRAME):
        frame = samples[index:index + FRAME]
        active = voiced(frame.tobytes(), 0.009)
        if start is None:
            streak = streak + 1 if active else 0
            if streak == START_FRAMES:
                start = max(listening_from, index - 5 * FRAME)
                quiet = 0
            continue

        quiet = 0 if active else quiet + 1
        if quiet == quiet_frames:
            # Keep expJ's four quiet frames on the emitted audio.
            yield start, index + (5 - quiet_frames) * FRAME
            start = None
            streak = 0
            listening_from = index + FRAME


def silero_segments(samples, silence_ms):
    options = VadOptions(min_silence_duration_ms=silence_ms, speech_pad_ms=0)
    for span in get_speech_timestamps(samples.astype(np.float32) / 32768, options):
        yield span["start"], span["end"]


def score(segments, phrases, separate):
    # A segment represents a phrase if it contains at least 80% of its authored slice.
    matches = [
        {i for i, (a, b) in enumerate(segments)
         if 5 * max(0, min(end, b) - max(start, a)) >= 4 * (end - start)}
        for start, end in phrases
    ]
    left, right = matches
    return Counter(
        premature_cuts=int(not separate and bool(left and right) and left.isdisjoint(right)),
        missed_boundaries=int(separate and (not left or not right or bool(left & right))),
        missed_phrases=sum(not match for match in matches),
        premature_opportunities=int(not separate),
        boundary_opportunities=int(separate),
        phrases=len(phrases),
    )


def run():
    totals = {}
    lead, tail = silence(200), silence(1500)
    for voice in VOICES:
        for separate, first, second in CASES:
            first, second = (np.frombuffer(speak(text, voice), dtype="<i2") for text in (first, second))
            for gap_ms in GAPS_MS:
                gap = silence(gap_ms)
                left_end = len(lead) + len(first)
                right_start = left_end + len(gap)
                phrases = ((len(lead), left_end), (right_start, right_start + len(second)))
                samples = np.concatenate((lead, first, gap, second, tail))
                for detector in (energy_segments, silero_segments):
                    for silence_ms in SILENCES_MS:
                        key = (detector.__name__, silence_ms, gap_ms)
                        totals.setdefault(key, Counter()).update(
                            score(list(detector(samples, silence_ms)), phrases, separate)
                        )
    return [
        dict(detector=detector, silence_ms=silence_ms, gap_ms=gap_ms, **counts)
        for (detector, silence_ms, gap_ms), counts in sorted(totals.items())
    ]


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
