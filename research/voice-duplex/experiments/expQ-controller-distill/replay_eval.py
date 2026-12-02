"""Matched, paced financial replays. Store the exact rendered PCM before offline amount verification."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from controls import WORDS, host_ticks
from q_paths import J, RUN, receipt, save_json, sha

sys.path.insert(0, str(J))
from amount_audit import EXPECTED, audit_amounts, speech_windows
from audio import NemotronRecognizer, recognizer, speak
from call import Call
from live_call import NEMOTRON_PATH
from overlap import OverlapController
from q_adapter import ExperimentController
from replay import OverlapReplay, pace


def capture(folder, weights, word, echo):
    folder.mkdir(parents=True, exist_ok=True)
    asr = NemotronRecognizer(NEMOTRON_PATH)
    ctl = call = None
    events = []
    try:
        cls = ExperimentController if weights.startswith(("student:", "head-gpu", "head-int8")) else OverlapController
        ctl = cls(weights, threads=2)
        call = Call(None, speak, stream_recognize=asr, controller=ctl)
        replay = OverlapReplay(call, echo_db=echo, backchannel=word)
        before = host_ticks()
        pace(replay, time.perf_counter() + 45, lambda: events.extend(call.drain_events()))
        after = host_ticks()
        events.extend(call.drain_events())
        summary, endpoints, cut = replay.verify(events)
        cpu = 100 * (1 - (after[0] - before[0]) / (after[1] - before[1]))
        pcm = {}
        for turn, frames in replay.rendered.items():
            pcm[f"pcm{turn}"] = np.stack([np.frombuffer(p, "<i2") for _, p in frames])
            pcm[f"at{turn}"] = np.array([t for t, _ in frames])
        tmp = folder / "render.tmp.npz"
        np.savez(tmp, **pcm)
        tmp.replace(folder / "render.npz")
        correct = {(r["turn"], r.get("category"), r.get("amount_cents"), r.get("month")) for r in events
                   if r["event"] == "reply" and r["tool"] == "sum_spending"}
        missed = sum((turn, cat, cents, "November") not in correct for cat, (turn, cents) in EXPECTED.items())
        save_json(folder / "call.json", dict(summary=summary, finished=replay.finished, stats=ctl.stats(),
                  endpoints=endpoints, input_ends=replay.input_ends, cut=cut, floor_at=replay.floor_at,
                  missed_valid_requests=missed, cpu_percent=cpu, events=events))
    finally:
        if call:
            call.close()
        if ctl:
            ctl.close()
        asr.close()


def audit(folder, decode):
    from types import SimpleNamespace
    call = json.loads((folder / "call.json").read_text())
    with np.load(folder / "render.npz") as saved:
        rendered = {int(k[3:]): [(at, row.tobytes()) for at, row in zip(saved["at" + k[3:]], saved[k])]
                    for k in saved.files if k.startswith("pcm")}
    # Decode once per PCM window. The expJ audit also checks the correct turn and the end of the interrupted tail.
    from functools import lru_cache
    decode_once = lru_cache(maxsize=None)(decode)
    wrong = stale = 0
    completed = None
    ends = {int(k): v for k, v in call["input_ends"].items()}
    endpoints = {int(k): v for k, v in call["endpoints"].items()}
    for turn, frames in rendered.items():
        for w in speech_windows(frames, decode_once):
            if w.total is None:
                continue
            category, cents = w.total
            if (turn, cents) != EXPECTED[category]:
                wrong += 1
            if category == "groceries" and call["floor_at"] is not None and w.at >= call["floor_at"]:
                stale += 1
            if category == "transport" and (turn, cents) == EXPECTED[category] and 2 in ends:
                completed = 1000 * ((w.confirmed_at or w.at) - ends[2])
    details = None
    if call["cut"] and call["cut"]["onset_at"] is not None and {1, 2} <= ends.keys() <= endpoints.keys():
        replay = SimpleNamespace(rendered=rendered, input_ends=ends, interrupt_after_ms=500)
        details = audit_amounts(replay, endpoints, call["cut"], decode_once, None, None)
    save_json(folder / "audit.json", dict(wrong=wrong, stale=stale, replacement_ms=completed, details=details,
              verified=bool(details and not details["failures"] and completed is not None)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("capture", "audit"))
    parser.add_argument("--run", default="q1", help="q1 (lock.json in q1) or q2 (README Q2 lock)")
    parser.add_argument("--incumbent", default="head", help="expJ controller name to compare against")
    parser.add_argument("--words", nargs="+", help="backchannels to replay (default: controls.WORDS); Q3 uses new ones")
    args = parser.parse_args()
    run = RUN if args.run == "q1" else RUN.parent / args.run
    lock = json.loads((run / "lock.json").read_text())
    if not lock["arm"]:
        raise RuntimeError("No dev-qualified student")
    path = run / "fit" / lock.get("export", lock["arm"] + ".pt")
    if sha(path) != lock["sha"]:
        raise RuntimeError("Locked export changed")
    os.environ["HF_HOME"] = str(Path.home() / ".cache" / "huggingface")
    decode = recognizer("small.en", False) if args.phase == "audit" else None
    words = tuple(args.words) if args.words else WORDS
    base = run / "financial" / (lock["sha"] + ("" if words == WORDS else "-" + "_".join(w.strip(".").replace(" ", "").lower() for w in words)))
    save_json(base / f"{args.phase}-environment.json", receipt())
    for repeat in range(5):
        for i, word in enumerate(words):
            for j, echo in enumerate((None, -30)):
                index = 2 * i + j
                arms = [args.incumbent, "student"]
                if (index + repeat) % 2:
                    arms.reverse()
                for arm in arms:
                    folder = base / f"r{repeat}-c{index}-{arm}"
                    if args.phase == "capture" and not (folder / "call.json").exists():
                        capture(folder, arm if arm == args.incumbent else f"student:{path}", word, echo)
                    elif args.phase == "audit" and not (folder / "audit.json").exists():
                        audit(folder, decode)


if __name__ == "__main__":
    main()
