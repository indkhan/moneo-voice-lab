"""Time a verified spoken fixture total with and without a shadow routing head."""

import json
import sys
from statistics import median
from time import perf_counter

import numpy as np
from huggingface_hub import snapshot_download

from encoder_probe import HERE, OUT, REVISION, Head, SharedWhisper
from fixtures import load_examples, load_pcm

sys.path.insert(0, str(HERE.parent / "expJ-live-call"))
from amount_audit import audit_amounts
from audio import recognizer, speak
from call import Call
from replay import Replay, pace


AUDIT_REVISION = "d1d751a5f8271d482d14ca55d9e2deeebbae577f"
# Every mode runs once in each position within a block.
ORDERS = (("asr", "separate", "shared"), ("separate", "shared", "asr"), ("shared", "asr", "separate"))


def run_call(model, mode, auditor):
    decisions = []

    def recognize(pcm):
        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
        result = model.run(samples, mode)
        decisions.append(result)
        return result["text"]

    call = Call(recognize, speak, phrasing="label-first")
    events = []
    try:
        replay = Replay(call, interrupt_after_ms=500)
        pace(replay, perf_counter() + 45, lambda: events.extend(call.drain_events()))
        events.extend(call.drain_events())
        if not replay.finished:
            raise RuntimeError("Replay exceeded 45 seconds")
        verified, endpoints, cut = replay.verify(events)
        audit = audit_amounts(replay, endpoints, cut, auditor, None, None)
        transport = audit["amounts"]["transport"]["software"]
        groceries = audit["amounts"]["groceries"]["software"]
        return dict(decisions=decisions, failures=audit["failures"],
                    amount=transport, interrupted_amount=groceries, replay=verified)
    except RuntimeError as error:
        return dict(decisions=decisions, failures=[str(error)], amount=None)
    finally:
        call.close()


def main():
    model = SharedWhisper()
    with np.load(OUT / "head.npz", allow_pickle=False) as data:
        model.head = Head(**data)
    snapshot = snapshot_download("Systran/faster-whisper-small.en", revision=AUDIT_REVISION,
                                 allow_patterns=("config.json", "model.bin", "tokenizer.json", "vocabulary.txt"),
                                 local_files_only=True)
    auditor = recognizer(snapshot, download=False)
    warm = load_pcm(next(e for e in load_examples() if e["split"] == "train"))
    for mode in ORDERS[0]:
        model.run(warm, mode)
    auditor(speak("Warm up the output recognizer."))
    rows, summary = [], {}
    for block, order in enumerate(ORDERS, start=1):
        for mode in order:
            result = dict(block=block, mode=mode, **run_call(model, mode, auditor))
            rows.append(result)
            print(json.dumps(dict(block=block, mode=mode, verified=not result["failures"])), flush=True)
    for mode in ORDERS[0]:
        group = [r for r in rows if r["mode"] == mode]
        passed = [r for r in group if not r["failures"]]
        times = [r["amount"]["from_last_voiced_input_ms"] for r in passed]
        summary[mode] = dict(attempts=len(group), verified=len(passed),
                             completed_amount_ms=times,
                             median_completed_amount_ms=median(times) if times else None,
                             encoder_calls=[sum(d["calls"] for d in r["decisions"]) for r in group])
    report = dict(input_revision=REVISION, output_auditor_revision=AUDIT_REVISION, rows=rows, summary=summary)
    (OUT / "replay.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return int(any(r["failures"] for r in rows))


if __name__ == "__main__":
    sys.exit(main())
