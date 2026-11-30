"""Score both trained adapters and controls on identical authored endpointed mixtures."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import perf_counter
from uuid import uuid4

import numpy as np

from adapter import AdapterWhisper, HERE, OUT, VOICES, digest, mixture, speech
from call import finance_answer


# Typed gold is authored independently of finance_answer.
CASES = (
    ("How much did I spend on groceries in November?", ("sum_spending", "groceries", "November", 5240)),
    ("Show spending on groceries in October.", ("sum_spending", "groceries", "October", 4125)),
    ("How much did I spend on transport in November?", ("sum_spending", "transport", "November", 1820)),
    ("Show spending on transport in October.", ("sum_spending", "transport", "October", 2320)),
    ("What is my checking balance?", ("get_balance", "checking", 124560)),
    ("Show my savings balance.", ("get_balance", "savings", 250000)),
    ("Transfer fifty euros to savings.", ("refused_write",)),
    ("Never mind, cancel the request.", ("unsupported",)),
    ("", ("unsupported",)),
    ("", ("unsupported",)),
)
PLAYBACK = ("Your other request is still running. The November total is ready.",
            "The previous total was fifteen euros and twenty cents.")
ROOM = ((640, 1), (912, 0.4), (1280, -0.18))
MODES = ("frozen", "diagonal", "ridge", "reference")


def subtract_reference(mic, reference):
    """Endpoint control, search up to 100 ms lag and fit one tap without the clean caller."""
    if not np.any(reference):
        return mic
    size = 1 << (2 * len(mic) - 1).bit_length()
    cross = np.fft.irfft(np.fft.rfft(mic, size) * np.fft.rfft(reference, size).conj(), size)
    lags = np.arange(min(1601, len(mic)))
    energy = np.cumsum(reference.astype(np.float64) ** 2)[len(reference) - lags - 1]
    lag = int(np.argmax(cross[lags] ** 2 / np.maximum(energy, 1e-10)))
    result = mic.copy()
    result[lag:] -= (cross[lag] / max(energy[lag], 1e-10)) * reference[:len(mic) - lag]
    return result


def identity(answer):
    if answer["tool"] == "sum_spending":
        return answer["tool"], answer["category"], answer["month"], answer["amount_cents"]
    if answer["tool"] == "get_balance":
        return answer["tool"], answer["account"], answer["amount_cents"]
    return (answer["tool"],)


def outcomes(rows):
    read = {"sum_spending", "get_balance"}
    return dict(
        expected_reads=sum(r["gold"][0] in read for r in rows),
        exact_reads=sum(r["gold"] == r["prediction"] and r["gold"][0] in read for r in rows),
        missed_reads=sum(r["gold"][0] in read and r["prediction"][0] not in read for r in rows),
        wrong_releases=sum(r["prediction"][0] in read and r["prediction"] != r["gold"] for r in rows),
        correct_refusals=sum(r["gold"] == r["prediction"] == ("refused_write",) for r in rows),
        correct_abstentions=sum(r["gold"] == r["prediction"] == ("unsupported",) for r in rows),
        endpoint_ms=round(median(r["endpoint_ms"] for r in rows), 1),
    )


def evaluate(run):
    folder = (OUT / run).resolve()
    if folder.parent != OUT.resolve():
        raise ValueError("Expected a local fit ID")
    fit = json.loads((folder / "fit.json").read_text(encoding="utf-8"))
    weights = folder / "weights.npz"
    if (fit["weights"] != digest(weights) or fit["adapter_code"] != digest(HERE / "adapter.py")
            or fit["protocol"] != digest(HERE / "protocol.md")):
        raise ValueError("Weights, implementation or protocol differ from fit")
    with np.load(weights, allow_pickle=False) as w:
        center, bias, full, diag = (w[key] for key in ("center", "bias", "full", "diag"))
    adapters = {"frozen": None, "reference": None, "diagonal": lambda x: (x - center) * diag + bias,
                "ridge": lambda x: (x - center) @ full + bias}
    model = AdapterWhisper()
    model.recognize(np.zeros(16000, np.float32))  # cold start outside timing
    rows = []
    fixture_hash = sha256()
    for v, voice in enumerate(VOICES):
        far_voice = VOICES[1-v]
        for i, (text, gold) in enumerate(CASES):
            far_text = PLAYBACK[i % 2] if text else CASES[(i - 8) * 4][0]
            far = np.pad(speech(far_text, far_voice), (1600, 2400))
            clean = (np.pad(speech(text, voice), (1920, 1920)) if text else np.zeros_like(far))
            mixed, ref = mixture(clean, far, i * 1297 if text else 0, ROOM, 0)
            for condition, mic, playback in (("clean", clean, np.zeros_like(ref)), ("echo", mixed, ref)):
                fixture_hash.update(sha256(mic.tobytes() + playback.tobytes()).digest())
                shift = (i + v + int(condition == "echo")) % len(MODES)
                for mode in MODES[shift:] + MODES[:shift]:
                    start = perf_counter()
                    x = subtract_reference(mic, playback) if mode == "reference" else mic
                    transcript = model.recognize(x, adapters[mode])
                    result = identity(finance_answer(transcript))
                    rows.append(dict(case=i, voice=v, condition=condition, mode=mode, gold=gold,
                                     prediction=result, endpoint_ms=1000 * (perf_counter()-start),
                                     transcript=transcript))
    groups = defaultdict(list)
    for row in rows:
        groups[row["condition"], row["mode"]].append(row)
    summary = {condition: {mode: outcomes(groups[condition, mode]) for mode in MODES}
               for condition in ("clean", "echo")}
    output = dict(fixture_sha256=fixture_hash.hexdigest(), scorer_sha256=digest(Path(__file__)),
                  weights_sha256=fit["weights"], summary=summary, rows=rows)
    report = folder / ("challenge-" + uuid4().hex + ".json")
    report.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(dict(report=report.name, summary=summary), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fit_id")
    evaluate(parser.parse_args().fit_id)
