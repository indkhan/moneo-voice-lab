"""Fit and evaluate the frozen playback-reference caller-presence veto."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
from time import perf_counter
from uuid import uuid4

import numpy as np

from adapter import AUDIO, OUT, TRAIN_PLAYBACK, VOICES, AdapterWhisper, digest, mixture, pcm_bytes, select_clips, speech
from challenge import CASES, PLAYBACK, ROOM, finance_answer, identity, subtract_reference

HERE = Path(__file__).resolve().parent
TRAIN_ROOMS = (((176, 1), (480, 0.3)), ((320, 1), (576, -0.22), (816, 0.12)),
               ((480, 1), (704, 0.36), (992, -0.17)))
TRAIN_LEVELS = (-12, -9, -6, -3, 0, 6)
STRESS_LEVELS = (-18, -6)
STRESS_ROOM = ((480, 1), (876, 0.40), (1272, -0.24), (1728, 0.13))
STRESS_CALLERS = ("Could you find the receipt for my Saturday purchase?",
                  "Please summarize what I spent on weekday lunches.")
STRESS_PLAYBACK = ("The last item is taking a moment to load.",
                   "I'll finish checking that statement in a minute.")
READ = {"sum_spending", "get_balance"}


def echo_pair(caller, playback, offset, taps, level, saturate=False):
    reference = playback[(np.arange(len(caller)) + offset) % len(playback)]
    echo = np.zeros_like(caller)
    for lag, gain in taps:
        if lag < len(echo):
            echo[lag:] += gain * reference[:len(echo) - lag]
    echo *= np.sqrt(np.mean(caller ** 2)) / max(np.sqrt(np.mean(echo ** 2)), 1e-8) * 10 ** (-level / 20)
    positive = caller + echo
    if saturate:
        # Clip both members identically, before the gate sees the microphone.
        return np.tanh(1.3 * positive) / 1.3, np.tanh(1.3 * echo) / 1.3, reference
    return np.clip(positive, -1, 1), np.clip(echo, -1, 1), reference


def residual_fractions(mic, reference):
    mic = mic.astype(np.float64)
    reference = reference.astype(np.float64)
    power = mic @ mic
    if power <= 1e-12:
        return np.full(4, np.log(1e-8))
    if not np.any(reference):
        return np.zeros(4)

    size = 1 << (2 * len(mic) - 1).bit_length()
    spectrum = np.fft.rfft(reference, size).conj()
    lags = np.arange(min(1921, len(mic)))
    energies = np.maximum(np.cumsum(reference ** 2)[len(mic) - lags - 1], 1e-12)
    # Only actual nonquiet, complete frames enter the short-time statistic.
    frames = mic[:len(mic) // 320 * 320].reshape(-1, 320)
    frame_power = np.sum(frames ** 2, axis=1)
    mask = frame_power > max(frame_power.max(initial=0) * 0.01, 1e-10)
    residual = mic
    columns, selected, features = [], [], []
    for step in range(3):
        corr = np.fft.irfft(np.fft.rfft(residual, size) * spectrum, size)[lags]
        scores = corr ** 2 / energies
        scores[selected] = -1
        lag = int(np.argmax(scores))
        selected.append(lag)
        columns.append(np.pad(reference[:len(mic) - lag], (lag, 0)))
        matrix = np.column_stack(columns)
        coefficients = np.linalg.lstsq(matrix, mic, rcond=None)[0]
        residual = mic - matrix @ coefficients
        if step in (0, 2):
            fraction = (residual @ residual) / power
            errors = residual[:frames.size].reshape(-1, 320)[mask]
            frame_fraction = np.sum(errors ** 2, axis=1) / frame_power[mask]
            tail = np.quantile(frame_fraction, 0.9) if len(errors) else fraction
            features.extend(np.log(np.maximum((fraction, tail), 1e-8)))
    return np.asarray(features)


def fit():
    manifest = AUDIO / "manifest.json"
    source = manifest.read_bytes()
    clips, inventory = select_clips(AUDIO.resolve(), json.loads(source), ("train",))
    clips = sorted((clip for clip in clips if 320 <= clip.frames <= 480000), key=lambda clip: clip.id)
    playback = [speech(text, voice) for text, voice in zip(TRAIN_PLAYBACK, VOICES)]
    rows, targets = [], []
    fingerprint = sha256()
    for i, clip in enumerate(clips):
        raw = pcm_bytes(clip)
        caller = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768
        pair = echo_pair(caller, playback[(i // 3) % 2], i * 3737, TRAIN_ROOMS[i % 3],
                         TRAIN_LEVELS[(i + i // 6) % len(TRAIN_LEVELS)])
        fingerprint.update(sha256(raw + b"".join(x.tobytes() for x in pair)).digest())
        positive, negative, reference = pair
        rows += [residual_fractions(positive, reference), residual_fractions(negative, reference)]
        targets += [1, -1]
    if manifest.read_bytes() != source:
        raise RuntimeError("Corpus changed during fit")
    x = np.asarray(rows)
    center, scale = x.mean(axis=0), x.std(axis=0)
    z = (x - center) / scale
    weights = np.linalg.solve(z.T @ z + len(z) * 0.1 * np.eye(4), z.T @ targets)
    if not np.isfinite(weights).all():
        raise ValueError("Nonfinite presence weights")
    return (center, scale, weights), dict(train_clips=len(clips), training_pairs=len(rows) // 2,
                                         train_pcm_mixes_sha256=fingerprint.hexdigest(),
                                         manifest_sha256=sha256(source).hexdigest(), **inventory)


def gates(x, fit_weights):
    center, scale, weights = fit_weights
    return {"admit_all": True, "residual_3pct": bool(x[2] >= np.log(0.03)),
            "learned": bool(((x - center) / scale) @ weights >= 0)}


def development(path, fit_weights):
    old = json.loads(path.read_text(encoding="utf-8"))
    fixture_hash = sha256()
    cases = []
    for v, voice in enumerate(VOICES):
        for i, (text, gold) in enumerate(CASES):
            far_text = PLAYBACK[i % 2] if text else CASES[(i - 8) * 4][0]
            far = np.pad(speech(far_text, VOICES[1-v]), (1600, 2400))
            clean = np.pad(speech(text, voice), (1920, 1920)) if text else np.zeros_like(far)
            mic, ref = mixture(clean, far, i * 1297 if text else 0, ROOM, 0)
            for condition, audio, playback in (("clean", clean, np.zeros_like(ref)), ("echo", mic, ref)):
                fixture_hash.update(sha256(audio.tobytes() + playback.tobytes()).digest())
                cases.append((condition, v, i, gold, audio, playback))
    fingerprint = fixture_hash.hexdigest()
    if fingerprint == old["fixture_sha256"]:
        predictions = {}
        for row in old["rows"]:
            if row["mode"] != "reference":
                continue
            key = row["condition"], row["voice"], row["case"]
            if key in predictions or tuple(row["gold"]) != CASES[key[2]][1]:
                raise ValueError("Stored predictions are not paired with the challenge cases")
            predictions[key] = tuple(row["prediction"])
        if len(predictions) != len(cases):
            raise ValueError("Incomplete stored reference results")
    else:
        model = AdapterWhisper()
        predictions = {(condition, v, i): identity(finance_answer(model.recognize(subtract_reference(mic, ref))))
                       for condition, v, i, _, mic, ref in cases}
    rows = []
    for condition, v, i, gold, mic, ref in cases:
        prediction = predictions[condition, v, i]
        rows.append(dict(condition=condition, voice=v, case=i, gold=gold, prediction=prediction,
                         admission=gates(residual_fractions(mic, ref), fit_weights)))
    return rows, dict(regenerated_fixture_sha256=fingerprint, original_fixture_sha256=old["fixture_sha256"],
                      matched=(fingerprint == old["fixture_sha256"]), reference_report_sha256=digest(path))


def stress(fit_weights):
    rows = []
    fingerprint = sha256()
    for v, voice in enumerate(VOICES):
        for i, text in enumerate(STRESS_CALLERS):
            caller = np.pad(speech(text, voice), (1600, 2400))
            playback = speech(STRESS_PLAYBACK[i], VOICES[1-v])
            for level in STRESS_LEVELS:
                positive, negative, ref = echo_pair(caller, playback, i * 1297, STRESS_ROOM, level, True)
                fingerprint.update(sha256(positive.tobytes() + negative.tobytes() + ref.tobytes()).digest())
                for present, audio in ((True, positive), (False, negative)):
                    rows.append(dict(voice=v, case=i, ratio_db=level, caller_present=present,
                                     admission=gates(residual_fractions(audio, ref), fit_weights)))
    return rows, fingerprint.hexdigest()


def summarize(dev, probes):
    modes = ("admit_all", "residual_3pct", "learned")
    development = {}
    for condition in ("clean", "echo"):
        results = development[condition] = {}
        for mode in modes:
            results[mode] = dict(exact_reads=0, misses=0, wrong_releases=0, echo_only_releases=0,
                                 correct_refusals=0, correct_abstentions=0, exact_reads_vetoed=0)
            counts = results[mode]
            for row in dev:
                if row["condition"] != condition:
                    continue
                gold, baseline = row["gold"], row["prediction"]
                prediction = baseline if row["admission"][mode] else ("unsupported",)
                counts["exact_reads"] += prediction == gold and gold[0] in READ
                counts["misses"] += gold[0] in READ and prediction[0] not in READ
                counts["wrong_releases"] += prediction[0] in READ and prediction != gold
                counts["echo_only_releases"] += condition == "echo" and row["case"] >= 8 and prediction[0] in READ
                counts["correct_refusals"] += prediction == gold == ("refused_write",)
                counts["correct_abstentions"] += prediction == gold == ("unsupported",)
                counts["exact_reads_vetoed"] += baseline == gold and gold[0] in READ and prediction != gold
    robustness = {str(level): {mode: dict(
        callers_retained=sum(r["caller_present"] and r["admission"][mode] for r in probes if r["ratio_db"] == level),
        echo_only_admitted=sum(not r["caller_present"] and r["admission"][mode] for r in probes if r["ratio_db"] == level))
        for mode in modes} for level in STRESS_LEVELS}
    return dict(development=development, stress=robustness)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path, help="Local original challenge JSON")
    args = parser.parse_args()
    baseline = args.baseline.resolve()
    if baseline.parent.parent != OUT.resolve() or not baseline.name.startswith("challenge-"):
        parser.error("Expected an original challenge JSON under the local experiment root")
    start = perf_counter()
    fit_weights, training = fit()
    dev, provenance = development(baseline, fit_weights)
    probes, stress_hash = stress(fit_weights)
    summary = summarize(dev, probes)
    folder = OUT / "presence" / uuid4().hex
    folder.mkdir(parents=True)
    weights_path = folder / "weights.npz"
    np.savez(weights_path, **dict(zip(("center", "scale", "weights"), fit_weights)))
    sources = ("presence.py", "presence-protocol.md", "challenge.py", "adapter.py")
    receipt = dict(summary=summary, training=training, development_fixture=provenance,
                   stress_fixture_sha256=stress_hash, weights_sha256=digest(weights_path),
                   sources={p: digest(HERE / p) for p in sources}, numpy=np.__version__,
                   python=platform.python_version(), elapsed_s=round(perf_counter() - start, 3),
                   development_rows=dev, stress_rows=probes)
    (folder / "result.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps(dict(summary=summary, development_fixture=provenance, elapsed_s=receipt["elapsed_s"]), indent=2))


if __name__ == "__main__":
    main()
