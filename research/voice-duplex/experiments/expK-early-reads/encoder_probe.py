"""Probe the exact encoder states consumed by the normal faster-whisper decoder."""

import hashlib
import json
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from faster_whisper import WhisperModel
from faster_whisper.transcribe import pad_or_trim
from huggingface_hub import snapshot_download

from fixtures import load_examples, load_pcm


HERE = Path(__file__).resolve().parent
OUT = HERE.parents[3] / "audio" / "experiments" / "expK"
REVISION = "3d3d5dee26484f91867d81cb899cfcf72b96be6c"
LABELS = ("defer", "groceries", "transport")
OPTIONS = dict(language="en", beam_size=1, temperature=0, condition_on_previous_text=False,
               without_timestamps=True, vad_filter=False)


def unit_rows(matrix):
    return matrix / np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-9)


@dataclass
class Head:
    center: np.ndarray
    weights: np.ndarray
    prior: np.ndarray

    @classmethod
    def fit(cls, features, labels):
        center = features.mean(axis=0)
        x = unit_rows(features - center)
        y = np.eye(len(LABELS))[labels]
        prior = y.mean(axis=0)
        dual = np.linalg.solve(x @ x.T + 0.1 * np.eye(len(x)), y - prior)
        return cls(center, x.T @ dual, prior)

    def predict(self, vector):
        x = unit_rows((vector - self.center)[None, :])
        return LABELS[int(np.argmax(x @ self.weights + self.prior))]


class SharedWhisper(WhisperModel):
    """A single-worker inference instrument. The decoder receives the untouched StorageView."""

    def __init__(self):
        snapshot = snapshot_download("Systran/faster-whisper-base.en", revision=REVISION, local_files_only=True,
                                     allow_patterns=("config.json", "model.bin", "tokenizer.json", "vocabulary.txt"))
        super().__init__(snapshot, device="cpu", compute_type="int8", cpu_threads=4, local_files_only=True)
        self.tap_frames = 0
        self.vector = None
        self.calls = 0
        self.head = None
        self.candidate = None
        self.decision_at = None

    def encode(self, features):
        hidden = super().encode(features)
        self.calls += 1
        if self.tap_frames:
            array = np.asarray(hidden)
            self.hidden_shape = array.shape
            self.hidden_dtype = str(array.dtype)
            frames = array[0, :self.tap_frames]
            self.vector = np.concatenate((frames.mean(axis=0), frames[3 * len(frames) // 4:].mean(axis=0)))
            if self.head is not None:
                self.candidate = self.head.predict(self.vector)
            self.decision_at = perf_counter()
        return hidden

    def observe(self, pcm):
        features = self.feature_extractor(pcm)
        size = features.shape[-1] - 1  # generate_segments removes the final STFT hop
        self.encode(pad_or_trim(features[:, :size]))

    def start(self, pcm):
        if not 320 <= len(pcm) <= 30 * 16000:
            raise ValueError("Probe expects one nonempty Whisper window")
        hop = self.feature_extractor.hop_length
        self.tap_frames = (len(pcm) // hop + 1) // 2
        self.vector = self.candidate = self.decision_at = None
        self.calls = 0

    def embed(self, pcm):
        self.start(pcm)
        self.observe(pcm)
        return self.vector

    def run(self, pcm, mode):
        expected_calls = {"asr": 1, "shared": 1, "separate": 2}[mode]
        start = perf_counter()
        self.start(pcm)
        if mode == "separate":
            self.observe(pcm)
        if mode != "shared":
            self.tap_frames = 0
        segments, _ = self.transcribe(pcm, **OPTIONS)
        text = " ".join(segment.text.strip() for segment in segments).strip()
        end = perf_counter()
        if self.calls != expected_calls or (mode != "asr" and self.decision_at is None):
            raise RuntimeError("Unexpected number of encoder calls on a single window")
        return dict(text=text, prediction=self.candidate, calls=self.calls,
                    candidate_ms=None if self.decision_at is None else round((self.decision_at - start) * 1000, 3),
                    total_ms=round((end - start) * 1000, 3))


def outcomes(rows, key):
    supported = [r for r in rows if r["label"] != "defer"]
    return dict(observations=len(rows), supported=len(supported),
                exact=sum(r[key] == r["label"] for r in rows),
                correct_reads=sum(r[key] == r["label"] for r in supported),
                false_reads=sum(r[key] != "defer" and r["label"] == "defer" for r in rows),
                wrong_category=sum(r[key] not in ("defer", r["label"]) for r in supported),
                missed_reads=sum(r[key] == "defer" for r in supported))


def measure():
    model = SharedWhisper()
    examples = load_examples()
    train = [e for e in examples if e["split"] == "train"]
    vectors, durations = [], []
    for e in train:
        pcm = load_pcm(e)
        vectors.append(model.embed(pcm))
        durations.append(len(pcm))
    train_y = np.array([LABELS.index(e["label"]) for e in train])
    features = np.stack(vectors)
    head = Head.fit(features, train_y)
    shuffled = Head.fit(features, np.random.default_rng(20261129).permutation(train_y))
    duration_by_label = [np.mean(np.array(durations)[train_y == i]) for i in range(len(LABELS))]
    model.head = head
    warm = load_pcm(train[0])
    model.run(warm, "separate")
    model.run(warm, "shared")
    rows = []
    test_fingerprint = hashlib.sha256()
    for e in sorted((example for example in examples if example["split"] != "train"), key=lambda e: e["id"]):
        pcm = load_pcm(e)
        pcm_bytes = pcm.astype("<f4", copy=False).tobytes()
        if e["split"] == "test":
            test_fingerprint.update(json.dumps(e, sort_keys=True).encode())
            test_fingerprint.update(pcm_bytes)
        pair = {}
        order = ("separate", "shared") if len(rows) % 2 == 0 else ("shared", "separate")
        vectors = {}
        for mode in order:
            pair[mode] = model.run(pcm, mode)
            vectors[mode] = model.vector.copy()
        vector = vectors["shared"]
        if (pair["shared"]["text"] != pair["separate"]["text"] or
                pair["shared"]["prediction"] != pair["separate"]["prediction"] or
                not np.allclose(vector, vectors["separate"], atol=1e-6, rtol=1e-5)):
            raise RuntimeError("The reuse comparison changed a transcript, representation or decision")
        rows.append(dict(id=e["id"], split=e["split"], label=e["label"], prediction=pair["shared"]["prediction"],
                         shuffled=shuffled.predict(vector), defer="defer",
                         duration=LABELS[int(np.argmin(np.abs(np.asarray(duration_by_label) - len(pcm))))],
                         pcm_sha256=hashlib.sha256(pcm_bytes).hexdigest(), **pair))
    test = [r for r in rows if r["split"] == "test"]
    dev = [r for r in rows if r["split"] == "dev"]
    times = {mode: {k: round(median(r[mode][k] for r in test), 2)
                    for k in ("candidate_ms", "total_ms")} for mode in ("shared", "separate")}
    controls = ("prediction", "duration", "shuffled", "defer")
    summary = dict(revision=REVISION, packages={p: version(p) for p in ("faster-whisper", "ctranslate2", "numpy")},
                   code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   fixture_sha256=hashlib.sha256(json.dumps(examples, sort_keys=True).encode()).hexdigest(),
                   test_pcm_fixture_sha256=test_fingerprint.hexdigest(),
                   train=len(train), dev=len(dev), test=len(test),
                   hidden_shape=model.hidden_shape, hidden_dtype=model.hidden_dtype,
                   dimensions=int(features.shape[1]), test_median_ms=times,
                   paired_total_saving_ms=round(median(r["separate"]["total_ms"] - r["shared"]["total_ms"]
                                                       for r in test), 2),
                   dev_outcomes={k: outcomes(dev, k) for k in controls},
                   test_outcomes={k: outcomes(test, k) for k in controls})
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "head.npz", center=head.center, weights=head.weights, prior=head.prior)
    (OUT / "encoder.json").write_text(json.dumps(dict(summary=summary,rows=rows), indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    print(json.dumps(measure(), indent=2))
