"""Unit tests for referee family-independence guard and sealed test-split isolation."""

import json
from pathlib import Path
import tempfile
import unittest
import wave

import numpy as np

from referee import FORBIDDEN_FAMILY_TOKENS, validate_referee_name, validate_referee_pair
from run_corpus import load_train_dev_clips


class TestPipelineGuards(unittest.TestCase):
    def test_forbidden_families_rejected(self):
        for bad in (
            "nemotron-3.5-asr-streaming-0.6b",
            "parakeet-unified-en-0.6b",
            "canary-1b-v2",
            "qwen3-asr-1.7b",
            "whisper-large-v3-turbo",
            "moonshine-streaming-medium",
        ):
            with self.assertRaises(ValueError):
                validate_referee_name(bad)

    def test_same_family_pair_rejected(self):
        with self.assertRaises(ValueError):
            validate_referee_pair("granite-speech-4.1-2b", "granite-speech-5.0-470m-turboctc")

    def test_distinct_allowed_pair_accepted(self):
        sa, sb = validate_referee_pair("cohere-transcribe-03-2026", "granite-speech-4.1-2b")
        self.assertNotEqual(sa.family, sb.family)
        for token in FORBIDDEN_FAMILY_TOKENS:
            self.assertNotIn(token, sa.name.lower())
            self.assertNotIn(token, sb.name.lower())

    def test_sealed_test_split_never_loaded(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("tr.wav", "dv.wav", "ts.wav"):
                with wave.open(str(root / name), "wb") as w:
                    w.setparams((1, 2, 16_000, 0, "NONE", "not compressed"))
                    w.writeframes(np.zeros(1600, dtype="<i2").tobytes())
            manifest = {
                "version": 1,
                "sample_rate": 16_000,
                "recordings": [
                    {"id": "r1", "speaker": "spk-01", "split": "train", "segments": [{"id": "c1", "wav": "tr.wav", "start": 0, "end": 1600}]},
                    {"id": "r2", "speaker": "spk-02", "split": "dev", "segments": [{"id": "c2", "wav": "dv.wav", "start": 0, "end": 1600}]},
                    {"id": "r3", "speaker": "spk-04", "split": "test", "segments": [{"id": "c3", "wav": "ts.wav", "start": 0, "end": 1600}]},
                ],
            }
            (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            clips, _sha, counts = load_train_dev_clips(root)
            self.assertEqual([c["id"] for c in clips], ["c1", "c2"])
            self.assertEqual(counts, {"train": 1, "dev": 1, "total_train_dev": 2, "sealed_test_excluded": 1})


if __name__ == "__main__":
    unittest.main()
