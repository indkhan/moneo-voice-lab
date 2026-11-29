"""Check that the listening interface keeps split boundaries and verified references intact."""

import io
import json
import tempfile
import unittest
import wave
from pathlib import Path

from review import Corpus, StaleReview


class ReviewTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        with wave.open(str(self.root / "full.wav"), "wb") as out:
            out.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            out.writeframes(bytes(320000))
        recs = []
        for split in ("train", "dev", "test"):
            cid = split + "-clip"
            recs.append({"id": split + "-recording", "speaker": split + "-group", "split": split,
                         "source": split + ".ogg", "wav": "full.wav", "segments": [
                             {"id": cid, "start": 16000, "end": 32000, "wav": cid + ".wav"}]})
        (self.root / "manifest.json").write_text(json.dumps({
            "version": 1, "sample_rate": 16000, "recordings": recs,
        }), encoding="utf-8")
        asr = {"variants": ["plain", "hinted"], "clips": {
            "train-clip": {"plain": "spent ten", "hinted": "spent twelve"},
            "dev-clip": {"plain": "spent ten"},
        }}
        (self.root / "experiments").mkdir()
        (self.root / "experiments/asr.json").write_text(json.dumps(asr), encoding="utf-8")
        self.review = Corpus(self.root, ("train", "dev"))

    def save(self, split, status="verified", text="spent ten", revision=0):
        return self.review.save({"id": split + "-clip", "status": status, "text": text,
                                 "kind": "unspecified", "saw_models": False, "revision": revision})

    def test_only_enabled_splits_can_be_read_or_labeled(self):
        self.assertEqual({c["split"] for c in self.review.session()["clips"]}, {"train", "dev"})
        with self.assertRaises(KeyError):
            self.review.audio("test-clip", True)
        with self.assertRaises(KeyError):
            self.save("test")
        with wave.open(io.BytesIO(self.review.audio("train-clip", True)), "rb") as out:
            self.assertEqual(out.getnframes(), 80000)  # 1 s left, 1 s clip, 3 s right

    def test_reopen_and_export_require_verification_and_fresh_revision(self):
        with self.assertRaises(ValueError):
            self.save("train", text="  ")
        self.save("train", status="pending")
        with self.assertRaises(StaleReview):
            self.save("train")
        self.save("train", revision=1)
        self.save("dev")
        self.assertEqual(self.review.export("train"), 1)
        file = self.root / "exports/train.jsonl"
        self.assertEqual(json.loads(file.read_text())["id"], "train-clip")
        self.save("train", status="excluded", revision=2)
        self.assertEqual(self.review.export("train"), 0)
        self.assertEqual(file.read_text(), "")

    def test_scores_compare_the_same_verified_clips(self):
        self.assertIsNone(self.review.scores()["wer_percent"]["plain"])
        self.save("train")
        self.save("dev")
        self.assertEqual(self.review.scores(), {
            "verified_clips": 2, "paired_clips": 1, "reference_words": 2,
            "wer_percent": {"plain": 0.0, "hinted": 50.0},
        })


if __name__ == "__main__":
    unittest.main()
