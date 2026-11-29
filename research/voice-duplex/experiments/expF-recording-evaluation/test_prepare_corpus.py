"""Regression checks for sample boundaries, corpus updates and split isolation."""

import json
import shutil
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np

import prepare_corpus as corpus


class CorpusTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        # Stereo 48 kHz with a non-silent tail exercises downmix, resampling and flush.
        frames = (np.arange(48000, dtype=np.int32) % 3000 + 300).astype("<i2")
        self.source = self.root / "originals/train/group-a/first.data"
        self.source.parent.mkdir(parents=True)
        with wave.open(str(self.source), "wb") as writer:
            writer.setparams((2, 2, 48000, 0, "NONE", "not compressed"))
            writer.writeframes(np.column_stack((frames, frames)))
        self.manifest = self.root / "manifest.json"

    def build(self):
        with patch.object(corpus, "get_speech_timestamps", return_value=[{"start": 84, "end": 14991}]):
            return corpus.prepare(self.root)["recordings"]

    def copy(self, source, relative):
        dest = self.root / "originals" / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, dest)
        return dest

    def test_flush_and_exact_bounds_survive_reimport(self):
        row, = self.build()
        self.assertEqual(row["samples"], 16000)
        self.assertEqual(row["source_format"]["channels"], 2)
        clip, = row["segments"]
        with wave.open(str(self.root / row["wav"]), "rb") as full:
            self.assertEqual((full.getnchannels(), full.getsampwidth(), full.getframerate()), (1, 2, 16000))
            pcm = full.readframes(full.getnframes())
        self.assertNotEqual(pcm[-32:], bytes(32))
        with wave.open(str(self.root / clip["wav"]), "rb") as segment:
            self.assertEqual(segment.readframes(segment.getnframes()), pcm[2 * clip["start"]:2 * clip["end"]])
        self.copy(self.root / row["wav"], "train/group-a/batch-two/new name.wav")
        repeated, = self.build()
        self.assertEqual(repeated["id"], row["id"])
        self.assertEqual(repeated["segments"], row["segments"])
        self.assertEqual(len(repeated["aliases"]), 1)
        self.assertNotEqual(repeated["source_sha256"], repeated["aliases"][0]["source_sha256"])
        before = self.manifest.read_bytes()
        self.build()
        self.assertEqual(self.manifest.read_bytes(), before)

    def test_duplicate_across_groups_does_not_publish_partial_update(self):
        original, = self.build()
        self.copy(self.root / original["wav"], "dev/group-b/reencoded.wav")
        with self.assertRaisesRegex(ValueError, "conflicting speaker"):
            self.build()
        self.assertEqual(json.loads(self.manifest.read_text())["recordings"], [original])

    def test_moving_a_known_group_to_another_split_fails(self):
        self.build()
        self.copy(self.source, "test/GROUP-A/part one.wav")
        self.source.unlink()
        with self.assertRaisesRegex(ValueError, "more than one split"):
            self.build()

    def test_no_speech_preserves_full_timeline(self):
        with patch.object(corpus, "get_speech_timestamps", return_value=[]):
            row, = corpus.prepare(self.root)["recordings"]
        self.assertEqual(row["samples"], 16000)
        self.assertEqual(row["segments"], [])
        self.assertIn("no_detected_speech", row["quality"]["flags"])
        self.assertTrue((self.root / row["wav"]).is_file())


if __name__ == "__main__":
    unittest.main()
