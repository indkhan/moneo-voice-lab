"""Exercise script parsing and conservative matching with public text."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from bench_corpus import RATE
from reading_matches import SCRIPT, build_index, load_prompts, suggest, tokens


class ReadingMatchesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prompts = load_prompts(SCRIPT.read_text(encoding="utf-8"))
        cls.references = {key: tokens(value) for key, value in cls.prompts.items()}

    def match(self, plain, **other):
        return suggest({"plain": plain, **other}, self.prompts, self.references)

    def test_loads_individual_turns_without_stage_directions(self):
        self.assertEqual(sum(key.startswith("P1-") for key in self.prompts), 30)
        self.assertEqual(sum(key.startswith("C") for key in self.prompts), 44)
        self.assertEqual(sum(key.startswith("I") for key in self.prompts), 24)
        self.assertEqual(self.prompts["C1-2"], "And last month?")
        self.assertEqual(self.prompts["I1-3"], "No, this month.")
        self.assertNotIn(chr(0x270b), self.prompts["I1-2"])

    def test_recognizes_isolated_turns_without_recording_order(self):
        for prompt_id in ("C12-2", "P1-20"):
            public_line = self.prompts[prompt_id]
            match = self.match(public_line.lower(), hinted="unrelated", parakeet=public_line)
            self.assertEqual(match["prompt_id"], prompt_id)
            self.assertEqual(match["text"], public_line)

    def test_abstains_for_duplicates_short_fragments_and_mixed_turns(self):
        self.assertIsNone(self.match(self.prompts["P1-1"]))
        self.assertIsNone(self.match("last month"))
        self.assertIsNone(self.match("I am having lunch with friends"))
        self.assertIsNone(self.match(self.prompts["P1-20"] + " " + self.prompts["C12-2"]))

    def test_abstains_when_unprompted_models_disagree(self):
        self.assertIsNone(self.match(self.prompts["P1-20"], parakeet=self.prompts["C12-2"]))

    def test_index_excludes_free_talk_and_rejects_stale_or_held_out_asr(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "prepared").mkdir()
            (root / "experiments").mkdir()
            recordings = []
            for clip_id, split, source in (
                ("a", "train", "reading.wav"),
                ("b", "dev", "part-4.wav"),
                ("c", "dev", "unmarked.wav"),
                ("d", "test", "test.wav"),
            ):
                recordings.append({
                    "id": clip_id, "split": split, "speaker": split, "source": source,
                    "segments": [{"id": clip_id, "wav": source, "start": 0, "end": RATE}],
                })
            manifest = json.dumps({"version": 1, "sample_rate": RATE, "recordings": recordings}).encode()
            (root / "manifest.json").write_bytes(manifest)
            asr_path = root / "experiments" / "asr.json"
            report = {
                "version": 1, "manifest_sha256": hashlib.sha256(manifest).hexdigest(),
                "clips": {key: {"plain": self.prompts["P1-20"]} for key in "abc"},
            }
            asr_path.write_text(json.dumps(report), encoding="utf-8")
            self.assertEqual(build_index(root, SCRIPT, {"c"}), (2, 2, 1))
            index = json.loads((root / "experiments" / "reading-matches.json").read_text(encoding="utf-8"))
            self.assertEqual(set(index["clips"]), {"a", "b"})
            report["clips"]["d"] = report["clips"]["a"]
            asr_path.write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaises(ValueError):
                build_index(root, SCRIPT, {"c"})
            del report["clips"]["d"]
            (root / "manifest.json").write_bytes(manifest + b"\n")
            asr_path.write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaises(ValueError):
                build_index(root, SCRIPT, {"c"})


if __name__ == "__main__":
    unittest.main()
