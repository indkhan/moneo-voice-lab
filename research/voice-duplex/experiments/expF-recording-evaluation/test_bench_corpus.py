"""Check held-out isolation and reuse when the private corpus grows."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import wave

import numpy as np

import bench_corpus as bench


class CorpusBenchmarkTests(unittest.TestCase):
    def test_flags_ignore_case_and_punctuation_but_keep_financial_changes(self):
        self.assertEqual(bench.flags_for({"plain": "Paid REWE.", "hinted": "paid rewe!"}), [])
        self.assertEqual(
            bench.flags_for({"plain": "I paid 50 at Rewe", "hinted": "I paid 15 at Lidl", "parakeet": ""}),
            ["hint_changed", "hint_added", "hint_removed", "number_or_currency_changed", "parakeet_disagrees"],
        )

    def test_new_recording_reuses_old_pcm_and_omits_unreadable_holdout(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "prepared").mkdir()
            manifest = {"version": 1, "sample_rate": bench.RATE, "recordings": [
                {"split": "test", "speaker": "reserved", "segments": [
                    {"id": "reserved", "wav": "missing.wav", "start": 0, "end": 1}
                ]}
            ]}

            def add(split, sample):
                with wave.open(str(root / f"{split}.wav"), "wb") as wav:
                    wav.setparams((1, 2, bench.RATE, 0, "NONE", ""))
                    wav.writeframes(np.full(400, sample, dtype="<i2").tobytes())
                manifest["recordings"].append({"split": split, "speaker": split, "segments": [
                    {"id": split, "wav": f"{split}.wav", "start": 0, "end": 400}
                ]})
                (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

            decoders = {
                "plain": ({"prompt": None}, lambda _: "fifteen euros"),
                "hinted": ({"prompt": "names"}, lambda _: "fifty euros"),
            }
            with patch.object(bench, "decoders", return_value=decoders), redirect_stdout(io.StringIO()):
                add("train", 123)
                bench.benchmark(root, None, None, 1, False)
                add("dev", 456)
                bench.benchmark(root, None, None, 1, False)
            report = json.loads((root / "experiments" / "asr.json").read_text(encoding="utf-8"))
            self.assertEqual(set(report["clips"]), {"train", "dev"})
            self.assertEqual(report["summary"]["cached"], {"plain": 1, "hinted": 1})
            self.assertEqual(report["summary"]["flagged"]["number_or_currency_changed"], 2)
            # Explicit evaluation of a synthetic holdout must preserve the development run.
            with wave.open(str(root / "missing.wav"), "wb") as wav:
                wav.setparams((1, 2, bench.RATE, 0, "NONE", ""))
                wav.writeframes(np.full(400, 789, dtype="<i2").tobytes())
            manifest["recordings"][0]["segments"][0]["end"] = 400
            (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            with patch.object(bench, "decoders", return_value=decoders), redirect_stdout(io.StringIO()):
                bench.benchmark(root, None, None, 1, False, held_out=True)
            held_out = json.loads((root / "experiments/asr-test.json").read_text(encoding="utf-8"))
            self.assertEqual(held_out["splits"], ["test"])
            self.assertEqual(set(held_out["clips"]), {"reserved"})
            self.assertEqual(json.loads((root / "experiments/asr.json").read_text(encoding="utf-8")), report)


if __name__ == "__main__":
    unittest.main()
