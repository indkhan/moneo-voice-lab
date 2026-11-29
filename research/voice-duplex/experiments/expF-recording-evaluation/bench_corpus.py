"""Compare local recognizers on the train and development recordings in audio/manifest.json."""

import argparse
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import re
from time import perf_counter
import wave

import numpy as np
from filelock import FileLock

from prepare_corpus import RATE, atomic_write


AUDIO = Path(__file__).resolve().parents[4] / "audio"
WHISPER_REPO = "Systran/faster-whisper-base.en"
WHISPER_REV = "3d3d5dee26484f91867d81cb899cfcf72b96be6c"
NAMES = "Moneo Rewe Lidl Netto Amazon Netflix Spotify Uber Starbucks Scalable N26 ChatGPT".split()
PROMPT = ", ".join(NAMES) + "."
NUMBER_CURRENCY = set(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
    "sixteen seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety "
    "hundred thousand million billion point half euro euros cent cents pound pounds pence dollar "
    "dollars quid eur usd gbp € £ $".split()
)


@dataclass(frozen=True)
class Clip:
    id: str
    path: Path
    frames: int


def select_clips(root, manifest, splits=("train", "dev")):
    if manifest["version"] != 1 or manifest["sample_rate"] != RATE:
        raise ValueError("Unsupported prepared corpus format. Run prepare_corpus.py first.")
    clips, speakers, recordings = {}, set(), 0
    for rec in manifest["recordings"]:
        if rec["split"] not in splits:
            continue
        recordings += 1
        speakers.add(rec["speaker"])
        for segment in rec["segments"]:
            key = segment["id"]
            path = (root / segment["wav"]).resolve()
            if not path.is_relative_to(root) or key in clips:
                raise ValueError("Unexpected clip path or duplicate segment ID.")
            clips[key] = Clip(key, path, segment["end"] - segment["start"])
    if not clips:
        raise ValueError(f"No clips to compare in the selected splits: {', '.join(splits)}.")
    return list(clips.values()), {"recordings": recordings, "speaker_groups": len(speakers)}


def pcm_bytes(clip):
    with wave.open(str(clip.path), "rb") as handle:
        audio_format = handle.getframerate(), handle.getsampwidth(), handle.getnchannels()
        if audio_format != (RATE, 2, 1) or handle.getnframes() != clip.frames or clip.frames <= 0:
            raise ValueError("Clip format or length differs from the corpus manifest.")
        raw = handle.readframes(clip.frames)
    if len(raw) != clip.frames * 2:
        raise ValueError("Truncated clip.")
    return raw


def fingerprint(directory, files):
    hashes = {}
    for name in files:
        with (directory / name).open("rb") as handle:
            hashes[name] = hashlib.file_digest(handle, "sha256").hexdigest()
    return hashes


def decoders(whisper_dir, parakeet_dir, threads):
    from faster_whisper import WhisperModel
    from huggingface_hub import snapshot_download

    files = ["model.bin", "config.json", "tokenizer.json", "vocabulary.txt"]
    if whisper_dir is None:
        whisper_dir = Path(snapshot_download(
            WHISPER_REPO, revision=WHISPER_REV, allow_patterns=files, local_files_only=True
        ))
    if (whisper_dir / "preprocessor_config.json").exists():
        files.append("preprocessor_config.json")
    common = {
        "model": WHISPER_REPO, "files_sha256": fingerprint(whisper_dir, files),
        "faster_whisper": version("faster-whisper"), "ctranslate2": version("ctranslate2"),
        "threads": threads, "device": "cpu", "compute_type": "int8",
    }
    settings = dict(language="en", beam_size=1, temperature=0.0, condition_on_previous_text=False, vad_filter=False)
    model = WhisperModel(str(whisper_dir), device="cpu", compute_type="int8", cpu_threads=threads, local_files_only=True)

    def whisper(samples, prompt=None):
        segments, _ = model.transcribe(samples, initial_prompt=prompt, **settings)
        return " ".join(s.text.strip() for s in segments).strip()

    runs = {
        "plain": (dict(common, **settings, initial_prompt=None), whisper),
        "hinted": (dict(common, **settings, initial_prompt=PROMPT), lambda samples: whisper(samples, PROMPT)),
    }
    if parakeet_dir:
        import sherpa_onnx

        files = ["encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx", "tokens.txt"]
        config = {
            "model": "parakeet-unified-en-0.6b-int8-non-streaming", "files_sha256": fingerprint(parakeet_dir, files),
            "sherpa_onnx": version("sherpa-onnx"), "threads": threads, "device": "cpu", "decoding": "greedy_search",
        }
        recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
            *(str(parakeet_dir / name) for name in files),
            num_threads=threads, model_type="nemo_transducer", decoding_method="greedy_search", provider="cpu",
        )

        def parakeet(samples):
            stream = recognizer.create_stream()
            stream.accept_waveform(RATE, samples)
            recognizer.decode_stream(stream)
            return stream.result.text.strip()

        runs["parakeet"] = (config, parakeet)
    return runs


def atomic_json(path, value):
    atomic_write(path, (json.dumps(value, ensure_ascii=False, indent=1) + "\n").encode("utf-8"))


def flags_for(hypotheses):
    """Surface disagreements for listening. Number words and numerals retain their written forms."""
    tokens = {key: re.findall(r"[^\W_]+|[€£$]", text.casefold()) for key, text in hypotheses.items()}
    plain, hinted = tokens["plain"], tokens["hinted"]
    flags = []
    if plain != hinted:
        flags.append("hint_changed")
        before, after = Counter(plain), Counter(hinted)
        if any(after[name.lower()] > before[name.lower()] for name in NAMES):
            flags.append("hint_added")
        if any(after[name.lower()] < before[name.lower()] for name in NAMES):
            flags.append("hint_removed")
        numbers = [[w for w in words if w.isdecimal() or w in NUMBER_CURRENCY] for words in (plain, hinted)]
        if numbers[0] != numbers[1]:
            flags.append("number_or_currency_changed")
    if "parakeet" in tokens and plain != tokens["parakeet"]:
        flags.append("parakeet_disagrees")
    return flags


def benchmark(root, whisper_dir, parakeet_dir, threads, fresh, *, held_out=False):
    root = root.resolve()
    manifest_path = root / "manifest.json"
    manifest_bytes = manifest_path.read_bytes()
    splits = ("test",) if held_out else ("train", "dev")
    clips, summary = select_clips(root, json.loads(manifest_bytes), splits)
    runs = decoders(whisper_dir, parakeet_dir, threads)
    run_id = datetime.now(timezone.utc).isoformat()
    output_dir = root / "experiments"
    cache_dirs = {}
    for name, (config, decode) in runs.items():
        key = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
        cache_dirs[name] = output_dir / "asr-cache-v1" / key
        decode(np.zeros(RATE, dtype=np.float32))
    texts, flags, timings = {}, {}, {}
    cached = Counter()
    for index, clip in enumerate(clips):
        raw = pcm_bytes(clip)
        pcm_hash = hashlib.sha256(raw).hexdigest()
        samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768
        texts[clip.id], timings[clip.id] = {}, {}
        # Alternate prompt order on successive clips to balance first/second-pass effects.
        order = ["plain", "hinted"] if index % 2 == 0 else ["hinted", "plain"]
        if "parakeet" in runs:
            order.append("parakeet")
        for name in order:
            cache_file = cache_dirs[name] / (pcm_hash + ".json")
            if not fresh and cache_file.exists():
                row = json.loads(cache_file.read_text(encoding="utf-8"))
                cached[name] += 1
            else:
                start = perf_counter()
                text = runs[name][1](samples)
                row = {"text": text, "decode_s": perf_counter() - start, "run": run_id}
                atomic_json(cache_file, row)
            texts[clip.id][name] = row["text"]
            timings[clip.id][name] = {"decode_s": row["decode_s"], "run": row["run"]}
        flags[clip.id] = flags_for(texts[clip.id])
        if (index + 1) % 25 == 0:
            print(f"Decoded or reused {index + 1}/{len(clips)} clips.", flush=True)
    audio_s = sum(c.frames for c in clips) / RATE
    summary.update(
        clips=len(clips), audio_s=round(audio_s, 3), cached={name: cached[name] for name in runs},
        flagged=dict(Counter(flag for labels in flags.values() for flag in labels)),
        empty={name: sum(not row[name] for row in texts.values()) for name in runs},
        decode_rtf={name: round(sum(row[name]["decode_s"] for row in timings.values()) / audio_s, 4) for name in runs},
    )
    with FileLock(root / "prepared" / ".prepare.lock"):
        if manifest_path.read_bytes() != manifest_bytes:
            raise ValueError("Corpus changed during recognition. Run again to include the new inventory.")
        atomic_json(output_dir / ("asr-test.json" if held_out else "asr.json"), {
            "version": 1, "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
            "variants": list(runs), "splits": list(splits),
            "config": {name: cfg for name, (cfg, _) in runs.items()},
            "clips": texts, "flags": flags, "timings": timings, "summary": summary,
        })
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio-root", type=Path, default=AUDIO)
    parser.add_argument("--whisper-dir", type=Path, help="Local CTranslate2 base.en directory (defaults to pinned cached snapshot)")
    parser.add_argument("--parakeet-dir", type=Path, help="Also decode with the local Sherpa Parakeet Unified non-streaming int8 export")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--fresh", action="store_true", help="Measure again, bypassing private clip caches")
    parser.add_argument("--held-out", action="store_true", help="Evaluate only test and write a separate asr-test.json")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    benchmark(args.audio_root, args.whisper_dir, args.parakeet_dir, args.threads, args.fresh, held_out=args.held_out)
