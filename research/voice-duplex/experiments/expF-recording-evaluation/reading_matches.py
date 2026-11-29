"""Suggest public script turns for private train and development clips."""

import argparse
from difflib import SequenceMatcher
import hashlib
import json
from pathlib import Path
import re

from filelock import FileLock

from bench_corpus import AUDIO, atomic_json, select_clips


SCRIPT = Path(__file__).resolve().parents[2] / "reading-script.md"


def load_prompts(script):
    prompts = {}
    part = None
    for line in script.splitlines():
        heading = re.match(r"## Part (\d+):", line)
        if heading:
            part = int(heading[1])
        if part == 1:
            item = re.fullmatch(r"(\d+)\. (.+)", line)
            if item:
                prompts[f"P1-{item[1]}"] = item[2]
        elif part in (2, 3):
            item = re.fullmatch(r"- \*\*([CI]\d+)\.\*\* (.+)", line)
            if item:
                for index, turn in enumerate(item[2].split(" \u00b7 "), 1):
                    if part == 3:
                        turn = re.sub(r"^(?:You|Moneo)(?: \(\U0000270b\))?: ", "", turn)
                        turn = turn.replace(" \U0000270b", "")
                    prompts[f"{item[1]}-{index}"] = turn
        elif part == 4:
            break
    if not prompts:
        raise ValueError("No reading prompts found.")
    return prompts


def tokens(text):
    return re.findall(r"[^\W_]+", text.casefold().replace("\u2019", "'").replace("'", ""))


def candidate(text, prompt_tokens):
    words = tokens(text)
    if len(words) < 3:
        return None
    ranked = sorted(
        (SequenceMatcher(None, reference, words, autojunk=False).ratio(), prompt_id)
        for prompt_id, reference in prompt_tokens.items()
    )
    score, prompt_id = ranked[-1]
    runner_up = ranked[-2][0] if len(ranked) > 1 else 0
    if score - runner_up < 0.10:
        return None
    if score == 1 or (len(words) >= 4 and score >= 0.88):
        return prompt_id, score
    return None


def suggest(hypotheses, prompts, prompt_tokens):
    plain = candidate(hypotheses["plain"], prompt_tokens)
    if plain is None:
        return None
    prompt_id, score = plain
    if "parakeet" in hypotheses:
        other = candidate(hypotheses["parakeet"], prompt_tokens)
        if other is None or other[0] != prompt_id:
            return None
        score = min(score, other[1])
    return {"prompt_id": prompt_id, "text": prompts[prompt_id], "score": round(score, 3)}


def build_index(root, script, excluded_recordings):
    root = root.resolve()
    output = root / "experiments"
    with FileLock(root / "prepared" / ".prepare.lock"):
        manifest_bytes = (root / "manifest.json").read_bytes()
        manifest = json.loads(manifest_bytes)
        clips, _ = select_clips(root, manifest)
        report = json.loads((output / "asr.json").read_text(encoding="utf-8"))
        if (
            report["version"] != 1
            or report["manifest_sha256"] != hashlib.sha256(manifest_bytes).hexdigest()
            or set(report["clips"]) != {clip.id for clip in clips}
        ):
            raise ValueError("ASR report does not match the current train/dev manifest.")
        excluded = set()
        for recording in manifest["recordings"]:
            if recording["split"] not in ("train", "dev"):
                continue
            if recording["id"] in excluded_recordings:
                excluded.update(segment["id"] for segment in recording["segments"])
        prompts = load_prompts(script.read_text(encoding="utf-8"))
        prompt_tokens = {key: tokens(text) for key, text in prompts.items()}
        matches = {}
        for clip in clips:
            if clip.id in excluded:
                continue
            match = suggest(report["clips"][clip.id], prompts, prompt_tokens)
            if match:
                matches[clip.id] = match
        atomic_json(output / "reading-matches.json", {"clips": matches})
    return len(matches), len(clips) - len(excluded), len(excluded)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio-root", type=Path, default=AUDIO)
    parser.add_argument("--script", type=Path, default=SCRIPT)
    parser.add_argument("--exclude-recordings-file", type=Path, help="Private file with one free-talk recording ID per line")
    args = parser.parse_args()
    excluded = set()
    if args.exclude_recordings_file:
        excluded = set(args.exclude_recordings_file.read_text(encoding="utf-8").split())
    matches, eligible, skipped = build_index(args.audio_root, args.script, excluded)
    print(f"Suggested {matches}/{eligible} clips. Skipped {skipped} free-talk clips.")
