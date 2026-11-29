"""Shared helpers for the expM streaming-ASR comparison. Private outputs go only under audio/experiments/expM/."""
import json, re, sys
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
AUDIO = REPO / "audio"
OUT = AUDIO / "experiments" / "expM" / "streaming-asr"
EXPF = REPO / "research" / "voice-duplex" / "experiments" / "expF-recording-evaluation"
MODELS = Path.home() / "moneo-voice-tests" / "models"
RATE = 16000
sys.path.insert(0, str(EXPF))

NUMBER_CURRENCY = set(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
    "sixteen seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety "
    "hundred thousand million billion point half euro euros cent cents pound pounds pence dollar "
    "dollars quid eur usd gbp".split()
)
_SMALL = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def say(n):
    if n < 20: return [_SMALL[n]]
    if n < 100: return [_TENS[n // 10]] + ([_SMALL[n % 10]] if n % 10 else [])
    if n < 1000: return [_SMALL[n // 100], "hundred"] + (say(n % 100) if n % 100 else [])
    return say(n // 1000) + ["thousand"] + (say(n % 1000) if n % 1000 else [])


def norm_word(token):
    """One written token -> list of normalized words (digits spelled out; punctuation dropped)."""
    token = re.sub(r"(\d),(\d{3})\b", r"\1\2", token.lower()).replace("-", " ")
    out = []
    for t in re.sub(r"[^a-z0-9.' ]+", " ", token).split():
        t = t.strip(".'")
        if re.fullmatch(r"\d+\.\d+", t):
            whole, cents = t.split("."); out += say(int(whole)) + say(int(cents))
        elif t.isdigit() and int(t) < 1_000_000: out += say(int(t))
        elif t: out.append(t.replace("'", ""))
    return out


def norm_text(text):
    out = []
    for tok in text.split():
        out += norm_word(tok)
    return out


def norm_with_src(text):
    """Normalized words plus the index of the written token each came from."""
    out, src = [], []
    for i, tok in enumerate(text.split()):
        for w in norm_word(tok):
            out.append(w); src.append(i)
    return out, src


def edit_distance(a, b):
    row = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        prev, row[0] = row[0], i
        for j in range(1, len(b) + 1):
            keep = row[j]; row[j] = min(row[j] + 1, row[j - 1] + 1, prev + (a[i - 1] != b[j - 1])); prev = keep
    return row[-1]


def load_subset(stride=3, max_s=20.0, offset=0):
    """Deterministic dev subset: train+dev clips only (select_clips excludes test), sorted by id, every stride-th clip <= max_s."""
    import bench_corpus
    root = AUDIO.resolve()
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    clips, _ = bench_corpus.select_clips(root, manifest, ("train", "dev"))
    clips = sorted(clips, key=lambda c: c.id)
    picked = [c for c in clips[offset::stride] if c.frames / RATE <= max_s]
    return picked, hashlib_hex((root / "manifest.json").read_bytes())


def hashlib_hex(b):
    import hashlib
    return hashlib.sha256(b).hexdigest()


def read_audio(clip):
    x, sr = sf.read(clip.path, dtype="float32")
    assert sr == RATE and x.ndim == 1
    return x
