"""Render the synthetic speech for expP with Phonon (CPU) and cache it at 16 kHz under audio/experiments/expP/tts.npz.

Keys are "<role>|<voice>|<index>" with role in assistant / backchannel / floor. Each clip is trimmed to speech.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402


def trim(x, rel=0.02, pad=160):
    loud = np.flatnonzero(np.abs(x) > rel * max(float(np.abs(x).max()), 1e-6))
    return x[max(0, loud[0] - pad): loud[-1] + pad] if len(loud) else x[:0]


def main():
    import ptts
    from huggingface_hub import snapshot_download
    out_path = C.PRIVATE / "tts.npz"
    if out_path.exists():
        print("cached", out_path)
        return
    C.PRIVATE.mkdir(parents=True, exist_ok=True)
    cat = Path(snapshot_download(C.VOICE_CATALOG[0], revision=C.VOICE_CATALOG[1])) / "voices.jsonl"
    tts = ptts.TTS(lang="en")
    tts.add_voice_catalog(str(cat))
    jobs = []
    texts = C.assistant_texts()
    for vi, voice in enumerate(C.EN_VOICES):
        # Assistant answers: each voice renders a disjoint third of the 60 answers.
        jobs += [("assistant", voice, i, texts[i]) for i in range(vi % 3, len(texts), 3)]
        jobs += [("backchannel", voice, i, t) for i, t in enumerate(C.BACKCHANNELS)]
        jobs += [("floor", voice, i, t) for i, t in enumerate(C.FLOOR_TAKES)]
    store, t0 = {}, time.time()
    for n, (role, voice, i, text) in enumerate(jobs):
        chunks = []
        with tts.stream(text, voice=voice, seed=n) as audio:
            for c in audio:
                chunks.append(np.asarray(c, np.float32))
        x = trim(resample_poly(np.concatenate(chunks), 2, 3).astype(np.float32))
        if len(x) >= C.RATE // 10:
            store[f"{role}|{voice}|{i}"] = x
        if n % 100 == 0:
            print(n, "/", len(jobs), round(time.time() - t0), "s", flush=True)
    np.savez(out_path, **store)
    meta = dict(clips=len(store), jobs=len(jobs), seconds=round(time.time() - t0), ptts=ptts.__version__ if hasattr(ptts, "__version__") else "0.7.1",
                model=ptts.DEFAULT_MODEL, catalog=list(C.VOICE_CATALOG))
    (C.PRIVATE / "tts.json").write_text(json.dumps(meta, indent=2))
    print(meta)


if __name__ == "__main__":
    main()
