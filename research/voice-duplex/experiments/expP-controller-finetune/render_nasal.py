"""Run 3 data: nasal and hummed backchannels ("mm", "mm-hmm", "uh-huh"), which every controller arm stops on
(LOG 37, 39). Two renderings per text and voice with different seeds. Keys continue render.py's format with indices
from 100, so they never collide. Output: audio/experiments/expP/tts-nasal.npz (ignored).
"""
import sys
import time
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
from render import trim  # noqa: E402

NASAL = ["mm", "mmm", "hmm", "mm hmm", "mmhmm", "m-hm", "uh huh", "mm-hmm, yeah", "mm, okay", "hm-hm"]


def main():
    import ptts
    from huggingface_hub import snapshot_download
    out = C.PRIVATE / "tts-nasal.npz"
    cat = Path(snapshot_download(C.VOICE_CATALOG[0], revision=C.VOICE_CATALOG[1])) / "voices.jsonl"
    tts = ptts.TTS(lang="en")
    tts.add_voice_catalog(str(cat))
    store, t0, n = {}, time.time(), 0
    for voice in C.EN_VOICES:
        for i, text in enumerate(NASAL):
            for rep in range(2):
                chunks = []
                with tts.stream(text, voice=voice, seed=10_000 + n) as audio:
                    for c in audio:
                        chunks.append(np.asarray(c, np.float32))
                n += 1
                x = trim(resample_poly(np.concatenate(chunks), 2, 3).astype(np.float32))
                if len(x) >= C.RATE // 10:
                    store[f"backchannel|{voice}|{100 + 2 * i + rep}"] = x
        print(voice, len(store), round(time.time() - t0), "s", flush=True)
    np.savez(out, **store)
    print("saved", len(store), "clips of", n)


if __name__ == "__main__":
    main()
