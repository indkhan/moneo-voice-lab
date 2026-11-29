"""Shared helpers: expF timeline reuse, fingerprints and results.json merging.

The 24 timelines come from expF's boundaries/run.py (CASES, VOICES, GAPS_MS, lead
and tail silence, phrase spans and score()), imported unchanged so every detector
here is scored on the same audio construction and the same scoring function.
"""

import hashlib
import importlib.util
import json
import platform
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
EXPERIMENTS = HERE.parents[1]
EXPF_RUN = EXPERIMENTS / "expF-recording-evaluation" / "boundaries" / "run.py"
PRIVATE = ROOT / "audio" / "experiments" / "expM"
RESULTS = HERE / "results.json"
RATE = 16_000


def load_expf():
    spec = importlib.util.spec_from_file_location("expf_boundaries_run", EXPF_RUN)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def build_timelines(expf):
    """Rebuild expF's 24 timelines exactly (same loops, order and construction)."""
    cache = PRIVATE / "timelines.npz"
    out, pieces = [], {}
    if cache.exists():
        pieces = dict(np.load(cache))
    fresh = {}
    lead, tail = expf.silence(200), expf.silence(1500)
    for voice in expf.VOICES:
        for ci, (separate, first_text, second_text) in enumerate(expf.CASES):
            keys = [f"{voice}|{ci}|{k}" for k in (0, 1)]
            if all(k in pieces for k in keys):
                first, second = (pieces[k] for k in keys)
            else:
                first, second = (np.frombuffer(expf.speak(t, voice), dtype="<i2") for t in (first_text, second_text))
                fresh.update(zip(keys, (first, second)))
            for gap_ms in expf.GAPS_MS:
                gap = expf.silence(gap_ms)
                left_end = len(lead) + len(first)
                right_start = left_end + len(gap)
                out.append(dict(
                    id=f"{voice.split()[1]}-c{ci}-g{gap_ms}", voice=voice, case=ci, gap_ms=gap_ms,
                    separate=separate, texts=(first_text, second_text),
                    phrases=((len(lead), left_end), (right_start, right_start + len(second))),
                    samples=np.concatenate((lead, first, gap, second, tail)),
                ))
    if fresh:
        PRIVATE.mkdir(parents=True, exist_ok=True)
        np.savez(cache, **pieces, **fresh)
    return out


def sha(path, n=16):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:n]


def environment():
    import importlib.metadata as md
    pk = {}
    for name in ("numpy", "torch", "onnxruntime", "faster-whisper", "inworld-sava", "transformers", "pywin32"):
        try:
            pk[name] = md.version(name)
        except md.PackageNotFoundError:
            pk[name] = None
    return dict(python=platform.python_version(), platform=platform.platform(), cpu="Intel Core i5-12450HX (12 logical)",
                packages=pk)


def merge_results(key, value):
    data = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
    data[key] = value
    RESULTS.write_text(json.dumps(data, indent=2))


def build_continuous(expf):
    """Each case synthesized once with SAPI so prosody runs through the cut, then split at an
    SSML bookmark (after the incomplete word, or between the two sentences) and given an inserted zero gap (200/600/1200 ms).
    Same lead/tail/gap lengths and phrase-span convention as expF. Complete-request pairs are also
    synthesized as one two-sentence utterance and split at the sentence boundary (24 timelines in all)."""
    import pythoncom
    from win32com.client import Dispatch, DispatchWithEvents

    class Handler:
        def OnBookmark(self, StreamNumber, StreamPosition, Bookmark, BookmarkId):
            self.marks.append(int(StreamPosition))

    def synth(xml, voice):
        pythoncom.CoInitialize()
        v = DispatchWithEvents("SAPI.SpVoice", Handler)
        v.marks = []
        v.Voice = v.GetVoices(f"Name={voice}").Item(0)
        st, f = Dispatch("SAPI.SpMemoryStream"), Dispatch("SAPI.SpAudioFormat")
        f.Type = 18
        st.Format = f
        v.AllowAudioOutputFormatChangesOnNextSet = False
        v.AudioOutputStream = st
        v.Speak(xml, 8)  # SVSFIsXML
        pythoncom.PumpWaitingMessages()
        pcm = np.frombuffer(bytes(st.GetData()), dtype="<i2")
        return pcm, v.marks[0] // 2

    cache = PRIVATE / "continuous.npz"
    store = dict(np.load(cache)) if cache.exists() else {}
    fresh = {}
    out = []
    lead, tail = expf.silence(200), expf.silence(1500)
    for voice in expf.VOICES:
        for ci, (separate, first_text, second_text) in enumerate(expf.CASES):
            key = f"{voice}|{ci}"
            if key + "|pcm" not in store:
                pcm, cut = synth(f'{first_text}<bookmark mark="cut"/> {second_text}', voice)
                fresh[key + "|pcm"], fresh[key + "|cut"] = pcm, np.array(cut)
                store.update(fresh)
            pcm, cut = store[key + "|pcm"], int(store[key + "|cut"])
            sig = np.flatnonzero(np.abs(pcm.astype(np.int32)) >= 128)
            a, b = sig[0], sig[-1] + 1
            # The bookmark can sit inside SAPI's own pause; trim to the last/first active 10 ms block around it so
            # phrase spans cover speech only (the natural pause is replaced by the inserted gap).
            env = np.abs(pcm[: len(pcm) // 160 * 160].astype(np.int32)).reshape(-1, 160).max(axis=1) >= 128
            blocks = np.flatnonzero(env)
            e1 = (blocks[blocks < cut // 160][-1] + 1) * 160
            s2 = blocks[blocks >= cut // 160][0] * 160
            first, second = pcm[a:e1], pcm[s2:b]
            for gap_ms in expf.GAPS_MS:
                gap = expf.silence(gap_ms)
                le = len(lead) + len(first)
                rs = le + len(gap)
                out.append(dict(id=f"{voice.split()[1]}-cont{ci}-g{gap_ms}", voice=voice, case=ci, gap_ms=gap_ms,
                                separate=separate, texts=(first_text, second_text),
                                phrases=((len(lead), le), (rs, rs + len(second))),
                                samples=np.concatenate((lead, first, gap, second, tail))))
    if fresh:
        PRIVATE.mkdir(parents=True, exist_ok=True)
        np.savez(cache, **store)
    return out
