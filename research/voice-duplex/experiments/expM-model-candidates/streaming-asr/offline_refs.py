"""Offline finals on the dev subset: weak proxy references (sherpa Parakeet int8 and Whisper large-v3-turbo),
word-timestamp anchors (Parakeet Unified GGUF) and each streaming model's own offline final.
Private output: audio/experiments/expM/refs.json (transcripts; never commit)."""
import argparse, json, time
from importlib.metadata import version
import numpy as np
from common import *


def run_any(sess, x, **kw):
    import transcribe_cpp as tc
    try:
        return sess.run(x, language="en", **kw)
    except tc.UnsupportedRequest:
        return sess.run(x, language=None, **kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--max-s", type=float, default=20.0)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    clips, manifest_sha = load_subset(a.stride, a.max_s)
    audio = {c.id: read_audio(c) for c in clips}
    refs = {"clips": {c.id: {"dur": len(audio[c.id]) / RATE} for c in clips}, "meta": {"manifest_sha256": manifest_sha, "stride": a.stride, "max_s": a.max_s, "threads": a.threads, "versions": {}, "failures": {}, "offline_rtf": {}}}
    R, meta = refs["clips"], refs["meta"]

    import sherpa_onnx
    d = MODELS / "sherpa/sherpa-onnx-nemo-parakeet-unified-en-0.6b-int8-non-streaming"
    rec = sherpa_onnx.OfflineRecognizer.from_transducer(*(str(d / n) for n in ["encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx", "tokens.txt"]),
                                                       num_threads=a.threads, model_type="nemo_transducer", decoding_method="greedy_search", provider="cpu")
    t = time.perf_counter()
    for c in clips:
        s = rec.create_stream(); s.accept_waveform(RATE, audio[c.id]); rec.decode_stream(s); R[c.id]["ref_parakeet_sherpa"] = s.result.text.strip()
    meta["offline_rtf"]["ref_parakeet_sherpa"] = (time.perf_counter() - t) / sum(r["dur"] for r in R.values())
    meta["versions"]["sherpa_onnx"] = version("sherpa-onnx")

    from faster_whisper import WhisperModel
    from huggingface_hub import snapshot_download
    for key, repo in [("ref_whisper_turbo", "mobiuslabsgmbh/faster-whisper-large-v3-turbo"), ("own_whisper_base", "Systran/faster-whisper-base.en")]:
        try:
            path = str(sorted((Path.home() / ".cache/huggingface/hub" / ("models--" + repo.replace("/", "--")) / "snapshots").iterdir())[-1])
            meta["versions"][key + "_snapshot"] = Path(path).name
            m = WhisperModel(path, device="cpu", compute_type="int8", cpu_threads=a.threads, local_files_only=True)
            kw = dict(beam_size=1, temperature=0.0, condition_on_previous_text=False, vad_filter=False, language="en")
            list(m.transcribe(np.zeros(RATE, np.float32), **kw)[0])
            t = time.perf_counter()
            for c in clips:
                segs, _ = m.transcribe(audio[c.id], **kw); R[c.id][key] = " ".join(s.text.strip() for s in segs).strip()
            meta["offline_rtf"][key] = (time.perf_counter() - t) / sum(r["dur"] for r in R.values())
            del m
        except Exception as e:
            meta["failures"][key] = f"{type(e).__name__}: {e}"
    meta["versions"]["faster_whisper"] = version("faster-whisper"); meta["versions"]["ctranslate2"] = version("ctranslate2")

    import transcribe_cpp as tc
    meta["versions"]["transcribe_cpp"] = tc.__version__
    ggufs = {"parakeet-unified-en-0.6b": "parakeet-unified-en-0.6b-Q8_0.gguf", "nemotron-speech-streaming-en-0.6b": "nemotron-speech-streaming-en-0.6b-Q8_0.gguf",
             "nemotron-3.5-asr-streaming-0.6b": "nemotron-3.5-asr-streaming-0.6b-Q8_0.gguf", "moonshine-streaming-tiny": "moonshine-streaming-tiny-Q8_0.gguf",
             "moonshine-streaming-small": "moonshine-streaming-small-Q8_0.gguf", "moonshine-streaming-medium": "moonshine-streaming-medium-Q8_0.gguf"}
    for name, f in ggufs.items():
        try:
            model = tc.Model(str(MODELS / name / f), backend="cpu")
            with model.session(n_threads=a.threads) as sess:
                run_any(sess, np.zeros(RATE, np.float32))
                t = time.perf_counter()
                for c in clips:
                    res = run_any(sess, audio[c.id], timestamps="word" if name == "parakeet-unified-en-0.6b" else "none")
                    R[c.id]["own_" + name] = res.text.strip()
                    if name == "parakeet-unified-en-0.6b":
                        R[c.id]["anchor_words"] = [[w.text, w.t0_ms / 1000, w.t1_ms / 1000] for w in res.words]
                meta["offline_rtf"]["own_" + name] = (time.perf_counter() - t) / sum(r["dur"] for r in R.values())
            model.close()
        except Exception as e:
            meta["failures"]["own_" + name] = f"{type(e).__name__}: {e}"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "refs.json").write_text(json.dumps(refs, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"clips": len(clips), "audio_s": round(sum(r["dur"] for r in R.values()), 1), **{k: meta[k] for k in ("offline_rtf", "failures")}}, indent=1))


if __name__ == "__main__":
    main()
