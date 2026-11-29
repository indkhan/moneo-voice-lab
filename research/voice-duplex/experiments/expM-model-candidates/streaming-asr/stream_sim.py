"""Timed software replay of streaming recognisers on the dev subset (train+dev only; test is never opened).

Audio is delivered in arrival order. Time is a virtual clock: a chunk that ends at audio time t arrives at t, a
decode starts when both the audio and the recogniser are free, and its measured wall-clock compute time advances
the clock. Nothing sleeps, so the replay is fast but queueing delay from a slow recogniser is included.
Private output: audio/experiments/expM/series/<candidate>.json (partial series with text; never commit).
"""
import argparse, hashlib, json, time
from importlib.metadata import version
import numpy as np
import psutil
from common import *

FEED_MS = 160


def candidates():
    import transcribe_cpp as tc
    pk = lambda l, c, r: tc.ParakeetBufferedStreamOptions(left_ms=l, chunk_ms=c, right_ms=r)
    g = lambda d, f: (MODELS / d / f)
    pku = g("parakeet-unified-en-0.6b", "parakeet-unified-en-0.6b-Q8_0.gguf")
    return {
        # Parakeet Unified GGUF in transcribe.cpp's buffered (chunked-attention) streaming mode.
        "pku_L5600_C160_R160": dict(kind="tc", path=pku, fam=lambda: pk(5600, 160, 160)),
        "pku_L5600_C560_R560": dict(kind="tc", path=pku, fam=lambda: pk(5600, 560, 560)),
        "pku_L5600_C160_R0": dict(kind="tc", path=pku, fam=lambda: pk(5600, 160, 0)),
        "pku_L5600_C560_R0": dict(kind="tc", path=pku, fam=lambda: pk(5600, 560, 0)),
        "pku_L5600_C80_R80": dict(kind="tc", path=pku, fam=lambda: pk(5600, 80, 80)),
        "pku_L2000_C320_R320": dict(kind="tc", path=pku, fam=lambda: pk(2000, 320, 320)),
        "pku_default": dict(kind="tc", path=pku, fam=lambda: None),
        # Natively streaming cache-aware / streaming-encoder models.
        "nemotron_speech_stream": dict(kind="tc", path=g("nemotron-speech-streaming-en-0.6b", "nemotron-speech-streaming-en-0.6b-Q8_0.gguf"), fam=lambda: None),
        "nemotron_3.5_stream": dict(kind="tc", path=g("nemotron-3.5-asr-streaming-0.6b", "nemotron-3.5-asr-streaming-0.6b-Q8_0.gguf"), fam=lambda: None),
        "moonshine_tiny": dict(kind="tc", path=g("moonshine-streaming-tiny", "moonshine-streaming-tiny-Q8_0.gguf"), fam=lambda: tc.MoonshineStreamingOptions()),
        "moonshine_small": dict(kind="tc", path=g("moonshine-streaming-small", "moonshine-streaming-small-Q8_0.gguf"), fam=lambda: tc.MoonshineStreamingOptions()),
        "moonshine_medium": dict(kind="tc", path=g("moonshine-streaming-medium", "moonshine-streaming-medium-Q8_0.gguf"), fam=lambda: tc.MoonshineStreamingOptions()),
        # Re-decode a growing prefix on a fixed tick (incumbent control and a Parakeet equivalent).
        "whisper_base_prefix500": dict(kind="fw", step=0.5),
        "whisper_base_prefix1000": dict(kind="fw", step=1.0),
        "parakeet_sherpa_prefix500": dict(kind="sherpa", step=0.5),
    }


def replay_tc(cfg, clips, audio, threads):
    import transcribe_cpp as tc
    model = tc.Model(str(cfg["path"]), backend="cpu")
    rows = {}
    with model.session(n_threads=threads) as sess:
        def open_stream():
            fam = cfg["fam"]()
            kw = {"family": fam} if fam is not None else {}
            try:
                return sess.stream(language="en", **kw)
            except tc.UnsupportedRequest:
                return sess.stream(language=None, **kw)
        with open_stream() as st:  # warm-up
            st.feed(np.zeros(RATE, np.float32)); st.finalize()
        n = RATE * FEED_MS // 1000
        for c in clips:
            x = audio[c.id]; dur = len(x) / RATE
            free, series, computes = 0.0, [], []
            last = ("", "", "")
            with open_stream() as st:
                i = 0
                while i < len(x):
                    j = min(i + n, len(x)); arrive = j / RATE
                    t0 = time.perf_counter(); st.feed(x[i:j]); tx = st.text(); cs = time.perf_counter() - t0
                    start = max(arrive, free); free = start + cs; computes.append(cs)
                    cur = (tx.full.strip(), tx.committed.strip(), tx.display.strip())
                    if cur != last:
                        series.append([round(free, 4), round(arrive, 4), cur[0], cur[1], cur[2]]); last = cur
                    i = j
                t0 = time.perf_counter(); st.finalize(); tx = st.text(); cs = time.perf_counter() - t0
                start = max(dur, free); free = start + cs; computes.append(cs)
                final = tx.full.strip()  # the model's own hypothesis; moonshine's UI "display" view drops words at the end
                series.append([round(free, 4), round(dur, 4), final, final, tx.display.strip()])
            rows[c.id] = dict(dur=dur, final=final, display_final=tx.display.strip(), final_emit=free, series=series, compute_s=float(sum(computes)), n_calls=len(computes), max_call_s=float(max(computes)))
    model.close()
    return rows


def replay_prefix(decode, step, clips, audio):
    rows = {}
    for c in clips:
        x = audio[c.id]; dur = len(x) / RATE
        free, tick, series, comp = 0.0, step, [], 0.0
        last = None; calls = 0; mx = 0.0
        while True:
            s = max(free, tick); alen = min(s, dur)
            if s >= dur:
                s = max(free, dur); alen = dur
            t0 = time.perf_counter(); text = decode(x[: int(alen * RATE)]).strip(); cs = time.perf_counter() - t0
            comp += cs; calls += 1; mx = max(mx, cs); free = s + cs
            if text != last:
                series.append([round(free, 4), round(alen, 4), text, ""]); last = text
            if alen >= dur: break
            tick = (int(s / step + 1e-9) + 1) * step
        rows[c.id] = dict(dur=dur, final=last, final_emit=free, series=series, compute_s=comp, n_calls=calls, max_call_s=mx)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("candidate")
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--max-s", type=float, default=20.0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="first N clips only (smoke test)")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    cfg = candidates()[a.candidate]
    clips, _ = load_subset(a.stride, a.max_s)
    if a.limit: clips = clips[: a.limit]
    audio = {c.id: read_audio(c) for c in clips}
    proc = psutil.Process()
    info = {"candidate": a.candidate, "threads": a.threads, "feed_ms": FEED_MS, "clips": len(clips), "audio_s": sum(len(v) for v in audio.values()) / RATE}
    try:
        if cfg["kind"] == "tc":
            import transcribe_cpp as tc
            info["runtime"] = f"transcribe_cpp {tc.__version__} native {tc.native_version()}"
            info["model_file"] = cfg["path"].name
            with open(cfg["path"], "rb") as h: info["model_sha256"] = hashlib.file_digest(h, "sha256").hexdigest()
            rows = replay_tc(cfg, clips, audio, a.threads)
        elif cfg["kind"] == "fw":
            from faster_whisper import WhisperModel
            path = str(sorted((Path.home() / ".cache/huggingface/hub/models--Systran--faster-whisper-base.en/snapshots").iterdir())[-1])
            info.update(runtime=f"faster-whisper {version('faster-whisper')} ctranslate2 {version('ctranslate2')} int8", model_file="Systran/faster-whisper-base.en@" + Path(path).name, step_s=cfg["step"])
            m = WhisperModel(path, device="cpu", compute_type="int8", cpu_threads=a.threads, local_files_only=True)
            kw = dict(language="en", beam_size=1, temperature=0.0, condition_on_previous_text=False, vad_filter=False)
            dec = lambda x: " ".join(s.text.strip() for s in m.transcribe(x, **kw)[0]) if len(x) > 1600 else ""
            dec(np.zeros(RATE, np.float32))
            rows = replay_prefix(dec, cfg["step"], clips, audio)
        else:
            import sherpa_onnx
            d = MODELS / "sherpa/sherpa-onnx-nemo-parakeet-unified-en-0.6b-int8-non-streaming"
            rec = sherpa_onnx.OfflineRecognizer.from_transducer(*(str(d / n) for n in ["encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx", "tokens.txt"]),
                                                               num_threads=a.threads, model_type="nemo_transducer", decoding_method="greedy_search", provider="cpu")
            info.update(runtime=f"sherpa-onnx {version('sherpa-onnx')} int8 offline", model_file=d.name, step_s=cfg["step"])
            def dec(x):
                if len(x) < 1600: return ""
                s = rec.create_stream(); s.accept_waveform(RATE, x); rec.decode_stream(s); return s.result.text
            dec(np.zeros(RATE, np.float32))
            rows = replay_prefix(dec, cfg["step"], clips, audio)
        info["status"] = "ok"; info["series_view"] = "full" if cfg["kind"] == "tc" and any(len(s_) == 5 for r_ in rows.values() for s_ in r_["series"][:1]) else "display_or_text"
    except Exception as e:
        import traceback; traceback.print_exc()
        rows = {}; info["status"] = f"FAILED {type(e).__name__}: {e}"
    mem = proc.memory_info()
    info["peak_rss_mb"] = round(getattr(mem, "peak_wset", mem.rss) / 2**20, 1)
    d = OUT / "series"; d.mkdir(parents=True, exist_ok=True)
    (d / f"{a.candidate}{a.tag}.json").write_text(json.dumps({"info": info, "rows": rows}, ensure_ascii=False), encoding="utf-8")
    tot = sum(r["compute_s"] for r in rows.values())
    print(a.candidate, info["status"], "RTF=%.3f" % (tot / info["audio_s"]) if rows else "", "peak_rss_mb", info["peak_rss_mb"], flush=True)


if __name__ == "__main__":
    main()
