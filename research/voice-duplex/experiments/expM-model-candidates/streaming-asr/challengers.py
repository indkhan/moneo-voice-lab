"""Run challengers on expM's frozen train/dev subset. Outputs stay under audio/."""
import argparse
import hashlib
import json
import time
from importlib.metadata import version

import numpy as np
import psutil

from pathlib import Path

from common import MODELS, OUT, RATE, load_subset, read_audio
from stream_sim import replay_prefix


def replay_earlybird(model, clips, audio):
    rows = {}
    chunk_size = RATE * 80 // 1000
    for clip in clips:
        samples = audio[clip.id]
        duration = len(samples) / RATE
        stream = model.stream(guess=0)
        series = []
        costs = []
        free = 0.0
        for offset in range(0, len(samples), chunk_size):
            chunk = samples[offset:offset + chunk_size]
            arrival = (offset + len(chunk)) / RATE
            start = time.perf_counter()
            updates = stream.feed(chunk)
            cost = time.perf_counter() - start
            free = max(free, arrival) + cost
            costs.append(cost)
            series.extend([free, arrival, update.text, ""] for update in updates)
        start = time.perf_counter()
        final = stream.finish().text
        cost = time.perf_counter() - start
        free = max(free, duration) + cost
        costs.append(cost)
        series.append([free, duration, final, ""])
        rows[clip.id] = dict(dur=duration, final=final, final_emit=free, series=series,
                             compute_s=sum(costs), n_calls=len(costs), max_call_s=max(costs))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate")
    parser.add_argument("model", type=Path)
    parser.add_argument("--step", type=float, default=1.0)
    args = parser.parse_args()
    clips, manifest_sha256 = load_subset(3, 20.0)
    reference = json.loads((OUT / "refs.json").read_text(encoding="utf-8"))
    if (reference["meta"]["manifest_sha256"] != manifest_sha256
            or set(reference["clips"]) != {clip.id for clip in clips}):
        parser.error("The frozen subset differs from the expM references.")
    audio = {clip.id: read_audio(clip) for clip in clips}
    info = {"status": "ok", "threads": 4, "manifest_sha256": manifest_sha256}
    if args.candidate == "earlybird":
        from earlybird import Earlybird

        model = Earlybird.from_pretrained(str(args.model), threads=4)
        model.updates(np.zeros(RATE, np.float32), guess=0)
        rows = replay_earlybird(model, clips, audio)
        info.update(runtime=f"torch {version('torch')}, transformers {version('transformers')}",
                    model_file=args.model.name, guess=0)
    elif args.candidate == "phonon_endpoint":
        from fermion import load_speech

        model = load_speech(str(args.model))

        def decode(samples):
            return model.transcribe_array(samples)[0].strip()

        decode(np.zeros(RATE, np.float32))
        rows = replay_prefix(decode, args.step, clips, audio)
        info.update(runtime=f"fermion-research {version('fermion-research')}",
                    model_file=str(args.model), step_s=args.step)
    elif args.candidate == "rumble_endpoint":
        import torch
        from transformers import AutoModelForMultimodalLM, AutoProcessor

        torch.set_num_threads(4)
        processor = AutoProcessor.from_pretrained(args.model)
        model = AutoModelForMultimodalLM.from_pretrained(args.model).eval()

        @torch.inference_mode()
        def decode(samples):
            inputs = processor.apply_transcription_request(audio=samples, language="English")
            output = model.generate(**inputs.to(dtype=model.dtype), max_new_tokens=256)
            tokens = output[:, inputs["input_ids"].shape[-1]:]
            return processor.decode(tokens, return_format="transcription_only")[0].strip()

        decode(np.zeros(RATE, np.float32))
        rows = replay_prefix(decode, args.step, clips, audio)
        info.update(runtime=f"transformers {version('transformers')}, torch {version('torch')}",
                    model_file=args.model.name, step_s=args.step)
    elif args.candidate == "redux_endpoint":
        from tempfile import TemporaryDirectory

        import moondream
        import soundfile

        with moondream.photon(args.model.as_posix(), device="cpu") as model:
            with TemporaryDirectory(dir=OUT) as directory:
                wave = Path(directory) / "clip.wav"

                def decode(samples):
                    soundfile.write(wave, samples, RATE)
                    return model.transcribe(audio=str(wave))["text"].strip()

                decode(np.zeros(RATE, np.float32))
                rows = replay_prefix(decode, args.step, clips, audio)
        info.update(runtime=f"moondream {version('moondream')}",
                    model_file=args.model.as_posix(), step_s=args.step)
    elif args.candidate in ("transcribepsy_endpoint", "speedasr_endpoint"):
        import sherpa_onnx

        if args.candidate == "transcribepsy_endpoint":
            files = ("encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx")
            model_type = "nemo_transducer"
        else:
            files = tuple(f"{part}-epoch-99-avg-1.onnx" for part in ("encoder", "decoder", "joiner"))
            model_type = ""
        model = sherpa_onnx.OfflineRecognizer.from_transducer(
            *(str(args.model / name) for name in (*files, "tokens.txt")),
            num_threads=4, model_type=model_type, provider="cpu",
            decoding_method="greedy_search",
        )

        def decode(samples):
            stream = model.create_stream()
            stream.accept_waveform(RATE, samples)
            model.decode_stream(stream)
            return stream.result.text.strip()

        decode(np.zeros(RATE, np.float32))
        rows = replay_prefix(decode, args.step, clips, audio)
        info.update(runtime=f"sherpa-onnx {version('sherpa-onnx')}",
                    model_file=args.model.name, step_s=args.step)
    else:
        import transcribe_cpp as tc

        path = MODELS / args.model
        model = tc.Model(str(path), backend="cpu")
        with model.session(n_threads=4) as session:
            def decode(samples):
                try:
                    return session.run(samples, language="en").text.strip()
                except (tc.UnsupportedRequest, tc.InvalidArgument, tc.NotImplementedByModel):
                    return session.run(samples, language=None).text.strip()

            decode(np.zeros(RATE, np.float32))
            rows = replay_prefix(decode, args.step, clips, audio)
        model.close()
        with path.open("rb") as handle:
            fingerprint = hashlib.file_digest(handle, "sha256").hexdigest()
        info.update(runtime=f"transcribe.cpp {version('transcribe-cpp')}", model_file=path.name,
                    model_sha256=fingerprint, step_s=args.step)
    mem = psutil.Process().memory_info()
    info["peak_rss_mb"] = round(getattr(mem, "peak_wset", mem.rss) / 2**20, 1)
    (OUT / "series" / f"{args.candidate}.json").write_text(
        json.dumps({"info": info, "rows": rows}, ensure_ascii=False), encoding="utf-8")
    print(args.candidate, "completed", len(rows), "clips", flush=True)


if __name__ == "__main__":
    main()
