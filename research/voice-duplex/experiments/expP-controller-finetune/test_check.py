"""One-time check of the promoted expP arm on the sealed test contributor. Criteria are frozen in README.md.

Two stages, because the recognizers and the GPU live in different venvs:

  match  (audio/experiments/expM/venv, CPU)
         Transcribes each test clip in memory with the same Whisper base.en + Parakeet pair used for train/dev and
         applies expF's reading_matches.suggest(), so test floor-takes get the same Part 1-2 single-speaker filter
         as training. Only the matched clip IDs are written, to the ignored audio/experiments/expP/test-floor.json.
         No transcript is stored, and nothing is written to the shared asr-test.json.
  eval   (audio/experiments/expM/venv-cuda)
         480 fixed episodes (seed 777): the assistant channel and backchannels use the dev Phonon voices; every
         floor-take is a real test-contributor request. Scores frozen, head and full with train.py's scorer, writes
         aggregate counts to results.json under "<run>/test_contributor".

Usage: test_check.py match | test_check.py eval <run>
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402

OUT = C.PRIVATE / "test-floor.json"


def match():
    import wave
    from collections import Counter

    import numpy as np
    sys.path.insert(0, str(HERE.parent / "expF-recording-evaluation"))
    import bench_corpus as B
    import reading_matches as R

    parakeet = Path.home() / "moneo-voice-tests/models/sherpa/sherpa-onnx-nemo-parakeet-unified-en-0.6b-int8-non-streaming"
    whisper = Path.home() / ".cache/huggingface/hub/models--Systran--faster-whisper-base.en/snapshots" / B.WHISPER_REV
    runs = B.decoders(whisper if whisper.exists() else None, parakeet, 4)
    prompts = R.load_prompts(R.SCRIPT.read_text(encoding="utf-8"))
    prompt_tokens = {k: R.tokens(t) for k, t in prompts.items()}
    ids, parts, n = [], Counter(), 0
    for sid, wav, a, b in C.human_segments("test"):
        n += 1
        with wave.open(str(wav), "rb") as w:
            w.setpos(a)
            x = np.frombuffer(w.readframes(b - a), "<i2").astype(np.float32) / 32768
        m = R.suggest({name: runs[name][1](x) for name in ("plain", "parakeet")}, prompts, prompt_tokens)
        parts[m["prompt_id"][0] if m else "unmatched"] += 1
        if m and m["prompt_id"][0] in "PC":
            ids.append(sid)
    OUT.write_text(json.dumps(dict(ids=ids, clips=n, by_part=dict(parts)), indent=2))
    print(dict(clips=n, by_part=dict(parts), floor_takes=len(ids)))


def evaluate(run):
    import numpy as np
    import torch
    import train as T

    sel = json.loads(OUT.read_text())
    keep = set(sel["ids"])
    pools = T.load_pools()
    import wave
    clips = []
    for sid, wav, a, b in C.human_segments("test"):
        if sid in keep:
            with wave.open(str(wav), "rb") as w:
                w.setpos(a)
                clips.append(T.trim(np.frombuffer(w.readframes(b - a), "<i2").astype(np.float32) / 32768))
    pools[("test", "human")] = clips
    for role in ("assistant", "backchannel", "floor"):
        pools[("test", role)] = pools[("dev", role)]
    rng = np.random.default_rng(777)
    kinds = ["floor", "backchannel", "none"]
    episodes = [T.episode(rng, pools, "test", kinds[i % 3], human_p=1.0) for i in range(480)]

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    enc = T.load_student(C.RIGHTNOW / "checkpoints" / "encoder.safetensors", dev).requires_grad_(False)
    results_path = HERE / "results.json"
    results = json.loads(results_path.read_text())
    entry = results.setdefault(run, {}).setdefault("test_contributor", {})
    entry.update(clips=sel["clips"], by_part=sel["by_part"], floor_clips=len(clips), episodes=len(episodes), seed=777,
                 code={f: C.sha(HERE / f) for f in ("common.py", "train.py", "test_check.py")}, git=C.git_rev(),
                 device=str(dev))
    for arm in ("frozen", "head", "full"):
        ctl = T.load_controller(C.RIGHTNOW / "checkpoints" / "controller.safetensors", dev)
        best = C.PRIVATE / "runs" / run / arm / "best.pt"
        if best.exists():
            ctl.load_state_dict(torch.load(best, map_location=dev, weights_only=True))
        entry[arm] = T.evaluate(enc, ctl, episodes, dev)
        print(arm, entry[arm]["thr0.5"], flush=True)
    f, h = entry["frozen"]["thr0.5"], entry["head"]["thr0.5"]
    entry["head_confirmed"] = bool(h["floor_caught_700ms"] >= 0.9 * f["floor_caught_700ms"]
                                   and h["floor_stopped_before_onset"] <= f["floor_stopped_before_onset"]
                                   and h["none_false_stops"] <= f["none_false_stops"]
                                   and h["backchannel_stopped_before_onset"] <= f["backchannel_stopped_before_onset"])
    results_path.write_text(json.dumps(results, indent=2))
    print("head_confirmed", entry["head_confirmed"])


if __name__ == "__main__":
    match() if sys.argv[1] == "match" else evaluate(sys.argv[2])
