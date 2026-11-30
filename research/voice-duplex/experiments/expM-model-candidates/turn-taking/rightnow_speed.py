"""Streaming cost of the RightNow Duplex v0 encoder + controller on the laptop: CPU and GPU, 1-4 frames per step.

Wall time per step() call as the server runs it (both channels, encoder then controller), after warm-up,
on 30 s of SAPI audio from the expF fixture cache (channel 1 silence). Real time needs wall time per step below
80 ms x frames per step. GPU timings synchronize before reading the clock.
"""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

REPO = common.PRIVATE / "hf" / "RightNowAI-duplex-v0"
sys.path.insert(0, str(REPO))
import torch  # noqa: E402
from controller.encoder.student import load_student  # noqa: E402
from controller.model.model import load_controller  # noqa: E402
from duplex.spec import FRAME  # noqa: E402


@torch.inference_mode()
def measure(device, frames_per_step, dtype, audio, warm=20):
    dev = torch.device(device)
    enc = load_student(REPO / "checkpoints" / "encoder.safetensors", dev)
    ctl = load_controller(REPO / "checkpoints" / "controller.safetensors", dev)
    es, cs = enc.init_state(2, dev), ctl.init_state()
    chunk = FRAME * frames_per_step
    times = []
    sync = torch.cuda.synchronize if dev.type == "cuda" else (lambda: None)
    for k, i in enumerate(range(0, len(audio) - chunk + 1, chunk)):
        wav = torch.from_numpy(np.stack([audio[i:i + chunk], np.zeros(chunk, np.float32)])).to(dev)
        sync()
        t0 = time.perf_counter()
        with torch.autocast(dev.type, dtype=dtype, enabled=dtype is not None):
            feats, es = enc.step(wav, es)
            logits, cs = ctl.step(feats[0:1], feats[1:2], cs)
        torch.softmax(logits[0, -1].float(), -1).cpu()
        sync()
        if k >= warm // frames_per_step:
            times.append(1e3 * (time.perf_counter() - t0))
    budget = 80 * frames_per_step
    med, p95 = statistics.median(times), sorted(times)[int(0.95 * (len(times) - 1))]
    out = dict(device=device, dtype=str(dtype).replace("torch.", "") if dtype else "float32", frames_per_step=frames_per_step,
               steps=len(times), wall_ms_median=round(med, 1), wall_ms_p95=round(p95, 1), budget_ms=budget,
               real_time_factor_median=round(med / budget, 3))
    if dev.type == "cuda":
        out["peak_gpu_mb"] = round(torch.cuda.max_memory_allocated() / 2**20)
    print(out, flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    pieces = np.load(common.PRIVATE / "timelines.npz")
    audio = np.concatenate([pieces[k] for k in sorted(pieces.files)]).astype(np.float32) / 32768
    audio = audio[:30 * common.RATE]
    rows = [measure("cpu", f, None, audio) for f in (1, 2, 4)]
    if torch.cuda.is_available():
        for dt in (None, torch.float16):
            rows += [measure("cuda", f, dt, audio) for f in (1, 2, 4)]
    out = dict(torch=torch.__version__, cuda=torch.version.cuda,
               gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, cpu_threads=args.threads,
               note="wall time per step(), both channels, after warm-up; 30 s of SAPI speech",
               rows=rows, command="rightnow_speed.py --threads 4 (expM venv for CPU, venv-cuda for GPU)")
    common.merge_results(f"rightnow_speed_{'cuda' if torch.cuda.is_available() else 'cpu'}", out)


if __name__ == "__main__":
    main()
