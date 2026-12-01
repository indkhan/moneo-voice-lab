"""Check offline vs live/backlog chunks, finite outputs and bounded storage over ten minutes."""
import argparse
import time

import numpy as np
import torch

from q_model import correlations, load_export
from q_paths import PRIVATE, RUN, save_json


def storage_bytes(tree):
    if torch.is_tensor(tree):
        return tree.untyped_storage().nbytes()
    if isinstance(tree, dict):
        tree = tree.values()
    if isinstance(tree, (int, type(None))):
        return 0
    return sum(storage_bytes(x) for x in tree)


@torch.inference_mode()
def verify(path, long=False):
    model = load_export(path)
    torch.manual_seed(9)
    wav = torch.randn(1, 2, 1280 * 80) * .04
    mel = model.mel(wav.flatten(0, 1))[0].reshape(1, 2, -1, 128)
    expected = model(mel, correlations(mel)[0]).softmax(-1)
    differences = {}
    for chunk in (1, 4, 8):
        state, rows = None, []
        for x in wav.split(1280 * chunk, dim=-1):
            logits, state = model.step(x, state)
            rows.append(logits.softmax(-1))
        differences[chunk] = (torch.cat(rows, 1) - expected).abs().max().item()
    if not all(d <= 1e-4 for d in differences.values()):
        raise RuntimeError(f"Export parity failed: {differences}")
    result = dict(probability_max_error=differences)
    if long:
        state, sizes, times = None, [], []
        for i in range(7500):
            x = wav[..., (i % 80) * 1280: (i % 80 + 1) * 1280]
            start = time.perf_counter()
            logits, state = model.step(x, state)
            times.append(1000 * (time.perf_counter() - start))
            if i >= 80 and i % 100 == 0:
                sizes.append(storage_bytes(state))
            if not logits.isfinite().all():
                raise RuntimeError("Nonfinite streaming prediction")
        if min(sizes) != max(sizes):
            raise RuntimeError("Streaming state storage grew")
        result.update(audio_seconds=600, state_bytes=max(sizes), unpaced_step_p95_ms=float(np.percentile(times, 95)))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--long", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    base = PRIVATE / "smoke" if args.smoke else RUN
    checks = {p.stem: verify(p, args.long) for p in (base / "fit").glob("*.pt") if p.name != "restart.pt"}
    if not checks:
        raise RuntimeError("No exports")
    save_json(base / "parity.json", checks)
    print("verified", len(checks), "exports; largest probability difference",
          max(max(c["probability_max_error"].values()) for c in checks.values()))
