"""Q3 data (README "Q3"): 64,000 call-shaped train episodes (q_calls.CallMixtures, blocks 0..3199) and the fixed
480-episode call-shaped dev set, labelled by the same locked teacher as Q1/Q2. CUDA only through the lab queue."""
import json
import time
from itertools import islice

import torch

from label import write_shard
from q_calls import CallMixtures, dev_calls
from q_data import ep, lock_teacher, teacher_models
from q_paths import PRIVATE, RUN, receipt, save_json, sha

Q3 = PRIVATE / "q3"
BLOCKS = 3200


def main():
    out = Q3 / "cache"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "ready.json").is_file():
        return
    torch.set_num_threads(2)
    device = torch.device("cuda")
    path, selection = lock_teacher()
    if selection["sha"] != json.loads((RUN / "cache" / "inputs.json").read_text())["teacher"]["sha"]:
        raise RuntimeError("Teacher differs from Q1's")
    enc, ctl = teacher_models(path, device)
    pools = ep.load_pools()
    hashes, start = {}, time.monotonic()
    dev = iter(dev_calls(pools))
    for i, batch in enumerate(iter(lambda: list(islice(dev, 20)), [])):
        name = f"devcall-{i:04}.pt"
        write_shard(out / name, batch, enc, ctl, device)
        hashes[name] = sha(out / name)
    mixes = CallMixtures(pools, "train")
    for i in range(BLOCKS):
        name = f"train-{i:04}.pt"
        if not (out / name).is_file():
            write_shard(out / name, mixes.block(i), enc, ctl, device)
        hashes[name] = sha(out / name)
        if i % 400 == 0:
            print("block", i, round(time.monotonic() - start), "s", flush=True)
    save_json(out / "ready.json", dict(**receipt(), teacher=selection, shards=hashes, train_episodes=20 * BLOCKS,
                                       dev_call_episodes=480, seconds=time.monotonic() - start))


if __name__ == "__main__":
    main()
