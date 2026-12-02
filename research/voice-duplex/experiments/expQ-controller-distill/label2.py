"""Q2 data: label train blocks 1600..6399 with the same locked teacher and generator as Q1 (README "Q2").

Q1 cached blocks 0..1599 (32,000 episodes); together they give 128,000 train episodes. Dev is Q1's cache unchanged.
CUDA only through the lab queue.
"""
import json
import time

import torch

from label import write_shard
from q_data import AugMixtures, ep, lock_teacher, teacher_models
from q_paths import PRIVATE, RUN, receipt, save_json, sha

Q2 = PRIVATE / "q2"
FIRST, LAST = 1600, 6400


def main():
    out = Q2 / "cache"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "ready.json").is_file():
        return
    torch.set_num_threads(2)
    device = torch.device("cuda")
    q1 = json.loads((RUN / "cache" / "inputs.json").read_text())
    path, selection = lock_teacher()
    if selection["sha"] != q1["teacher"]["sha"]:
        raise RuntimeError("Teacher differs from Q1's; Q2 must extend the same corpus")
    enc, ctl = teacher_models(path, device)
    pools = ep.load_pools()
    mixes = AugMixtures(pools, "train")
    hashes, start = {}, time.monotonic()
    for i in range(FIRST, LAST):
        name = f"train-{i:04}.pt"
        if not (out / name).is_file():
            write_shard(out / name, mixes.block(i), enc, ctl, device)
        hashes[name] = sha(out / name)
        if i % 200 == 0:
            print("block", i, round(time.monotonic() - start), "s", flush=True)
    save_json(out / "ready.json", dict(**receipt(), teacher=selection, shards=hashes, blocks=[FIRST, LAST],
                                       train_episodes=20 * (LAST - FIRST), seconds=time.monotonic() - start))


if __name__ == "__main__":
    main()
