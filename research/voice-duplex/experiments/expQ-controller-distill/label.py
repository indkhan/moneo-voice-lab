"""Generate the private Q1 corpus. CUDA invocation belongs exclusively to the lab queue."""
import argparse
import time
from itertools import islice

import numpy as np
import torch

from q_data import Mixtures, dev_episodes, ep, lock_teacher, pool_digest, teacher_models
from q_paths import DATA, NASAL, PAIRS, PRIVATE, RIGHTNOW, RUN, receipt, save_json, sha


def write_shard(path, rows, enc, ctl, device):
    parts = []
    with torch.inference_mode():
        for i in range(0, len(rows), 4):
            chunk = rows[i:i + 4]
            wav = torch.from_numpy(np.stack([np.stack(r[:2]) for r in chunk])).to(device)
            mel = enc.mel(wav.flatten(0, 1))[0].reshape(len(chunk), 2, -1, 128)
            item = dict(mel=(mel.half() if ctl is not None else mel).cpu(),
                        labels=torch.from_numpy(np.stack([r[2] for r in chunk])).short())
            if ctl is not None:
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    f = enc(wav.flatten(0, 1)).reshape(len(chunk), 2, ep.NF * 2, -1)
                    logits = ctl(f[:, 0], f[:, 1])
                item.update(logits=logits.float().cpu(), nasal=torch.from_numpy(np.stack([r[4] for r in chunk])))
            parts.append(item)
    shard = {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
    shard["meta"] = [dict(kind=str(r[3]["kind"]), source=r[3]["source"], echo=r[3]["echo_db"],
                          onset=r[3]["onset"], end=r[3]["end"]) for r in rows]
    tmp = path.with_suffix(".tmp")
    torch.save(shard, tmp)
    tmp.replace(path)
    return sha(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="CPU only, one full block, six dev items")
    args = parser.parse_args()
    torch.set_num_threads(2)
    device = torch.device("cpu" if args.smoke else "cuda")
    out = (PRIVATE / "smoke" if args.smoke else RUN) / "cache"
    out.mkdir(parents=True, exist_ok=True)
    ready = out / "ready.json"
    if ready.is_file():
        return
    info = receipt()
    pools = ep.load_pools()
    path, selection = lock_teacher()
    info.update(teacher=selection, pools=pool_digest(pools), data={p.name: sha(p) for p in
                (NASAL, PAIRS, DATA / "tts.npz", RIGHTNOW / "checkpoints" / "encoder.safetensors")},
                gpu=None if args.smoke else torch.cuda.get_device_name(device))
    save_json(out / "inputs.json", info)
    enc, ctl = teacher_models(path, device)
    torch.save(enc.mel.fb.cpu(), out / "filterbank.pt")
    dev = dev_episodes(pools, 6 if args.smoke else 480)
    hashes = {}
    for i, batch in enumerate(iter(lambda: list(islice(dev, 20)), [])):
        name = f"dev-{i:04}.pt"
        hashes[name] = write_shard(out / name, batch, enc, None, device)
    mixes = Mixtures(pools, "train")
    start = time.monotonic()
    target = 1 if args.smoke else 1600
    i = 0
    while i < target:
        name = f"train-{i:04}.pt"
        hashes[name] = write_shard(out / name, mixes.block(i), enc, ctl, device)
        i += 1
        elapsed = time.monotonic() - start
        if i == 13:
            target = min(1600, max(13, int(0.95 * 7200 * 13 / elapsed)))
            info.update(pilot_episodes=260, pilot_seconds=elapsed, target_episodes=20 * target)
        if i % 25 == 0:
            print("labelled", i * 20, "episodes", round(elapsed), "seconds", flush=True)
        if elapsed >= 7200:
            break
    save_json(ready, dict(**info, shards=hashes, train_episodes=20 * i, seconds=time.monotonic() - start,
                          filterbank=sha(out / "filterbank.pt")))


if __name__ == "__main__":
    main()
