"""Score the fixed 300 dev-source echo/floor pairs, plus a mismatched-reference diagnostic."""
import json

import numpy as np
import torch

from q_data import Mixtures, ep, teacher_models
from q_model import correlations, load_export
from q_paths import HEAD, RUN, receipt, save_json, sha


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    lock = json.loads((RUN / "lock.json").read_text())
    path = RUN / "fit" / (lock["arm"] + ".pt")
    if sha(path) != lock["sha"]:
        raise RuntimeError("Locked export changed")
    model = load_export(path)
    enc, ctl = teacher_models(HEAD, "cpu")
    mixes = Mixtures(ep.load_pools(), "dev")
    rows = {k: [] for k in ("head", "student", "student_shuffled")}
    seed = 900000
    for _ in range(0, 300, 4):
        pairs = []
        while len(pairs) < 4:
            floor = mixes.one(seed, "floor")
            onset = floor[3]["onset"]
            active_own = floor[1][onset:onset + 1280]
            if floor[3]["echo_db"] is not None and np.mean(active_own ** 2) >= 1e-6:
                pairs.append({"floor": floor, "none": mixes.one(seed, "none")})
            seed += 1
        for kind in ("floor", "none"):
            batch = [pair[kind] for pair in pairs]
            wav = torch.from_numpy(np.stack([np.stack(r[:2]) for r in batch]))
            f = enc(wav.flatten(0, 1)).reshape(4, 2, ep.NF * 2, -1)
            p = ctl(f[:, 0], f[:, 1]).softmax(-1).numpy()
            rows["head"].extend(zip([r[3] for r in batch], p))
            m = model.mel(wav.flatten(0, 1))[0].reshape(4, 2, -1, 128)
            for name in ("student", "student_shuffled"):
                if name == "student_shuffled":
                    m = torch.stack((m[:, 0], m[:, 1].roll(1, dims=0)), dim=1)
                p = model(m, correlations(m)[0]).softmax(-1).numpy()
                rows[name].extend(zip([r[3] for r in batch], p))
    save_json(RUN / "challenge.json", dict(**receipt(), lock=lock, scores={k: ep.score(v, .5) for k, v in rows.items()}))


if __name__ == "__main__":
    main()
