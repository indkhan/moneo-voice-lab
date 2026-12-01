"""Run the frozen SAPI probe only for the dev-locked export, in expM's CPU environment."""
import json
import sys

import numpy as np
import torch

from q_model import correlations, load_export
from q_paths import HERE, RUN, receipt, save_json, sha


class StudentProbabilities:
    def __init__(self, path):
        self.model = load_export(path)

    @torch.inference_mode()
    def probs(self, caller, own):
        samples = np.stack((caller, own))
        samples = np.pad(samples, ((0, 0), (0, -len(caller) % 1280)))
        mel = self.model.mel(torch.from_numpy(samples))[0].reshape(1, 2, -1, 128)
        return self.model(mel, correlations(mel)[0])[0].softmax(-1).numpy()


if __name__ == "__main__":
    # expM/rightnow and expP/train each import a different module named "common".
    # Run the two scorers in separate processes.
    sys.path.insert(0, str(HERE.parent / "expM-model-candidates" / "turn-taking"))
    import rightnow

    torch.set_num_threads(2)
    lock = json.loads((RUN / "lock.json").read_text())
    path = RUN / "fit" / (lock["arm"] + ".pt")
    if sha(path) != lock["sha"]:
        raise RuntimeError("Locked export changed")
    result = rightnow.overlap(StudentProbabilities(path))
    save_json(RUN / "sapi.json", dict(**receipt(), lock=lock, probe=result))
