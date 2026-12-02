"""expP-compatible dev and deterministic train-only paired mixtures."""
import hashlib
import json
import sys

import numpy as np
import torch

from q_paths import DATA, HEAD, HEAD_RUN, NASAL, P, PAIRS, RIGHTNOW, sha

sys.path.insert(0, str(P))
import train as ep

KINDS = ("floor", "backchannel", "none")
KEY = "rightnow_stop_thr0.5_persist1"
RUNS = {"20261201-run2": ("full-mix", "full-mixw"), "20261201-run3": ("head-r3", "full-r3")}


def objective(s):
    return s["backchannel_talked_through"] + s["floor_caught_700ms"] - 2 * (
        s["none_false_stops"] + s["floor_stopped_before_onset"] + s["backchannel_stopped_before_onset"])


def qualified(s):
    return (s["floor_caught_700ms"] >= 150 and s["backchannel_talked_through"] >= 60
            and s["catch_ms_median"] is not None and s["catch_ms_median"] <= 246
            and s["floor_stopped_before_onset"] <= 1 and s["backchannel_stopped_before_onset"] <= 2
            and s["none_false_stops"] <= 6)


def lock_teacher():
    results = json.loads((P / "results.json").read_text())
    baseline = objective(results[HEAD_RUN]["head"]["dev"]["dev"]["thr0.5"])
    ranked = [(-baseline, HEAD_RUN, "head", HEAD)]
    decisions = []
    for run, arms in RUNS.items():
        for arm in arms:
            item = results.get(run, {}).get(arm, {})
            path = DATA / "runs" / run / arm / "best.pt"
            cells = {key: v[KEY] for key, v in item.get("sapi_probe", {}).items()}
            if set(cells) != set(results[HEAD_RUN]["head"]["sapi_probe"]) or not path.is_file():
                decisions.append(dict(run=run, arm=arm, status="incomplete"))
                continue
            clean = cells["no-echo|user0dB"]
            safe = all(s["echo_only_false_stops"] == s["floor_stopped_before_user_spoke"] ==
                       s["backchannel_stopped_before_user_spoke"] == 0 for s in cells.values())
            score = objective(item["dev"]["dev"]["thr0.5"])
            passed = safe and clean["floor_caught"] >= 41 and clean["backchannel_talked_through"] >= 30
            if passed and score > baseline:
                ranked.append((-score, run, arm, path))
            decisions.append(dict(run=run, arm=arm, sapi_pass=passed, objective=score))
    _, run, arm, path = min(ranked)
    return path, dict(run=run, arm=arm, sha=sha(path), incumbent_objective=baseline, candidates=decisions)


def teacher_models(path, device):
    enc = ep.load_student(RIGHTNOW / "checkpoints" / "encoder.safetensors", device)
    ctl = ep.load_controller(RIGHTNOW / "checkpoints" / "controller.safetensors", device)
    ctl.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return enc.eval(), ctl.eval()


def dev_episodes(pools, n=480):
    old = ep.MIX.copy()
    ep.MIX.update(real_echo_p=0., low_echo_p=0.)
    rng = np.random.default_rng(12345)
    try:
        for i in range(n):
            yield ep.episode(rng, pools, "dev", KINDS[i % 3])
    finally:
        ep.MIX.update(old)


class Mixtures:
    def __init__(self, base, split):
        self.split = split
        self.base = dict(base)
        # add_extra mutates lists. Keep fixed dev and baseline BC population intact.
        self.base[split, "backchannel"] = list(base[split, "backchannel"])
        extra = {}
        ep.add_extra(extra, [NASAL], PAIRS)
        self.base[split, "echo_pairs"] = extra[split, "echo_pairs"]
        self.nasal = {**self.base, (split, "backchannel"): extra[split, "backchannel"]}
        # Replay every floor draw with identical RNG consumption (including saturation)
        # but zero-amplitude speech of the same length.
        self.silent = self.base.copy()
        for kind in ("floor", "human"):
            self.silent[split, kind] = [np.broadcast_to(np.float32(0.), x.shape) for x in base[split, kind]]

    def one(self, seed, kind, nasal=False):
        ep.MIX.update(low_echo_p=0.4, real_echo_p=0.25)
        pools = self.silent if kind == "none" else self.nasal if nasal else self.base
        x, own, y, meta = ep.episode(np.random.default_rng(seed), pools, self.split,
                                     "floor" if kind == "none" else kind)
        if isinstance(meta["echo_db"], float) and np.random.default_rng(seed + 5000000).random() < .25:
            # Mic is unchanged. Earlier actual playback gives 170–260 ms effective echo delay.
            own = np.pad(own[2560:], (0, 2560))
        if kind == "none":
            y.fill(ep.WAIT)
            meta.update(kind="none", onset=None, end=None, source=None)
        return x, own, y, meta, (y == ep.BACKCHANNEL) & nasal

    def block(self, index):
        start = 100000 + 20 * index
        return ([self.one(start + i, "floor") for i in range(7)] +
                [self.one(start + i, "none") for i in range(7)] +
                [self.one(start + 14 + i, "backchannel", nasal=i < 3) for i in range(6)])


def pool_digest(pools):
    digests = {}
    for (split, role), waves in pools.items():
        digest = hashlib.sha256()
        for wave in waves:
            digest.update(len(wave).to_bytes(8, "little"))
            digest.update(wave.tobytes())
        digests[f"{split}/{role}"] = digest.hexdigest()
    return digests


class AugMixtures(Mixtures):
    """Q2: every train voice clip (assistant, floor-take, real request, backchannel incl. nasal) also appears at four
    speed/pitch factors, 0.88-1.12 (Kaldi-style speed perturbation by resampling), so the student hears 5x the
    apparent speakers. The teacher labels the perturbed audio, so labels stay consistent. Recorded echo pairs and the
    dev set are untouched."""

    FACTORS = ((25, 22), (50, 47), (47, 50), (22, 25))  # up/down: 0.88x, 0.94x, 1.06x, 1.12x speed

    def __init__(self, base, split):
        super().__init__(base, split)
        from scipy.signal import resample_poly

        def widen(clips):
            out = list(clips)
            for up, down in self.FACTORS:
                out += [resample_poly(x, up, down).astype(np.float32) for x in clips]
            return out

        for role in ("assistant", "floor", "human", "backchannel"):
            self.base[split, role] = widen(self.base[split, role])
        for role in ("assistant", "floor", "human"):
            self.nasal[split, role] = self.base[split, role]
        self.nasal[split, "backchannel"] = widen(self.nasal[split, "backchannel"])
        self.silent = self.base.copy()
        for kind in ("floor", "human"):
            self.silent[split, kind] = [np.broadcast_to(np.float32(0.), x.shape) for x in self.base[split, kind]]
