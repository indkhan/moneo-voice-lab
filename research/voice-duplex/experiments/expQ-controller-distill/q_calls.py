"""Q3 (README "Q3"): call-shaped two-channel episodes. The live call showed the Q2 student loses STOP when the caller's
own request is still in its context window (LOG 46), and training never had more than one caller event per reply.

Episode (12 s, two 16 kHz channels, same echo/noise/saturation model as expP):
  - 70%: the caller's request first (a real or synthetic floor-take clip, own channel silent), then a 0.25-0.9 s gap,
    then the assistant reply. 30%: the reply starts at 0.3-1.5 s as in expP.
  - Over the reply, one of: floor-take; backchannel; nothing; backchannel then floor-take; two backchannels.
Labels: the caller-request region is ignored (-100; context only). Elsewhere expP's rules: STOP for 6 frames after a
floor-take onset then ignored; BACKCHANNEL to each backchannel's end; onset frames ignored; WAIT otherwise.
meta for expP's scorer: kind "floor" if the reply contains a floor-take (onset = floor onset, so any stop on a
preceding backchannel counts as an early stop), "backchannel" if only backchannels, else "none".
"""
import numpy as np
from scipy.signal import fftconvolve

from q_data import AugMixtures, ep

C = ep.C
T = ep.NF * ep.FRAME
SEQUENCES = (("floor",), ("backchannel",), (), ("backchannel", "floor"), ("backchannel", "backchannel"))
SEQ_P = (0.25, 0.2, 0.2, 0.25, 0.1)


def _clip(rng, pools, split, kind, nasal_pool):
    if kind == "floor":
        src = pools[split, "human"] if pools.get((split, "human")) and rng.random() < 0.5 else pools[split, "floor"]
        u = src[rng.integers(len(src))]
        return (u[:int(rng.uniform(0.8, 3.0) * C.RATE)] if src is pools.get((split, "human")) else u), False
    use_nasal = nasal_pool is not None and rng.random() < 0.5
    src = nasal_pool if use_nasal else pools[split, "backchannel"]
    return src[rng.integers(len(src))], use_nasal


def episode(rng, pools, split, nasal_pool=None, prior_p=0.7, seq=None):
    own = np.zeros(T, np.float32)
    mic = np.zeros(T, np.float32)
    labels = np.full(ep.NF, ep.WAIT, np.int64)
    nasal = np.zeros(ep.NF, bool)
    t = int(rng.uniform(0.3, 1.5) * C.RATE)
    if rng.random() < prior_p:  # the caller's request, then the reply
        q, _ = _clip(rng, pools, split, "floor", None)
        q = ep.rms_to(q, rng.uniform(-32, -16))
        q0 = int(rng.uniform(0.1, 0.5) * C.RATE)
        q1 = min(T, q0 + len(q))
        mic[q0:q1] += q[:q1 - q0]
        labels[: -(-q1 // ep.FRAME) + 1] = -100
        t = min(q1 + int(rng.uniform(0.25, 0.9) * C.RATE), T - 4 * C.RATE)
    own_start = t
    answers = pools[split, "assistant"]
    while t < T:
        a = ep.rms_to(answers[rng.integers(len(answers))], rng.uniform(-24, -16))
        own[t:t + len(a)] = a[:T - t]
        t += len(a) + int(rng.uniform(0.15, 0.5) * C.RATE)
    echo_db = None
    pairs = pools.get((split, "echo_pairs"))
    if pairs and rng.random() < 0.25:
        po, pm = pairs[rng.integers(len(pairs))]
        n = min(T - own_start, len(po))
        g = 10 ** (rng.uniform(-24, -16) / 20) / (np.sqrt(np.mean(po ** 2)) + 1e-9)
        own[:] = 0
        own[own_start:own_start + n] = po[:n] * g
        mic[own_start:own_start + n] += pm[:n] * g * 10 ** (rng.uniform(-10, 10) / 20)
        echo_db = "real"
    elif rng.random() > 0.25:
        echo_db = float(rng.uniform(-50, -35) if rng.random() < 0.4 else rng.uniform(-45, -12))
        d = int(rng.uniform(0.01, 0.1) * C.RATE)
        e = fftconvolve(own, ep.room(rng))[:T].astype(np.float32) * 10 ** (echo_db / 20)
        mic[d:] += e[:T - d]
    mic += rng.standard_normal(T).astype(np.float32) * 10 ** (rng.uniform(-70, -48) / 20)
    seq = SEQUENCES[rng.choice(len(SEQUENCES), p=SEQ_P)] if seq is None else seq
    cursor = own_start + int(rng.uniform(1.0, 2.5) * C.RATE)
    meta = dict(kind="none", echo_db=echo_db, onset=None, end=None, source=None)
    for kind in seq:
        u, is_nasal = _clip(rng, pools, split, kind, nasal_pool)
        u = ep.rms_to(u, rng.uniform(-32, -16))
        if cursor + len(u) > T - int(0.6 * C.RATE):
            break
        onset, end = cursor, cursor + len(u)
        mic[onset:end] += u
        f0, f1 = onset // ep.FRAME, -(-end // ep.FRAME)
        labels[f0] = -100
        if kind == "floor":
            labels[f0 + 1:f0 + 1 + ep.STOP_FRAMES] = ep.STOP
            labels[f0 + 1 + ep.STOP_FRAMES:] = -100
            meta.update(kind="floor", onset=onset, end=end, source="call")
            break
        labels[f0 + 1:f1] = ep.BACKCHANNEL
        nasal[f0 + 1:f1] = is_nasal
        if meta["kind"] == "none":
            meta.update(kind="backchannel", onset=onset, source="call")
        meta["end"] = end
        cursor = end + int(rng.uniform(1.2, 3.0) * C.RATE)
    if rng.random() < 0.2:
        mic = np.tanh(mic * rng.uniform(1.5, 4.0)) / rng.uniform(1.5, 4.0)
    return np.clip(mic, -1, 1), own, labels, meta, nasal


class CallMixtures(AugMixtures):
    """Speed-perturbed train pools (Q2) arranged as call-shaped episodes."""

    def block(self, index):
        rng = np.random.default_rng(700000 + index)
        return [episode(rng, self.base, self.split, self.nasal[self.split, "backchannel"]) for _ in range(20)]


def dev_calls(pools, n=480, seed=54321):
    """Fixed call-shaped dev set: dev voices and the dev contributor, unperturbed, with recorded dev echo pairs."""
    from q_data import NASAL, PAIRS  # noqa: F401  (paths fixed by q_paths)
    base = dict(pools)
    extra = {}
    ep.add_extra(extra, [NASAL], PAIRS)
    base["dev", "echo_pairs"] = extra["dev", "echo_pairs"]
    rng = np.random.default_rng(seed)
    seqs = [SEQUENCES[i % len(SEQUENCES)] for i in range(n)]
    return [episode(rng, base, "dev", extra["dev", "backchannel"], seq=s) for s in seqs]
