"""Fine-tune the RightNow Duplex v0 controller's STOP / BACKCHANNEL decisions on finance-call overlap episodes.

Arms (same data stream, same seed, encoder frozen in every arm):
  frozen  the released controller, evaluation only
  head    LayerNorm + output layer trained (control: is the needed signal already in the features?)
  full    all 89M controller parameters trained

An episode is 12 s of two 16 kHz channels: channel 1 is the assistant's clean speech (Phonon voices), channel 0 is
what the microphone hears: a room-filtered echo of channel 1 (or none), noise, and one caller event:
a floor-take (synthetic phrase, or a real script-matched request from the private corpus), a backchannel, or nothing.
Labels per 80 ms frame follow RightNow's data/build_timeline.py: STOP from one frame after a floor-take onset
(here for six frames, then ignored because the assistant would have stopped), BACKCHANNEL from one frame after a
backchannel onset to its end, WAIT elsewhere. START is never labelled.

Dev selection uses dev voices and the dev contributor. The test contributor is never loaded.
"""
import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path

import numpy as np
from scipy.signal import fftconvolve

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

sys.path.insert(0, str(C.RIGHTNOW))
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from controller.encoder.student import load_student  # noqa: E402
from controller.model.model import load_controller  # noqa: E402
from duplex.spec import FRAME, LABELS  # noqa: E402

WAIT, START, STOP, BACKCHANNEL = (LABELS.index(x) for x in ("WAIT", "START", "STOP", "BACKCHANNEL"))
CROP_S = 12.0
NF = int(CROP_S * C.RATE) // FRAME
STOP_FRAMES = 6
# Training-mix knobs. Defaults are run 1 (LOG 37). The dev set is always built with the defaults, so dev scores stay
# comparable across runs; main() applies --kinds-p and --low-echo-p only to training episodes.
MIX = dict(p=(0.4, 0.4, 0.2), low_echo_p=0.0, real_echo_p=0.0)


def load_pools():
    tts = dict(np.load(C.PRIVATE / "tts.npz"))
    pools = {}
    for key, x in tts.items():
        role, voice, _ = key.split("|")
        split = "dev" if voice in C.DEV_VOICES else "train"
        pools.setdefault((split, role), []).append(x)
    # Real requests: only clips confidently matched to single-speaker script prompts (Parts 1 and 2). Part 3
    # clips contain the second reader's voice in the same channel, so they are never used as floor-takes here.
    matches = json.loads((C.AUDIO / "experiments" / "reading-matches.json").read_text(encoding="utf-8"))["clips"]
    import wave
    for split in ("train", "dev"):
        clips = []
        for sid, wav, a, b in C.human_segments(split):
            m = matches.get(sid)
            if not m or m["prompt_id"][0] not in "PC":
                continue
            with wave.open(str(wav), "rb") as w:
                w.setpos(a)
                x = np.frombuffer(w.readframes(b - a), "<i2").astype(np.float32) / 32768
            clips.append(trim(x))
        pools[(split, "human")] = clips
    return pools


def add_extra(pools, extra_tts=(), echo_pairs=None):
    """Run 3 onward: more synthetic clips (e.g. nasal backchannels) and recorded echo pairs. Call after the dev set
    is built, so dev scores stay comparable with runs 1 and 2."""
    for path in extra_tts:
        for key, x in np.load(path).items():
            role, voice, _ = key.split("|")
            pools.setdefault(("dev" if voice in C.DEV_VOICES else "train", role), []).append(x)
    if echo_pairs:
        z = np.load(echo_pairs)
        for key in z.files:
            if key.startswith("own|"):
                voice = key.split("|")[1]
                pools.setdefault(("dev" if voice in C.DEV_VOICES else "train", "echo_pairs"), []).append(
                    (z[key], z["mic|" + voice]))


def trim(x, rel=0.03, pad=160):
    loud = np.flatnonzero(np.abs(x) > rel * max(float(np.abs(x).max()), 1e-6))
    return x[max(0, loud[0] - pad): loud[-1] + pad] if len(loud) else x


def rms_to(x, db):
    r = math.sqrt(float(np.mean(x ** 2)) + 1e-12)
    return x * (10 ** (db / 20) / r)


def room(rng):
    n = int(rng.uniform(0.05, 0.4) * C.RATE)
    ir = rng.standard_normal(n).astype(np.float32) * np.exp(-np.arange(n) / (n / 6.9)).astype(np.float32) * 0.3
    ir[0] = 1.0
    return ir / np.sqrt(np.sum(ir ** 2))


def episode(rng, pools, split, kind=None, human_p=0.5):
    """Returns mic [T], own [T], labels [NF] (int, -100 = ignored), meta. human_p: share of floor-takes drawn
    from real requests (training and dev selection use 0.5; the one-time test check uses 1.0)."""
    T = NF * FRAME
    own = np.zeros(T, np.float32)
    answers = pools[(split, "assistant")]
    t = int(rng.uniform(0.3, 1.5) * C.RATE)
    own_start = t
    while t < T:
        a = rms_to(answers[rng.integers(len(answers))], rng.uniform(-24, -16))
        own[t:t + len(a)] = a[:T - t]
        t += len(a) + int(rng.uniform(0.15, 0.5) * C.RATE)
    mic = np.zeros(T, np.float32)
    echo_db = None
    pairs = pools.get((split, "echo_pairs")) if MIX["real_echo_p"] else None
    if pairs and rng.random() < MIX["real_echo_p"]:
        # A recorded pair from this laptop (echo_pairs.py): the played answer and what the microphone captured,
        # on one clock, after Windows capture processing. Same gain on both, +-10 dB for volume variation.
        po, pm = pairs[rng.integers(len(pairs))]
        n = min(T - own_start, len(po))
        g = 10 ** (rng.uniform(-24, -16) / 20) / (np.sqrt(np.mean(po ** 2)) + 1e-9)
        own[:] = 0
        own[own_start:own_start + n] = po[:n] * g
        mic[own_start:own_start + n] += pm[:n] * g * 10 ** (rng.uniform(-10, 10) / 20)
        echo_db = "real"
    elif rng.random() > 0.25:
        echo_db = float(rng.uniform(-50, -35) if MIX["low_echo_p"] and rng.random() < MIX["low_echo_p"] else rng.uniform(-45, -12))
        d = int(rng.uniform(0.01, 0.1) * C.RATE)
        e = fftconvolve(own, room(rng))[:T].astype(np.float32) * 10 ** (echo_db / 20)
        mic[d:] += e[:T - d]
    mic += rng.standard_normal(T).astype(np.float32) * 10 ** (rng.uniform(-70, -48) / 20)
    labels = np.full(NF, WAIT, np.int64)
    kind = kind or rng.choice(["floor", "backchannel", "none"], p=list(MIX["p"]))
    meta = dict(kind=kind, echo_db=echo_db, onset=None, end=None, source=None)
    if kind != "none":
        if kind == "floor" and pools[(split, "human")] and rng.random() < human_p:
            src, pool = "human", pools[(split, "human")]
        else:
            src, pool = "tts", pools[(split, kind)]
        u = pool[rng.integers(len(pool))]
        if src == "human":
            u = u[:int(rng.uniform(0.8, 3.0) * C.RATE)]
        u = rms_to(u, rng.uniform(-32, -16))
        onset = int(rng.uniform(own_start / C.RATE + 1.0, CROP_S - 2.5) * C.RATE)
        end = min(T, onset + len(u))
        mic[onset:end] += u[:end - onset]
        f0, f1 = onset // FRAME, -(-end // FRAME)
        labels[f0] = -100
        if kind == "floor":
            labels[f0 + 1:f0 + 1 + STOP_FRAMES] = STOP
            labels[f0 + 1 + STOP_FRAMES:] = -100
        else:
            labels[f0 + 1:f1] = BACKCHANNEL
        meta.update(onset=onset, end=end, source=src)
    if rng.random() < 0.2:
        mic = np.tanh(mic * rng.uniform(1.5, 4.0)) / rng.uniform(1.5, 4.0)
    return np.clip(mic, -1, 1), own, labels, meta


@torch.no_grad()
def features(enc, mic, own, dev):
    wav = torch.from_numpy(np.stack([mic, own], 1).reshape(-1, mic.shape[-1]) if mic.ndim > 1 else np.stack([mic, own])).to(dev)
    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
        f = enc(wav)
    f = f.float().view(-1, 2, f.shape[1], f.shape[2])
    return f[:, 0], f[:, 1]


def first_stop(p, thr):
    hit = np.flatnonzero(p[:, STOP] >= thr)
    return None if not len(hit) else int((hit[0] + 1) * FRAME * 1000 // C.RATE)


def score(rows, thr):
    """rows: (meta, probs). Same outcome classes as expM's backchannel.py."""
    fl = [(m, p) for m, p in rows if m["kind"] == "floor"]
    bc = [(m, p) for m, p in rows if m["kind"] == "backchannel"]
    no = [(m, p) for m, p in rows if m["kind"] == "none"]
    ms = lambda s: s * 1000 // C.RATE
    caught, early, times = 0, 0, []
    for m, p in fl:
        s = first_stop(p, thr)
        if s is not None and s < ms(m["onset"]):
            early += 1
        elif s is not None and s <= ms(m["end"]) + 1000:
            caught += 1
            times.append(s - ms(m["onset"]))
    bc_stopped = sum(1 for m, p in bc if (s := first_stop(p, thr)) is not None and s >= ms(m["onset"]))
    bc_early = sum(1 for m, p in bc if (s := first_stop(p, thr)) is not None and s < ms(m["onset"]))
    none_false = sum(1 for m, p in no if first_stop(p, thr) is not None)
    return dict(floor=len(fl), floor_caught=caught, floor_caught_700ms=sum(t <= 700 for t in times),
                floor_stopped_before_onset=early, catch_ms_median=round(statistics.median(times)) if times else None,
                backchannel=len(bc), backchannel_talked_through=len(bc) - bc_stopped - bc_early,
                backchannel_stopped_before_onset=bc_early, none=len(no), none_false_stops=none_false,
                human_floor=sum(m["source"] == "human" for m, _ in fl))


@torch.no_grad()
def evaluate(enc, ctl, dev_set, dev):
    ctl.eval()
    rows = []
    for i in range(0, len(dev_set), 16):
        b = dev_set[i:i + 16]
        mic = np.stack([x[0] for x in b])
        own = np.stack([x[1] for x in b])
        cf, of = features(enc, mic, own, dev)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            p = torch.softmax(ctl(cf, of).float(), -1).cpu().numpy()
        rows += [(x[3], p[j]) for j, x in enumerate(b)]
    ctl.train()
    return {f"thr{t}": score(rows, t) for t in (0.3, 0.5, 0.7)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["frozen", "head", "full"], required=True)
    ap.add_argument("--minutes", type=float, default=60)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--eval-minutes", type=float, default=10)
    ap.add_argument("--dev-episodes", type=int, default=480)
    ap.add_argument("--run", required=True)
    ap.add_argument("--tag", default="", help="Output under runs/<run>/<arm>-<tag> (run 2 onward)")
    ap.add_argument("--kinds-p", default="0.4,0.4,0.2", help="Training shares of floor, backchannel, none episodes")
    ap.add_argument("--low-echo-p", type=float, default=0.0, help="Share of echo episodes drawn at -50..-35 dB")
    ap.add_argument("--wait-weight", type=float, default=0.2, help="Loss weight of WAIT frames")
    ap.add_argument("--extra-tts", nargs="*", default=[], help="Extra rendered clips (npz, same key format)")
    ap.add_argument("--echo-pairs", help="Recorded echo pairs npz (echo_pairs.py)")
    ap.add_argument("--real-echo-p", type=float, default=0.0, help="Share of training episodes using a recorded pair")
    ap.add_argument("--init", help="Start from these controller weights instead of the released ones")
    ap.add_argument("--early-penalty", type=float, default=2.0, help="Dev objective weight of early and false stops")
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = C.PRIVATE / "runs" / args.run / (f"{args.arm}-{args.tag}" if args.tag else args.arm)
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "log.jsonl", "a", encoding="utf-8")
    write = lambda **r: (log.write(json.dumps(r) + "\n"), log.flush(), print(r, flush=True))

    pools = load_pools()
    write(event="pools", **{f"{s}|{r}": len(v) for (s, r), v in pools.items()})
    rng_dev = np.random.default_rng(12345)
    kinds = ["floor", "backchannel", "none"]
    dev_set = [episode(rng_dev, pools, "dev", kinds[i % 3]) for i in range(args.dev_episodes)]
    MIX.update(p=tuple(float(x) for x in args.kinds_p.split(",")), low_echo_p=args.low_echo_p, real_echo_p=args.real_echo_p)
    add_extra(pools, args.extra_tts, args.echo_pairs)
    write(event="train_pools", **{f"{s}|{r}": len(v) for (s, r), v in pools.items()})

    enc = load_student(C.RIGHTNOW / "checkpoints" / "encoder.safetensors", dev).requires_grad_(False)
    ctl = load_controller(C.RIGHTNOW / "checkpoints" / "controller.safetensors", dev)
    if args.init:
        ctl.load_state_dict(torch.load(args.init, map_location=dev, weights_only=True))
    ctl.train()
    receipt = dict(arm=args.arm, run=args.run, device=str(dev), gpu=torch.cuda.get_device_name(0) if dev.type == "cuda" else None,
                   torch=torch.__version__, git=C.git_rev(), code={f: C.sha(C.HERE / f) for f in ("common.py", "train.py", "render.py")},
                   rightnow_revision=C.RIGHTNOW_REVISION, encoder_sha=C.sha(C.RIGHTNOW / "checkpoints" / "encoder.safetensors"),
                   controller_sha=C.sha(C.RIGHTNOW / "checkpoints" / "controller.safetensors"), tts_sha=C.sha(C.PRIVATE / "tts.npz"),
                   args=vars(args), crop_s=CROP_S, stop_frames=STOP_FRAMES)
    best = dict(step=0, dev=evaluate(enc, ctl, dev_set, dev))
    write(event="eval", step=0, minutes=0, dev=best["dev"])
    if args.arm == "frozen":
        receipt.update(final=best)
        (out / "receipt.json").write_text(json.dumps(receipt, indent=2))
        return

    if args.arm == "head":
        ctl.requires_grad_(False)
        params = list(ctl.ln.parameters()) + list(ctl.head.parameters())
        for p in params:
            p.requires_grad_(True)
        lr = args.lr or 1e-3
    else:
        params = list(ctl.parameters())
        lr = args.lr or 2e-5
    opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.98), weight_decay=0.01)
    weights = torch.tensor([args.wait_weight, 1.0, 1.0, 1.0], device=dev)
    rng = np.random.default_rng(2026)
    t0 = last_eval = time.time()
    step = 0

    def objective(d):
        """Dev selection rule, fixed before training: maximise backchannels talked through + floor-takes caught within
        700 ms at threshold 0.5, with any stop before onset or on an echo-only episode counted against it twice."""
        s = d["thr0.5"]
        return (s["backchannel_talked_through"] + s["floor_caught_700ms"]
                - args.early_penalty * (s["none_false_stops"] + s["floor_stopped_before_onset"] + s["backchannel_stopped_before_onset"]))

    best_obj = objective(best["dev"])
    torch.save(ctl.state_dict(), out / "best.pt")
    while True:
        frac = (time.time() - t0) / (60 * args.minutes)
        if frac >= 1:
            break
        for g in opt.param_groups:
            g["lr"] = lr * (frac / 0.02 if frac < 0.02 else 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (frac - 0.02) / 0.98)))
        b = [episode(rng, pools, "train") for _ in range(args.batch)]
        mic, own = np.stack([x[0] for x in b]), np.stack([x[1] for x in b])
        y = torch.from_numpy(np.stack([x[2] for x in b])).to(dev)
        cf, of = features(enc, mic, own, dev)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            logits = ctl(cf, of)
        loss = F.cross_entropy(logits.float().flatten(0, 1), y.flatten(), weight=weights, ignore_index=-100)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        step += 1
        if step % 50 == 0:
            write(event="train", step=step, minutes=round((time.time() - t0) / 60, 2), loss=round(loss.item(), 4),
                  lr=opt.param_groups[0]["lr"], gpu_mb=round(torch.cuda.max_memory_allocated() / 2**20) if dev.type == "cuda" else None)
        if time.time() - last_eval >= 60 * args.eval_minutes:
            last_eval = time.time()
            d = evaluate(enc, ctl, dev_set, dev)
            o = objective(d)
            write(event="eval", step=step, minutes=round((time.time() - t0) / 60, 2), dev=d, objective=o)
            if o > best_obj:
                best_obj, best = o, dict(step=step, dev=d)
                torch.save(ctl.state_dict(), out / "best.pt")
    d = evaluate(enc, ctl, dev_set, dev)
    write(event="eval", step=step, minutes=round((time.time() - t0) / 60, 2), dev=d, objective=objective(d))
    if objective(d) > best_obj:
        best_obj, best = objective(d), dict(step=step, dev=d)
        torch.save(ctl.state_dict(), out / "best.pt")
    receipt.update(steps=step, minutes=round((time.time() - t0) / 60, 2), best=best, best_objective=best_obj,
                   peak_gpu_mb=round(torch.cuda.max_memory_allocated() / 2**20) if dev.type == "cuda" else None)
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2))
    write(event="done", steps=step)


if __name__ == "__main__":
    main()
