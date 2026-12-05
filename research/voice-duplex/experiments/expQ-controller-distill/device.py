"""Paired human double-talk session through expJ's WASAPI path. Run capture only with a ready participant."""
import argparse
import json
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from q_paths import J, PRIVATE, save_json, sha

# The promoted student (LOG 47): the same lock and export the live call loads (expJ live_call.py).
LOCK = PRIVATE / "q3" / "lock.json"

sys.path.insert(0, str(J))
from audio import Wasapi, speak
from call import SILENCE

# New synthetic scenario prompts, kept wholly within the device session. No personal financial details.
TRIALS = (
    ("floor", "Correct which escrow milestone unlocks the deposit."),
    ("backchannel", "Acknowledge the explanation of a ticket-voucher expiry while listening."),
    ("floor", "Interrupt to change the destination of a mock transit refund."),
    ("backchannel", "Acknowledge the explanation of a museum-pass reimbursement."),
    ("floor", "Correct the date of a fictional equipment-retainer release."),
    ("backchannel", "Acknowledge the explanation of a pretend library-bond credit."),
    ("floor", "Interrupt to correct the number of people sharing an event rebate."),
    ("backchannel", "Acknowledge the explanation of a fictional course-material stipend."),
)
PLAY = ("For this example, the schedule has two stages. The first stage is recorded this week, "
        "and the second stage will be confirmed when the remaining paperwork arrives.")


def export_path(lock):
    return LOCK.parent / "fit" / lock["export"]


def capture(args):
    lock = json.loads(LOCK.read_text())
    if not lock["arm"]:
        raise RuntimeError("Device capture requires a dev-qualified locked student")
    if sha(export_path(lock)) != lock["sha"]:
        raise RuntimeError("Locked export changed; refusing to expose a participant")
    print(f"Controller under test: {lock['arm']} ({lock['sha'][:12]})", flush=True)
    folder = PRIVATE / "device" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    folder.mkdir(parents=True, exist_ok=False)
    playback = speak(PLAY)
    width = len(SILENCE)
    frames = [SILENCE] * 25 + [playback[i:i+width].ljust(width, b"\0") for i in range(0, len(playback), width)]
    frames += [SILENCE] * 60
    annotations = []
    for i, (kind, instruction) in enumerate(TRIALS):
        conditions = ("alone", "overlap", "echo") if i % 4 < 2 else ("echo", "overlap", "alone")
        for condition in conditions:
            print(f"Trial {i+1}, {condition}. " + ("Stay silent." if condition == "echo" else
                  instruction + " Use the same short utterance for both takes and start at the visual cue."), flush=True)
            input("Press Enter when ready to record this take. ")
            mic, own, stamp = [], [], []
            cue, done = threading.Event(), threading.Event()

            def process(pcm, at):
                index = len(mic)
                if index >= len(frames):
                    return SILENCE
                output = SILENCE if condition == "alone" else frames[index]
                stamp.append(at)
                mic.append(pcm)
                own.append(output)
                if index == 85:
                    cue.set()
                if len(mic) == len(frames):
                    done.set()
                return output

            with Wasapi(args.input_device, args.output_device, process) as device:
                if not cue.wait(5):
                    raise RuntimeError("No audio clock")
                print("Stay silent." if condition == "echo" else "Speak now.", flush=True)
                if not done.wait(len(frames) * .02 + 3):
                    raise RuntimeError("Incomplete capture")
            name = f"{i:02}-{condition}"
            np.savez(folder / f"{name}.npz", mic=np.frombuffer(b"".join(mic), "<i2"),
                     own=np.frombuffer(b"".join(own), "<i2"), timestamps=stamp)
            annotations.append(dict(trial=name, family=i, condition=condition, kind="none" if condition == "echo" else kind,
                                    onset_sample=None, end_sample=None, flags=device.callback_flags, rate=16000,
                                    input=device.input["name"], output=device.output["name"],
                                    file_sha=sha(folder / f"{name}.npz")))
            save_json(folder / "annotations.json", dict(lock=lock, rows=annotations))
    print("Capture saved privately. Independently mark first and last speech samples before scoring.")


def score(folder):
    import torch

    from q_data import ep, teacher_models
    from q_paths import HEAD
    from probe_student import StudentProbabilities

    torch.set_num_threads(2)
    manifest = json.loads((folder / "annotations.json").read_text())
    lock = manifest["lock"]
    path = export_path(lock)
    if sha(path) != lock["sha"]:
        raise RuntimeError("Locked export changed")
    rows = manifest["rows"]
    if len({r["trial"] for r in rows}) != 3 * len(TRIALS):
        raise ValueError("Incomplete capture")
    model = StudentProbabilities(path)
    enc, ctl = teacher_models(HEAD, "cpu")
    scores = {"head": [], "student": []}
    db = {}
    with torch.inference_mode():
        for r in rows:
            src = folder / (r["trial"] + ".npz")
            if r["flags"] or sha(src) != r["file_sha"]:
                raise ValueError("Capture flags or a changed waveform invalidate this session")
            with np.load(src) as z:
                mic, own = (z[k].astype(np.float32) / 32768 for k in ("mic", "own"))
            a, b = r["onset_sample"], r["end_sample"]
            if r["kind"] != "none":
                if not isinstance(a, int) or not isinstance(b, int) or not 0 <= a < b <= len(mic):
                    raise ValueError("Independent speech labels required for every caller trial")
                db[r["family"], r["condition"]] = float(10 * np.log10(np.mean(mic[a:b] ** 2) + 1e-12))
            if r["condition"] == "alone":
                continue
            wav = np.pad(np.stack((mic, own)), ((0, 0), (0, -len(mic) % 1280)))
            f = enc(torch.from_numpy(wav))
            meta = dict(kind=r["kind"], onset=a, end=b, source="human")
            scores["head"].append((meta, ctl(f[0:1], f[1:2])[0].softmax(-1).numpy()))
            scores["student"].append((meta, model.probs(mic, own)))
    gains = [db[i, "overlap"] - db[i, "alone"] for i in range(len(TRIALS))]
    save_json(folder / "score.json", dict(measurement="human-overlap device capture", lock=lock,
              scores={k: ep.score(v, .5) for k, v in scores.items()}, overlap_minus_alone_db=gains,
              note="Processed mic level includes residual playback and variability between spoken repetitions."))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    cap = modes.add_parser("capture")
    cap.add_argument("--input-device", type=int)
    cap.add_argument("--output-device", type=int)
    sc = modes.add_parser("score")
    sc.add_argument("session", type=Path)
    args = parser.parse_args()
    if args.mode == "capture":
        capture(args)
    else:
        score(args.session)
