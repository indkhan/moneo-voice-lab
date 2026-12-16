"""Optional echo-aware barge-in for the live call: the RightNow Duplex v0 controller (expM, expP).

The controller reads two 16 kHz channels per 80 ms: what the microphone hears and the clean reply PCM the call is
playing. It predicts WAIT / START / STOP / BACKCHANNEL. The call uses only STOP, and only while a reply is playing:
energy alone no longer cuts the reply, so the assistant's own echo and backchannels ("mm-hmm") are talked through.

Inference runs on one worker thread so the 20 ms audio callback never waits for it. The callback pushes frames and
reads the latest decision; a decision reaches the call on the first callback after the worker finishes that step.
Weights: "released" (RightNow at the pinned revision) or a path to an expP fine-tune (state dict of the controller).
"""

import sys
import threading
from pathlib import Path
from queue import Empty, SimpleQueue
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
REPO = ROOT / "audio" / "experiments" / "expM" / "hf" / "RightNowAI-duplex-v0"
REVISION = "559402811c93894cdf7f4ddcebf7f5061bc61daa"
EXPP_RUNS = ROOT / "audio" / "experiments" / "expP" / "runs"
NAMED = {"head": EXPP_RUNS / "20261130T202415Z" / "head" / "best.pt",  # run 1, promoted (LOG 37-38)
         "head-r3": EXPP_RUNS / "20261201-run3" / "head-r3" / "best.pt",  # run 3, promoted (LOG 42)
         "full-r3": EXPP_RUNS / "20261201-run3" / "full-r3" / "best.pt"}  # run 3, not promoted: device-test candidate
STEP_FRAMES = 4  # 4 x 20 ms call frames = one 80 ms controller frame
RESET = object()  # queue marker: clear the streaming state before the next frame


class OverlapController:
    # RightNow keeps the whole call in its 10-30 s context. Small students trained on episodes that start inside an
    # assistant reply (expQ) set this to True: their state restarts at each reply (LOG 46).
    reset_on_reply = False

    def __init__(self, weights="released", threshold=0.5, threads=4):
        sys.path.insert(0, str(REPO))
        import torch
        from controller.encoder.student import load_student
        from controller.model.model import load_controller
        from duplex.spec import LABELS

        torch.set_num_threads(threads)
        self.torch = torch
        self.stop_index = LABELS.index("STOP")
        self.bc_index = LABELS.index("BACKCHANNEL")
        self.configure(weights, load_student, load_controller)
        self.threshold = threshold
        self.reset()
        self.mic, self.own = [], []
        self.jobs = SimpleQueue()
        self.lock = threading.Lock()
        self.stop_at = None  # capture time of the newest 80 ms frame whose P(STOP) crossed the threshold
        self.p_stop = self.p_bc = 0.0
        self.step_ms = []
        self.lag_ms = []
        self.batched = 0
        self.closed = False
        with torch.inference_mode():  # warm up so the first live step is not slow
            for _ in range(3):
                self.step(np.zeros((2, 1280 * (1 + _ % 2)), np.float32))
        self.reset()
        self.step_ms.clear()
        self.thread = threading.Thread(target=self.run, name="overlap-controller", daemon=True)
        self.thread.start()

    def configure(self, weights, load_student, load_controller):
        self.device = self.torch.device("cpu")
        self.enc = load_student(REPO / "checkpoints" / "encoder.safetensors").eval()
        self.ctl = load_controller(REPO / "checkpoints" / "controller.safetensors").eval()
        path = NAMED.get(weights, None if weights == "released" else Path(weights))
        if path is not None:
            self.ctl.load_state_dict(self.torch.load(path, map_location="cpu", weights_only=True))
        self.weights = "released" if path is None else str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path)

    def reset(self):
        self.enc_state = self.enc.init_state(2, self.device)
        self.ctl_state = self.ctl.init_state()

    def push(self, mic, own, at):
        """Called on the audio thread with one 20 ms frame of each channel (int16 PCM bytes)."""
        self.mic.append(mic)
        self.own.append(own)
        if len(self.mic) == STEP_FRAMES:
            self.jobs.put((b"".join(self.mic), b"".join(self.own), at))
            self.mic, self.own = [], []

    def start_reply(self):
        """Called on the audio thread when a reply starts playing."""
        if self.reset_on_reply:
            if self.mic:  # finish the partial 80 ms frame first, so later frames stay aligned
                self.mic, self.own = [], []
            self.jobs.put(RESET)

    def take_stop(self, since):
        """Return the time of a STOP decision for audio captured at or after `since`, once."""
        with self.lock:
            at, self.stop_at = self.stop_at, None
        return at if at is not None and since is not None and at >= since else None

    def step(self, wav):
        """wav: [2, k * 1280]. Returns P per 80 ms frame, [k, 4]."""
        start = perf_counter()
        logits = self.predict(self.torch.from_numpy(wav).to(self.device))
        p = self.torch.softmax(logits[0].float(), dim=-1).cpu().numpy()
        self.step_ms.append((perf_counter() - start) * 1_000)
        return p

    def predict(self, wav):
        feats, self.enc_state = self.enc.step(wav, self.enc_state)
        logits, self.ctl_state = self.ctl.step(feats[0:1], feats[1:2], self.ctl_state)
        return logits

    def run(self):
        with self.torch.inference_mode():
            while not self.closed:
                try:
                    jobs = [self.jobs.get(timeout=0.2)]
                except Empty:
                    continue
                if jobs[0] is RESET:
                    self.reset()
                    continue
                # Behind real time: run the whole backlog as one multi-frame step. Every frame is still
                # seen in order, so the streaming state stays exact; only the decision arrives later.
                reset_after = False
                while len(jobs) < 8:
                    try:
                        job = self.jobs.get_nowait()
                    except Empty:
                        break
                    if job is RESET:  # run the backlog before the marker, then reset; frames after it wait
                        reset_after = True
                        break
                    jobs.append(job)
                self.batched += len(jobs) > 1
                mic = b"".join(j[0] for j in jobs)
                own = b"".join(j[1] for j in jobs)
                wav = np.stack([np.frombuffer(mic, "<i2"), np.frombuffer(own, "<i2")]).astype(np.float32) / 32768
                p = self.step(wav)
                now = perf_counter()
                self.lag_ms.extend((now - j[2]) * 1_000 for j in jobs)
                with self.lock:
                    self.p_stop, self.p_bc = float(p[-1, self.stop_index]), float(p[-1, self.bc_index])
                    hits = [j[2] for j, row in zip(jobs, p) if row[self.stop_index] >= self.threshold]
                    if hits:
                        self.stop_at = hits[0]
                        self.p_stop = max(float(row[self.stop_index]) for row in p)
                if reset_after:
                    self.reset()

    def stats(self):
        q = lambda xs, f: round(float(np.percentile(xs, f)), 1) if xs else None
        return dict(weights=self.weights, revision=REVISION, threshold=self.threshold, steps=len(self.step_ms),
                    step_ms_median=q(self.step_ms, 50), step_ms_p95=q(self.step_ms, 95),
                    decision_lag_ms_median=q(self.lag_ms, 50), decision_lag_ms_p95=q(self.lag_ms, 95),
                    batched_steps=self.batched)

    def close(self):
        self.closed = True
        self.thread.join(timeout=2)
