"""RightNow Duplex v0 streaming encoder (38.7M) and turn controller (89.0M) on the two synthetic probes.

Same audio and scoring as endpointing.py (expF boundary timelines and the continuous-prosody fixture)
and backchannel.py (bot playback with a user backchannel or floor-take, with and without echo).
The controller reads two 16 kHz channels per 80 ms frame: channel 0 is what the microphone hears,
channel 1 is the assistant's own clean output, and it predicts WAIT / START / STOP / BACKCHANNEL.

Their code is imported from the downloaded repository at a pinned revision. Only these modules are
imported, and they were read before use: duplex/spec.py, duplex/streaming.py,
controller/encoder/student.py, controller/model/model.py. Everything is a timed software replay of
SAPI speech, not human audio.
"""

import argparse
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
import endpointing as ep  # noqa: E402
import backchannel as bc  # noqa: E402

REPO = common.PRIVATE / "hf" / "RightNowAI-duplex-v0"
REVISION = "559402811c93894cdf7f4ddcebf7f5061bc61daa"
sys.path.insert(0, str(REPO))
import torch  # noqa: E402
from controller.encoder.student import load_student  # noqa: E402
from controller.model.model import load_controller  # noqa: E402
from duplex.spec import FRAME as RN_FRAME, LABELS  # noqa: E402

WAIT, START, STOP, BACKCHANNEL = (LABELS.index(x) for x in ("WAIT", "START", "STOP", "BACKCHANNEL"))
expf, RATE = ep.expf, common.RATE


class RightNow:
    def __init__(self, threads):
        torch.set_num_threads(threads)
        self.threads = threads
        self.enc = load_student(REPO / "checkpoints" / "encoder.safetensors")
        self.ctl = load_controller(REPO / "checkpoints" / "controller.safetensors")
        self.cpu = self.audio_s = 0.0

    @torch.inference_mode()
    def probs(self, caller, own):
        """caller, own: float32 [-1, 1] at 16 kHz, same length. Returns [frames, 4]; row k ends at (k+1)*80 ms."""
        n = -(-len(caller) // RN_FRAME) * RN_FRAME
        wav = np.zeros((2, n), np.float32)
        wav[0, :len(caller)], wav[1, :len(own)] = caller, own
        c0 = time.process_time()
        f = self.enc(torch.from_numpy(wav))
        p = torch.softmax(self.ctl(f[0:1], f[1:2])[0].float(), dim=-1).numpy()
        self.cpu += time.process_time() - c0
        self.audio_s += n / RATE
        return p

    @torch.inference_mode()
    def streaming_check(self, caller, own):
        """Frame-by-frame step() as the server runs it: CPU per frame and max difference from probs()."""
        n = len(caller) // RN_FRAME * RN_FRAME
        es, cs = self.enc.init_state(2, torch.device("cpu")), self.ctl.init_state()
        out, cpu = [], []
        for i in range(0, n, RN_FRAME):
            wav = torch.from_numpy(np.stack([caller[i:i + RN_FRAME], own[i:i + RN_FRAME]]).astype(np.float32))
            c0 = time.process_time()
            feats, es = self.enc.step(wav, es)
            logits, cs = self.ctl.step(feats[0:1], feats[1:2], cs)
            cpu.append(time.process_time() - c0)
            out.append(torch.softmax(logits[0, -1].float(), dim=-1).numpy())
        offline = self.probs(caller[:n], own[:n])
        return dict(frames=len(out), cpu_ms_per_80ms_frame_median=round(1e3 * statistics.median(cpu[5:]), 1),
                    max_abs_prob_diff_vs_offline=float(np.abs(np.array(out) - offline).max()))


def endpointing(rn):
    tls = common.build_timelines(expf)
    for t in tls:
        t["fixture"] = "expF"
    cont = common.build_continuous(expf)
    for t in cont:
        t["fixture"] = "continuous"
    tls += cont
    curves = {t["id"]: rn.probs(t["samples"].astype(np.float32) / 32768, np.zeros(len(t["samples"]), np.float32)) for t in tls}
    stream = rn.streaming_check(tls[0]["samples"].astype(np.float32) / 32768, np.zeros(len(tls[0]["samples"]), np.float32))

    def p_start(tl, t):
        c = curves[tl["id"]]
        return float(c[min(max(t // RN_FRAME - 1, 0), len(c) - 1), START])

    results = {}
    for s in (20, 160, 360):
        for thr in (0.3, 0.5, 0.7):
            per = []
            for tl in tls:
                cuts = ep.replay(tl, s, 80, lambda a, t, tl=tl, thr=thr: (p_start(tl, t) >= thr, 0.0))
                sc, lat = ep.evaluate(tl, cuts)
                per.append((tl, sc, lat))
            name = f"energy_silence{s}_AND_rightnow_start{thr}"
            results[name] = dict(params=dict(silence_ms=s, start_threshold=thr, grid_ms=80),
                                 **ep.aggregate([x for x in per if x[0]["fixture"] == "expF"]),
                                 continuous_prosody=ep.aggregate([x for x in per if x[0]["fixture"] == "continuous"]))
            r, c = results[name], results[name]["continuous_prosody"]
            print(f"{name:42s} prem {r['premature_cuts']}/12 miss_b {r['missed_boundaries']}/12 b_lat {r['boundary_latency_ms_median']} "
                  f"forced {r['final_decisions_forced']} | cont prem {c['premature_cuts']}/12 miss_b {c['missed_boundaries']}/12 "
                  f"b_lat {c['boundary_latency_ms_median']} forced {c['final_decisions_forced']}", flush=True)

    # Diagnostic: the highest P(START) inside the inserted gap, for unfinished requests versus finished first requests.
    gap_peak = {}
    for fixture in ("expF", "continuous"):
        for separate in (False, True):
            peaks = []
            for tl in tls:
                if tl["fixture"] != fixture or tl["separate"] != separate:
                    continue
                (_, le), (rs, _) = tl["phrases"]
                c = curves[tl["id"]][le // RN_FRAME: max(le // RN_FRAME + 1, rs // RN_FRAME), START]
                peaks.append(float(c.max()))
            gap_peak[f"{fixture}|{'finished' if separate else 'unfinished'}"] = dict(
                median=round(statistics.median(peaks), 3), min=round(min(peaks), 3), max=round(max(peaks), 3), n=len(peaks))
    return dict(results=results, gap_peak_start_probability=gap_peak, streaming_check=stream)


def overlap(rn):
    bots = {v: bc.pcm(t, v) for v, t in bc.BOT_TEXTS.items()}
    users = {(v, u): bc.pcm(u, v) for v in bc.BOT_TEXTS for u in bc.BACKCHANNELS + bc.FLOOR_TAKES}

    def one(bot_voice, user_voice, utt, kind, offset, gain_name, echo_name):
        """Identical construction to backchannel.py; also returns the clean playback as channel 1."""
        bot = bots[bot_voice]
        n = int((bc.PRE_S + len(bot) / RATE + 1.0) * RATE) // 640 * 640
        playback = np.zeros(n, np.float32)
        b0 = int(bc.PRE_S * RATE)
        playback[b0:b0 + len(bot)] = bot
        mic = np.zeros(n, np.float32)
        delay = int(0.04 * RATE)
        mic[delay:] += bc.ECHO[echo_name] * playback[:-delay]
        onset = end = None
        if kind != "none":
            u = users[(user_voice, utt)] * bc.GAINS[gain_name]
            ustart = b0 + int(offset * RATE)
            mic[ustart:ustart + len(u)] += u
            onset, end = 1000 * ustart // RATE, 1000 * (ustart + len(u)) // RATE
        return np.clip(mic, -1, 1), playback, onset, end

    conditions = [("0dB", e) for e in bc.ECHO] + [("-12dB", "no-echo"), ("-12dB", "echo-40dB")]
    rec = []
    for bot_voice in bc.BOT_TEXTS:
        for user_voice in bc.BOT_TEXTS:
            for kind, utts in (("backchannel", bc.BACKCHANNELS), ("floor", bc.FLOOR_TAKES)):
                for utt in utts:
                    for offset in bc.OFFSETS_S:
                        for gain_name, echo_name in conditions:
                            mic, play, onset, end = one(bot_voice, user_voice, utt, kind, offset, gain_name, echo_name)
                            rec.append(dict(utt=utt, kind=kind, gain=gain_name, echo=echo_name, onset=onset, end=end,
                                            p=rn.probs(mic, play), naive_energy=bc.naive_energy(mic)))
        for echo_name in bc.ECHO:
            mic, play, onset, end = one(bot_voice, bot_voice, "", "none", 0, "0dB", echo_name)
            rec.append(dict(utt="(none)", kind="none", gain="-", echo=echo_name, onset=None, end=None,
                            p=rn.probs(mic, play), naive_energy=bc.naive_energy(mic)))
    print("overlap runs", len(rec), flush=True)

    def first_stop(p, thr, persist):
        streak = 0
        for k, v in enumerate(p[:, STOP]):
            streak = streak + 1 if v >= thr else 0
            if streak >= persist:
                return (k + 1) * 80
        return None

    def summarize(rows, stop_of):
        cls = lambda r: bc.classify(r["kind"], stop_of(r), r["onset"], r["end"])
        fl = [r for r in rows if r["kind"] == "floor"]
        bk = [r for r in rows if r["kind"] == "backchannel"]
        ct = [r for r in rows if r["kind"] == "none"]
        caught = [r for r in fl if cls(r) == "stop_in_utterance"]
        times = [stop_of(r) - r["onset"] for r in caught]
        return dict(floor_runs=len(fl), floor_caught=len(caught), floor_caught_within_700ms=sum(t <= 700 for t in times),
                    floor_stopped_before_user_spoke=sum(cls(r) == "false_stop" for r in fl),
                    time_to_catch_ms_median=round(statistics.median(times)) if times else None,
                    backchannel_runs=len(bk), backchannel_talked_through=sum(cls(r) == "no_stop" for r in bk),
                    backchannel_stopped_bot=sum(cls(r) == "stop_in_utterance" for r in bk),
                    backchannel_stopped_before_user_spoke=sum(cls(r) == "false_stop" for r in bk),
                    echo_only_runs=len(ct), echo_only_false_stops=sum(cls(r) == "false_stop" for r in ct))

    results, by_utt = {}, {}
    for gain_name, echo_name in conditions:
        rows = [r for r in rec if (r["kind"] == "none" and r["echo"] == echo_name) or (r["gain"] == gain_name and r["echo"] == echo_name)]
        key = f"{echo_name}|user{gain_name}"
        results[key] = {f"rightnow_stop_thr{thr}_persist{pe}": summarize(rows, lambda r, thr=thr, pe=pe: first_stop(r["p"], thr, pe))
                        for thr in (0.3, 0.5, 0.7) for pe in (1, 2)}
        results[key]["naive_energy_gt200ms"] = summarize(rows, lambda r: r["naive_energy"])
        s = results[key]["rightnow_stop_thr0.5_persist1"]
        print(f"{key:22s} thr0.5 floor {s['floor_caught']}/{s['floor_runs']} med {s['time_to_catch_ms_median']} "
              f"before_user {s['floor_stopped_before_user_spoke']} | bc talked through {s['backchannel_talked_through']}/{s['backchannel_runs']} "
              f"| echo-only false {s['echo_only_false_stops']}/{s['echo_only_runs']}", flush=True)
    for echo_name in ("no-echo", "echo-40dB", "echo-20dB"):
        rows = [r for r in rec if r["echo"] == echo_name and r["gain"] == "0dB" and r["kind"] != "none"]
        by_utt[echo_name] = {}
        for u in bc.BACKCHANNELS + bc.FLOOR_TAKES:
            ur = [r for r in rows if r["utt"] == u]
            st = [bc.classify(r["kind"], first_stop(r["p"], 0.5, 1), r["onset"], r["end"]) for r in ur]
            by_utt[echo_name][u] = dict(n=len(ur), stopped=st.count("stop_in_utterance"), before_user=st.count("false_stop"))
    echo_peak = {r["echo"]: round(float(r["p"][:, STOP].max()), 3) for r in rec if r["kind"] == "none"}
    return dict(results=results, by_utterance_thr0_5=by_utt, echo_only_max_stop_probability=echo_peak, runs=len(rec))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    t0 = time.time()
    rn = RightNow(args.threads)
    out = dict(
        experiment="expM RightNow Duplex v0 controller on the turn-end and overlap probes",
        kind="synthetic SAPI timed software replay (not human audio)",
        model=dict(repo="RightNowAI/duplex-v0", revision=REVISION, license="Apache-2.0",
                   encoder_sha256_prefix=common.sha(REPO / "checkpoints" / "encoder.safetensors"),
                   controller_sha256_prefix=common.sha(REPO / "checkpoints" / "controller.safetensors"),
                   note="channel 0 = microphone, channel 1 = assistant's clean output (zeros in the turn-end probe)"),
        endpointing=endpointing(rn),
        overlap=overlap(rn),
    )
    out["environment"] = common.environment()
    out["cost"] = dict(threads=rn.threads, offline_cpu_s_per_audio_s=round(rn.cpu / rn.audio_s, 3))
    out["wall_seconds"] = round(time.time() - t0)
    out["command"] = "research/voice-duplex/experiments/expM-model-candidates/turn-taking/rightnow.py --threads 4"
    common.merge_results("rightnow", out)
    print(out["cost"], out["endpointing"]["streaming_check"], out["endpointing"]["gap_peak_start_probability"],
          out["overlap"]["echo_only_max_stop_probability"], out["wall_seconds"], "s")


if __name__ == "__main__":
    main()
