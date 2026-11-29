"""Pipecat backchannel detector vs a naive VAD-onset barge-in rule on synthetic SAPI overlap probes.

Everything is SAPI speech (not human audio). Bot playback is SAPI text; the user utterance is SAPI speech
mixed in at an offset into the bot's speech; echo is the bot playback attenuated -20 dB (and delayed 40 ms)
added to the mic. A no-echo variant (ideal echo cancellation) is also run.
"""

import argparse
import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

expf = common.load_expf()
RATE, FRAME, FRAME_MS, voiced = common.RATE, expf.FRAME, expf.FRAME_MS, expf.voiced

BOT_TEXTS = {
    "Microsoft Zira Desktop": "Your grocery spending last month was three hundred and forty euros across twelve purchases. "
                              "The largest was at Lidl for eighty two euros and ten cents. Restaurants were lower than the "
                              "month before, and you have not logged any travel expenses since the second of March. "
                              "Would you like a breakdown by category or by week?",
    "Microsoft David Desktop": "I have logged twenty euros and fifty cents at Lidl for groceries. Your remaining budget for "
                               "food this month is two hundred and ten euros. Your subscriptions total thirty four euros, "
                               "and your electricity bill of seventy one euros is due on the fifteenth. "
                               "Shall I set a reminder for that payment?",
}
BACKCHANNELS = ["mm-hmm", "okay", "right", "yeah"]
FLOOR_TAKES = ["wait", "no, actually make it March", "stop", "hold on"]
OFFSETS_S = (1.5, 3.5, 5.5)
GAINS = {"0dB": 1.0, "-12dB": 10 ** (-12 / 20)}
ECHO = {"echo-20dB": 10 ** (-20 / 20), "echo-30dB": 10 ** (-30 / 20), "echo-40dB": 10 ** (-40 / 20), "no-echo": 0.0}
PRE_S = 0.5
THRESHOLDS = (0.5, 0.7, 0.9)


def pcm(text, voice):
    return np.frombuffer(expf.speak(text, voice), dtype="<i2").astype(np.float32) / 32768


class Detector:
    def __init__(self, path, bot_stop_value):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = so.inter_op_num_threads = 1
        self.s = ort.InferenceSession(str(path), sess_options=so)
        self.names = [("audio_cache", (1, 240)), ("stem_cache", (1, 80, 4)), ("block0_cache", (1, 128, 4)),
                      ("block1_cache", (1, 128, 8)), ("block2_cache", (1, 128, 16)), ("block3_cache", (1, 128, 32)),
                      ("gru_state", (2, 1, 192))]
        self.bot_stop_value = bot_stop_value
        self.cpu = self.n = 0

    def run(self, mic, bot_playing, bot_active):
        """Returns p_floor [frames], p_backchannel [frames] per 20 ms frame and the chunk end times (ms)."""
        state = {n: np.zeros(shape, np.float32) for n, shape in self.names}
        n_chunks = len(mic) // 640
        # per 20 ms frame bot_state features
        nf = n_chunks * 2
        since_pause = np.zeros(nf)
        # simple pause tracking
        run, pe = 0, None
        for f in range(nf):
            if bot_playing[f]:
                if pe is None:
                    pe = f * 0.02
                if bot_active[f]:
                    if run >= 10:
                        pe = f * 0.02
                    run = 0
                else:
                    run += 1
            if pe is not None:
                since_pause[f] = min((f * 0.02 - pe), 5) / 5 if bot_playing[f] else 0
        first = np.flatnonzero(bot_playing)
        onset_f = first[0] if len(first) else None
        pfloor, pback = np.zeros(nf), np.zeros(nf)
        for k in range(n_chunks):
            fs = [2 * k, 2 * k + 1]
            bs = np.zeros((1, 2, 8), np.float32)
            for j, f in enumerate(fs):
                if bot_playing[f]:
                    bs[0, j, 0] = 1
                    bs[0, j, 1] = min((f - onset_f) * 0.02, 5) / 5
                    bs[0, j, 2] = since_pause[f]
                    bs[0, j, 3] = self.bot_stop_value
            feed = {"chunk": mic[k * 640:(k + 1) * 640][None].astype(np.float32), "bot_state": bs, **state}
            c0 = time.process_time()
            out = self.s.run(None, feed)
            self.cpu += time.process_time() - c0
            self.n += 1
            names = [o.name for o in self.s.get_outputs()]
            res = dict(zip(names, out))
            for n, _ in self.names:
                state[n] = res[n + "_out"]
            intent = res["intent"][0]
            pfloor[2 * k:2 * k + 2] = intent[:, 2] + intent[:, 3]
            pback[2 * k:2 * k + 2] = intent[:, 0] + intent[:, 1]
        return pfloor, pback


def stop_from_curve(pfloor, thr, persist):
    """First chunk end (ms) at which chunk max p_floor >= thr for `persist` consecutive chunks."""
    chunk_max = pfloor.reshape(-1, 2).max(axis=1)
    streak = 0
    for k, v in enumerate(chunk_max):
        streak = streak + 1 if v >= thr else 0
        if streak >= persist:
            return (k + 1) * 40
    return None


def naive_energy(mic):
    run = 0
    for i in range(0, len(mic) - FRAME + 1, FRAME):
        run = run + 1 if voiced((mic[i:i + FRAME] * 32768).astype("<i2").tobytes(), 0.009) else 0
        if run * FRAME_MS > 200:
            return (i + FRAME) * 1000 // RATE
    return None


def naive_silero(mic):
    from faster_whisper.vad import VadOptions, get_speech_timestamps
    spans = get_speech_timestamps(mic, VadOptions(min_speech_duration_ms=200, min_silence_duration_ms=100, speech_pad_ms=0))
    return int(spans[0]["start"] * 1000 / RATE + 201) if spans else None


def classify(kind, stop_ms, onset_ms, end_ms):
    """Outcome of one stop time for one run. kind in floor / backchannel / none."""
    if stop_ms is None:
        return "no_stop"
    if kind == "none" or stop_ms < onset_ms:
        return "false_stop"  # echo-only control, or stopped before the user spoke
    if stop_ms <= end_ms + 1000:
        return "stop_in_utterance"
    return "false_stop"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="backchannel-fp32.onnx")
    args = ap.parse_args()
    t0 = time.time()
    model_path = common.PRIVATE / "hf" / "pipecat-ai_backchannel-detector" / args.model
    det = {"stop=1.0": Detector(model_path, 1.0), "stop=0.0": Detector(model_path, 0.0)}
    bots = {v: pcm(t, v) for v, t in BOT_TEXTS.items()}
    users = {(v, u): pcm(u, v) for v in BOT_TEXTS for u in BACKCHANNELS + FLOOR_TAKES}
    runs, curves = [], {}

    def one(bot_voice, user_voice, utt, kind, offset, gain_name, echo_name):
        bot = bots[bot_voice]
        n = int((PRE_S + len(bot) / RATE + 1.0) * RATE) // 640 * 640
        playback = np.zeros(n, np.float32)
        b0 = int(PRE_S * RATE)
        playback[b0:b0 + len(bot)] = bot
        mic = np.zeros(n, np.float32)
        delay = int(0.04 * RATE)
        mic[delay:] += ECHO[echo_name] * playback[:-delay]
        onset = end = None
        if kind != "none":
            u = users[(user_voice, utt)] * GAINS[gain_name]
            ustart = b0 + int(offset * RATE)
            mic[ustart:ustart + len(u)] += u
            onset, end = 1000 * ustart // RATE, 1000 * (ustart + len(u)) // RATE
        mic = np.clip(mic, -1, 1)
        nf = n // FRAME
        playing = np.zeros(nf, bool)
        playing[b0 // FRAME:(b0 + len(bot)) // FRAME] = True
        active = np.array([voiced((playback[i * FRAME:(i + 1) * FRAME] * 32768).astype("<i2").tobytes(), 0.009)
                           for i in range(nf)])
        return mic, playing, active, onset, end

    conditions = [("0dB", e) for e in ECHO] + [("-12dB", "no-echo"), ("-12dB", "echo-40dB")]
    for bot_voice in BOT_TEXTS:
        for user_voice in BOT_TEXTS:
            for kind, utts in (("backchannel", BACKCHANNELS), ("floor", FLOOR_TAKES)):
                for utt in utts:
                    for offset in OFFSETS_S:
                        for gain_name, echo_name in conditions:
                            mic, playing, active, onset, end = one(bot_voice, user_voice, utt, kind, offset, gain_name, echo_name)
                            runs.append(dict(bot=bot_voice.split()[1], user=user_voice.split()[1], utt=utt, kind=kind, offset=offset,
                                             gain=gain_name, echo=echo_name, onset=onset, end=end,
                                             mic=mic, playing=playing, active=active))
        for echo_name in ECHO:  # no-user control: echo only
            mic, playing, active, onset, end = one(bot_voice, bot_voice, "", "none", 0, "0dB", echo_name)
            runs.append(dict(bot=bot_voice.split()[1], user="-", utt="(none)", kind="none", offset=0, gain="-", echo=echo_name,
                             onset=None, end=None, mic=mic, playing=playing, active=active))
    print("runs", len(runs), flush=True)

    rec = []
    for i, r in enumerate(runs):
        row = {k: v for k, v in r.items() if k not in ("mic", "playing", "active")}
        for name, d in det.items():
            pf, pb = d.run(r["mic"], r["playing"], r["active"])
            row[f"pfloor_{name}"] = pf
            if r["onset"] is not None:
                a, b = r["onset"] // 20, r["end"] // 20
                row[f"pfloor_max_user_{name}"] = float(pf[a:b + 1].max())
        row["naive_energy"] = naive_energy(r["mic"])
        row["naive_silero"] = naive_silero(r["mic"])
        rec.append(row)
        if i % 100 == 0:
            print(i, round(time.time() - t0), "s", flush=True)

    def summarize(rows, stops_of):
        """stops_of(row) -> stop_ms. Returns floor/backchannel/control metrics."""
        out = {}
        fl = [r for r in rows if r["kind"] == "floor"]
        bc = [r for r in rows if r["kind"] == "backchannel"]
        ct = [r for r in rows if r["kind"] == "none"]
        cls = lambda r: classify(r["kind"], stops_of(r), r["onset"], r["end"])
        caught = [r for r in fl if cls(r) == "stop_in_utterance"]
        c700 = [r for r in caught if stops_of(r) - r["onset"] <= 700]
        times = [stops_of(r) - r["onset"] for r in caught]
        out["floor_runs"] = len(fl)
        out["floor_caught"] = len(caught)
        out["floor_caught_within_700ms"] = len(c700)
        out["floor_missed"] = sum(cls(r) == "no_stop" for r in fl)
        out["floor_stopped_before_user_spoke"] = sum(cls(r) == "false_stop" for r in fl)
        out["time_to_catch_ms_median"] = round(statistics.median(times)) if times else None
        out["time_to_catch_ms_p90"] = round(sorted(times)[int(0.9 * (len(times) - 1))]) if times else None
        out["backchannel_runs"] = len(bc)
        out["backchannel_talked_through"] = sum(cls(r) == "no_stop" for r in bc)
        out["backchannel_stopped_bot"] = sum(cls(r) == "stop_in_utterance" for r in bc)
        out["backchannel_stopped_before_user_spoke"] = sum(cls(r) == "false_stop" for r in bc)
        out["echo_only_runs"] = len(ct)
        out["echo_only_false_stops"] = sum(cls(r) == "false_stop" for r in ct)
        return out

    results = {}
    for gain_name, echo_name in conditions:
        if True:
            rows = [r for r in rec if r["kind"] == "none" and r["echo"] == echo_name or (r["gain"] == gain_name and r["echo"] == echo_name)]
            key = f"{echo_name}|user{gain_name}"
            results[key] = {}
            for dname in det:
                for thr in THRESHOLDS:
                    for persist in (1, 2):
                        results[key][f"pipecat_bc_{dname}_thr{thr}_persist{persist}"] = summarize(
                            rows, lambda r, dname=dname, thr=thr, persist=persist: stop_from_curve(r[f"pfloor_{dname}"], thr, persist))
            results[key]["naive_energy_gt200ms"] = summarize(rows, lambda r: r["naive_energy"])
            results[key]["naive_silero_gt200ms"] = summarize(rows, lambda r: r["naive_silero"])
    # breakdown for the primary config by utterance and by offset (stop=1.0, thr 0.7, persist 1)
    primary = "pipecat_bc_stop=1.0_thr0.7_persist1"
    breakdown, dist = {}, {}
    for echo_name in ("no-echo", "echo-40dB"):
        for thr in (0.7, 0.9):
            by_utt = defaultdict(list)
            for r in rec:
                if r["kind"] in ("floor", "backchannel") and r["echo"] == echo_name and r["gain"] == "0dB":
                    s = stop_from_curve(r["pfloor_stop=1.0"], thr, 1)
                    c = classify(r["kind"], s, r["onset"], r["end"])
                    by_utt[r["utt"]].append((c, None if s is None else s - r["onset"]))
            breakdown[f"{echo_name}|thr{thr}"] = {u: dict(n=len(v), stopped=sum(c == "stop_in_utterance" for c, _ in v),
                                 median_ms=(round(statistics.median([t for c, t in v if c == "stop_in_utterance"]))
                                            if any(c == "stop_in_utterance" for c, _ in v) else None),
                                 before_user=sum(c == "false_stop" for c, _ in v)) for u, v in by_utt.items()}
        dist[echo_name] = {k: round(float(np.median([r["pfloor_max_user_stop=1.0"] for r in rec if r["kind"] == k and r["echo"] == echo_name and r["gain"] == "0dB"])), 3)
                           for k in ("floor", "backchannel")}
    echo_max = {r["echo"]: round(float(r["pfloor_stop=1.0"].max()), 3) for r in rec if r["kind"] == "none"}
    cpu = {name: dict(chunks=d.n, cpu_ms_per_40ms_chunk=round(1e3 * d.cpu / d.n, 3)) for name, d in det.items()}
    out = dict(
        experiment="expM backchannel detector vs naive VAD onset", kind="synthetic SAPI probes mixed offline (not human audio)",
        model=dict(repo="pipecat-ai/backchannel-detector", revision="4896f4774cdf1a9c5b581b0cd4a0c4000e8bb854", file=args.model,
                   sha256_prefix=common.sha(model_path)),
        design=dict(bot_voices=list(BOT_TEXTS), user_voices=list(BOT_TEXTS), backchannels=BACKCHANNELS, floor_takes=FLOOR_TAKES,
                    offsets_s_into_bot_speech=OFFSETS_S, user_gain=list(GAINS), echo_levels_db=[-20, -30, -40, "none"], conditions=[list(c) for c in conditions], echo_delay_ms=40,
                    runs=len(runs), thresholds=THRESHOLDS,
                    bot_state_note="slot 3 (seconds since bot stop) while speaking: 1.0 assumed (never stopped); 0.0 tested; "
                                   "pipecat-vap source was not reachable, so bot_state is built from the README description"),
        environment=common.environment(), cost=cpu, results=results, primary_breakdown_by_utterance=breakdown,
        max_floor_probability_median_over_user_speech=dist,
        echo_only_max_floor_probability_last_bot=echo_max,
        wall_seconds=round(time.time() - t0), command="research/.../turn-taking/backchannel.py")
    common.merge_results("backchannel", out)
    print(cpu)


if __name__ == "__main__":
    main()
