"""Turn-end detectors on expF's 24 synthetic SAPI boundary timelines.

Detectors: energy / Silero silence controls (expF code), Inworld SAVA (reference
policy and SAVA turn probability behind a silence gate), Pipecat Smart Turn v3.2,
a lexical completeness rule over faster-whisper base.en prefix transcripts, and
AND-combinations. Everything is a timed software replay of synthetic audio.
"""

import argparse
import json
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

expf = common.load_expf()
FRAME, FRAME_MS, RATE, START_FRAMES, voiced = expf.FRAME, expf.FRAME_MS, expf.RATE, expf.START_FRAMES, expf.voiced
BACKSTOP_MS = 1500  # forced cut after this much silence for every detector (equals the tail)
THR = 0.009  # expJ energy threshold


# ---------------------------------------------------------------- lexical control
NUMS = set("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen "
           "eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety hundred thousand".split())
CURRENCY = set("dollar dollars euro euros pound pounds cent cents buck bucks usd eur gbp".split())
FUNCTION = set("for at to of and the a an in on with my from than is about i paid spent spend did much last this that by per "
               "or but into over some any it was were am are".split())
PERIOD = set("today yesterday tonight week month year weekend".split())
QUERY_STARTS = ("how", "what", "when", "which", "where", "did", "do", "show")
LOG_WORDS = set("log add record paid spent bought purchase expense charge".split())


def tokens(text):
    import re
    return re.findall(r"[$€£]?\d[\d.,]*|[a-z']+", text.lower())


def lexical_complete(text):
    """Simple slot rule. Incomplete if empty, ends in a function/number word, a log request without
    an amount (number + currency unit), or a query without a period slot."""
    toks = tokens(text)
    if not toks:
        return False
    last = toks[-1]
    if last in FUNCTION or last in NUMS or last.endswith(("$", "€", "£")):
        return False
    has_amount = any(
        (t in CURRENCY and i and (toks[i - 1] in NUMS or toks[i - 1][0].isdigit() or toks[i - 1] in ("a", "one")))
        or t[0] in "$€£" for i, t in enumerate(toks))
    has_period = any(t in PERIOD for t in toks)
    if toks[0] in QUERY_STARTS:
        return has_period
    if LOG_WORDS & set(toks):
        return has_amount
    return len(toks) >= 2


# ---------------------------------------------------------------- detectors with memoised scores
class Cost:
    def __init__(self):
        self.cpu, self.wall, self.n = 0.0, 0.0, 0

    def add(self, cpu, wall):
        self.cpu += cpu
        self.wall += wall
        self.n += 1

    def summary(self):
        return dict(calls=self.n, cpu_ms_per_call=round(1e3 * self.cpu / max(self.n, 1), 2),
                    wall_ms_per_call=round(1e3 * self.wall / max(self.n, 1), 2))


def timed(cost, fn):
    c0, w0 = time.process_time(), time.perf_counter()
    value = fn()
    c1, w1 = time.process_time(), time.perf_counter()
    cost.add(c1 - c0, w1 - w0)
    return value, 1e3 * (w1 - w0)


class SmartTurn:
    name = "smart_turn_v3.2"

    def __init__(self, path):
        import onnxruntime as ort
        from transformers import WhisperFeatureExtractor
        so = ort.SessionOptions()
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.inter_op_num_threads = 1
        so.intra_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(path), sess_options=so)
        self.fe = WhisperFeatureExtractor(chunk_length=8)
        self.cost, self.memo = Cost(), {}

    def prob(self, samples, start, end):
        key = (id(samples), start, end)
        if key not in self.memo:
            audio = samples[start:end].astype(np.float32) / 32768
            n = 8 * RATE  # Smart Turn's own truncate/pad-at-front rule
            audio = audio[-n:] if len(audio) > n else np.pad(audio, (n - len(audio), 0))

            def run():
                f = self.fe(audio, sampling_rate=RATE, return_tensors="np", padding="max_length",
                            max_length=n, truncation=True, do_normalize=True).input_features.astype(np.float32)
                out = float(self.session.run(None, {"input_features": f})[0].reshape(-1)[0])
                return out if 0 <= out <= 1 else 1 / (1 + np.exp(-out))

            self.memo[key] = timed(self.cost, run)
        return self.memo[key]


class Lexical:
    name = "lexical_base.en"

    def __init__(self):
        from faster_whisper import WhisperModel
        self.model = WhisperModel("base.en", device="cpu", compute_type="int8", cpu_threads=4)
        self.cost, self.memo = Cost(), {}

    def transcript(self, samples, start, end):
        key = (id(samples), start, end)
        if key not in self.memo:
            audio = samples[start:end].astype(np.float32) / 32768

            def run():
                segs, _ = self.model.transcribe(audio, language="en", beam_size=1, condition_on_previous_text=False,
                                                without_timestamps=True)
                return " ".join(s.text.strip() for s in segs).strip()

            self.memo[key] = timed(self.cost, run)
        return self.memo[key]


class SavaCurves:
    """Streaming SAVA over a whole timeline, one 40 ms push at a time, timing every push."""

    def __init__(self, threads):
        import torch
        from inworld import sava
        torch.set_num_threads(threads)
        self.sava, self.threads = sava, threads
        self.model = sava.load("inworld/sava")
        self.lag = self.model.lookahead_frames
        self.cost = Cost()
        self.curves = {}

    def run(self, tl):
        sv = self.sava
        session = sv.Session(self.model)
        speech, turn = [], []
        samples = tl["samples"].astype(np.float32) / 32768
        for i in range(0, len(samples), 640):
            chunk = samples[i:i + 640]
            if len(chunk) < 640:
                chunk = np.pad(chunk, (0, 640 - len(chunk)))
            frames, _ = timed(self.cost, lambda: session.push(chunk))
            speech.append(frames.speech)
            turn.append(frames.turn)
        frames = session.flush()
        speech.append(frames.speech)
        turn.append(frames.turn)
        speech, turn = np.concatenate(speech), np.concatenate(turn)
        self.curves[tl["id"]] = (speech, turn)
        return speech, turn

    def segments(self, tl, policy):
        sv = self.sava
        speech, turn = self.curves[tl["id"]]
        n = len(tl["samples"]) // 640 + 1
        seg = sv.segmenter.TurnSegmenter(policy, self.lag)
        frames = sv.streaming.Frames(first=0, speech=speech[:n + self.lag], turn=turn[:n + self.lag],
                                     turns=np.zeros((len(turn[:n + self.lag]), 1)))
        turns = seg.feed(frames) + seg.finish()
        return [dict(start=t.start * 640, end=min(t.end * 640, len(tl["samples"])), decision_ms=t.end * 40,
                     reason=t.reason) for t in turns if t.kept]

    def turn_prob(self, tl, t_samples):
        speech, turn = self.curves[tl["id"]]
        return float(turn[min(max(t_samples // 640 - 1, 0), len(turn) - 1)])


# ---------------------------------------------------------------- generic energy-gated replay
def replay(tl, min_silence_ms, grid_ms, decide):
    """expJ energy onset/quiet tracking; at grid points with >= min_silence_ms of quiet ask decide(start, t)
    -> (complete, compute_ms). Returns cuts with decision time = t + compute time."""
    samples = tl["samples"]
    cuts, start, streak, quiet, listening_from = [], None, 0, 0, 0
    for index in range(0, len(samples), FRAME):
        frame = samples[index:index + FRAME]
        active = voiced(frame.tobytes(), THR)
        t = index + len(frame)
        if start is None:
            streak = streak + 1 if active else 0
            if streak == START_FRAMES:
                start, quiet = max(listening_from, index - 5 * FRAME), 0
            continue
        quiet = 0 if active else quiet + 1
        q_ms = quiet * FRAME_MS
        if not quiet:
            continue
        t_ms = t * 1000 // RATE
        forced = q_ms >= BACKSTOP_MS
        complete, compute = False, 0.0
        if q_ms >= min_silence_ms and t_ms % grid_ms == 0 and not forced:
            complete, compute = decide(start, t)
        if complete or forced:
            cuts.append(dict(start=start, end=t, decision_ms=t_ms + (compute if complete else 0),
                             reason="detector" if complete else "backstop"))
            start, streak, quiet, listening_from = None, 0, 0, t
    if start is not None:
        cuts.append(dict(start=start, end=len(samples), decision_ms=len(samples) * 1000 // RATE, reason="end"))
    return cuts


# ---------------------------------------------------------------- scoring + latency
def evaluate(tl, cuts):
    segs = [(c["start"], c["end"]) for c in cuts]
    phrases = tl["phrases"]
    sc = expf.score(segs, phrases, tl["separate"])
    (ls, le), (rs, re_) = phrases
    boundary_ms = final_ms = None
    forced_final = False
    if tl["separate"] and not sc["missed_boundaries"]:
        left = [i for i, (a, b) in enumerate(segs) if 5 * max(0, min(le, b) - max(ls, a)) >= 4 * (le - ls)]
        boundary_ms = cuts[left[0]]["decision_ms"] - 1000 * le / RATE
    if cuts:
        last = cuts[-1]
        final_ms = last["decision_ms"] - 1000 * re_ / RATE
        forced_final = last["reason"] in ("silence", "backstop", "end")
    return sc, dict(boundary_ms=boundary_ms, final_ms=final_ms, forced_final=forced_final)


def aggregate(per):
    """per: list of (timeline, counter, latency). Totals and by gap."""
    def block(items):
        tot = Counter()
        for _, sc, _ in items:
            tot.update(sc)
        b = [l["boundary_ms"] for _, _, l in items if l["boundary_ms"] is not None]
        f = [l["final_ms"] for _, _, l in items if l["final_ms"] is not None and not l["forced_final"]]
        med = lambda v: round(statistics.median(v)) if v else None
        return dict(premature_cuts=tot["premature_cuts"], premature_opportunities=tot["premature_opportunities"],
                    missed_boundaries=tot["missed_boundaries"], boundary_opportunities=tot["boundary_opportunities"],
                    missed_phrases=tot["missed_phrases"], phrases=tot["phrases"],
                    boundary_latency_ms_median=med(b), boundary_latency_ms_max=round(max(b)) if b else None,
                    boundaries_split=len(b),
                    final_latency_ms_median=med(f), final_latency_ms_max=round(max(f)) if f else None,
                    final_decisions_by_detector=len(f), final_decisions_forced=sum(l["forced_final"] for _, _, l in items))
    out = block(per)
    out["by_gap"] = {str(g): block([x for x in per if x[0]["gap_ms"] == g]) for g in expf.GAPS_MS}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=1)
    args = ap.parse_args()
    t0 = time.time()
    tls = common.build_timelines(expf)
    for t in tls:
        t["fixture"] = "expF"
    cont = common.build_continuous(expf)
    for t in cont:
        t["fixture"] = "continuous"
    print("timelines", len(tls), "continuous", len(cont), flush=True)
    expf_tls, tls = tls, tls + cont
    models = common.PRIVATE / "hf" / "pipecat-ai_smart-turn-v3" / "smart-turn-v3.2-cpu.onnx"
    results, failures, configs = {}, {}, []

    def record(name, params, cuts_fn):
        per = []
        for tl in tls:
            sc, lat = evaluate(tl, cuts_fn(tl))
            per.append((tl, sc, lat))
        main_set = [x for x in per if x[0]["fixture"] == "expF"]
        cont_set = [x for x in per if x[0]["fixture"] == "continuous"]
        results[name] = dict(params=params, **aggregate(main_set), continuous_prosody=aggregate(cont_set))
        r, c = results[name], results[name]["continuous_prosody"]
        print(f"{name:52s} prem {r['premature_cuts']}/12 miss_b {r['missed_boundaries']}/12 miss_ph {r['missed_phrases']}/48 "
              f"b_lat {r['boundary_latency_ms_median']} f_lat {r['final_latency_ms_median']} forced {r['final_decisions_forced']} | "
              f"cont prem {c['premature_cuts']}/12 miss_b {c['missed_boundaries']}/12 b_lat {c['boundary_latency_ms_median']} f_lat {c['final_latency_ms_median']}", flush=True)

    # ---- sanity: reproduce expF scores with expF's own detectors
    repro = []
    for det in (expf.energy_segments, expf.silero_segments):
        for s in expf.SILENCES_MS:
            tot = Counter()
            for tl in expf_tls:
                tot.update(expf.score(list(det(tl["samples"], s)), tl["phrases"], tl["separate"]))
            repro.append(dict(detector=det.__name__, silence_ms=s, premature_cuts=tot["premature_cuts"],
                              missed_boundaries=tot["missed_boundaries"], missed_phrases=tot["missed_phrases"]))
    published = json.loads((common.EXPERIMENTS / "expF-recording-evaluation/boundaries/results.json").read_text())
    pub = {}
    for r in published:
        k = (r["detector"], r["silence_ms"])
        c = pub.setdefault(k, Counter())
        c.update({a: r[a] for a in ("premature_cuts", "missed_boundaries", "missed_phrases")})
    reproduces = all(all(pub[(r["detector"], r["silence_ms"])][a] == r[a] for a in
                         ("premature_cuts", "missed_boundaries", "missed_phrases")) for r in repro)
    print("expF reproduction", reproduces, repro, flush=True)

    # ---- silence-only controls (replay version for latency; Silero = expF segments + silence window)
    for s in (360, 850):
        record(f"energy_silence_{s}ms", dict(silence_ms=s), lambda tl, s=s: replay(tl, s, FRAME_MS, lambda a, b: (True, 0.0)))
        record(f"silero_silence_{s}ms", dict(silence_ms=s, note="expF segments; decision = segment end + silence window"),
               lambda tl, s=s: [dict(start=a, end=b, decision_ms=1000 * b / RATE + s, reason="detector")
                                for a, b in expf.silero_segments(tl["samples"], s)])
    # ---- SAVA
    sava = None
    try:
        sava = SavaCurves(args.threads)
        for tl in tls:
            sava.run(tl)
        from inworld import sava as sv
        for T in (0.5, 0.7, 0.9, 0.97):
            for m in (0, 200, 360):
                pol = sv.Policy(turn_threshold=T, min_silence_before_check_ms=m, pre_roll_ms=200, max_silence_ms=BACKSTOP_MS)
                record(f"sava_policy_T{T}_m{m}", dict(turn_threshold=T, min_silence_before_check_ms=m, max_silence_ms=BACKSTOP_MS,
                                                      speech_threshold=0.5, pre_roll_ms=200),
                       lambda tl, pol=pol: sava.segments(tl, pol))
        for T in (0.5, 0.7, 0.9):
            for s in (160, 360):
                record(f"energy_silence{s}_AND_sava_turn{T}", dict(turn_threshold=T, silence_ms=s, grid_ms=40),
                       lambda tl, T=T, s=s: replay(tl, s, 40, lambda a, b, tl=tl: (sava.turn_prob(tl, b) >= T, 0.0)))
        results_sava_cost = sava.cost.summary()
    except Exception as e:  # noqa: BLE001
        failures["sava"] = repr(e)
        results_sava_cost = None
        print("SAVA FAILED", repr(e), flush=True)
    # ---- Smart Turn
    st = None
    try:
        st = SmartTurn(models)
        for p in (0.5, 0.8):
            for s in (160, 360):
                record(f"energy_silence{s}_AND_smartturn{p}", dict(prob_threshold=p, silence_ms=s, grid_ms=100),
                       lambda tl, p=p, s=s: replay(tl, s, 100, lambda a, b, tl=tl: _st(st, tl, a, b, p)))
    except Exception as e:  # noqa: BLE001
        failures["smart_turn"] = repr(e)
        print("SMART TURN FAILED", repr(e), flush=True)
    # ---- Lexical
    lex = None
    transcripts = {}
    try:
        lex = Lexical()

        def lex_decide(tl, a, b):
            text, ms = lex.transcript(tl["samples"], a, b)
            transcripts.setdefault(tl["id"], {})[f"{a // 16}-{b // 16}ms"] = text
            return lexical_complete(text), ms

        for s in (160, 360):
            record(f"energy_silence{s}_AND_lexical", dict(silence_ms=s, grid_ms=200),
                   lambda tl, s=s: replay(tl, s, 200, lambda a, b, tl=tl: lex_decide(tl, a, b)))
        # ---- combinations (cheap detector first, short-circuit)
        if sava:
            for T in (0.7, 0.9):
                record(f"energy_silence160_AND_sava_turn{T}_AND_lexical", dict(turn_threshold=T, silence_ms=160, grid_ms=200),
                       lambda tl, T=T: replay(tl, 160, 200, lambda a, b, tl=tl: _and(
                           (sava.turn_prob(tl, b) >= T, 0.0), lambda: lex_decide(tl, a, b))))
        if st:
            record("energy_silence160_AND_smartturn0.5_AND_lexical", dict(prob_threshold=0.5, silence_ms=160, grid_ms=200),
                   lambda tl: replay(tl, 160, 200, lambda a, b, tl=tl: _and(_st(st, tl, a, b, 0.5), lambda: lex_decide(tl, a, b))))
        if sava and st:
            record("energy_silence160_AND_sava_turn0.7_AND_smartturn0.5", dict(silence_ms=160, grid_ms=200),
                   lambda tl: replay(tl, 160, 200, lambda a, b, tl=tl: _and(
                       (sava.turn_prob(tl, b) >= 0.7, 0.0), lambda: _st(st, tl, a, b, 0.5))))
    except Exception as e:  # noqa: BLE001
        failures["lexical"] = repr(e)
        print("LEXICAL FAILED", repr(e), flush=True)

    # ---- CPU cost per frame
    cost = {}
    if sava:
        cost[f"sava_push_per_40ms_frame_torch{args.threads}thread"] = results_sava_cost
    if st:
        cost["smart_turn_per_call"] = st.cost.summary()
        c = st.cost.summary()
        cost["smart_turn_per_40ms_frame_if_called_each_100ms_wall"] = round(c["wall_ms_per_call"] * 0.4, 2)
        a = np.pad(tls[0]["samples"][:64000].astype(np.float32) / 32768, (64000, 0))
        t_a = time.perf_counter()
        for _ in range(10):
            f = st.fe(a, sampling_rate=RATE, return_tensors="np", padding="max_length", max_length=128000, truncation=True,
                      do_normalize=True).input_features.astype(np.float32)
        t_b = time.perf_counter()
        for _ in range(10):
            st.session.run(None, {"input_features": f})
        t_c = time.perf_counter()
        cost["smart_turn_split_wall_ms"] = dict(features=round(100 * (t_b - t_a), 1), onnx=round(100 * (t_c - t_b), 1))
    if lex:
        cost["lexical_asr_per_call"] = lex.cost.summary()
    # energy frame
    frame = tls[0]["samples"][16000:16000 + FRAME]
    c0 = time.process_time()
    for _ in range(20000):
        voiced(frame.tobytes(), THR)
    cost["energy_gate_cpu_ms_per_20ms_frame"] = round(1e3 * (time.process_time() - c0) / 20000, 4)
    if sava:  # thread sensitivity on one timeline
        extra = {}
        for th in (1, 4):
            s2 = SavaCurves(th)
            s2.run(tls[0])
            extra[f"{th}_thread"] = s2.cost.summary()
        cost["sava_thread_sensitivity_one_timeline"] = extra

    out = dict(
        experiment="expM turn-taking endpointing", kind="timed software replay of synthetic SAPI audio (not human speech)",
        git_head=None, expf_reproduces=reproduces, expf_repro=repro, timelines=len(expf_tls), continuous_timelines=len(cont),
        timeline_audio_sha256_16=__import__("hashlib").sha256(b"".join(t["samples"].tobytes() for t in tls)).hexdigest()[:16],
        backstop_ms=BACKSTOP_MS,
        models=dict(
            sava=dict(repo="inworld/sava", revision="1beae7c1dd0df6b0f92030644fc905eb087dc6a0", safetensors_sha256_prefix="aa610ee9b5d3"),
            smart_turn=dict(repo="pipecat-ai/smart-turn-v3", revision="f766f81d3cfdf7737ac64aad813d91bbfd56bf93",
                            file="smart-turn-v3.2-cpu.onnx", sha256_prefix=common.sha(models) if models.exists() else None),
            whisper="faster-whisper base.en int8 cpu_threads=4"),
        environment=common.environment(), failures=failures, cost=cost, results=results,
        lexical_transcripts=transcripts, wall_seconds=round(time.time() - t0),
        command="research/.../turn-taking/endpointing.py --threads 1")
    common.merge_results("endpointing", out)
    print("done", round(time.time() - t0), "s", failures)


def _st(st, tl, a, b, p):
    prob, ms = st.prob(tl["samples"], a, b)
    return prob >= p, ms


def _and(first, second_fn):
    ok, ms = first
    if not ok:
        return False, ms
    ok2, ms2 = second_fn()
    return ok2, max(ms, ms2)


if __name__ == "__main__":
    main()
