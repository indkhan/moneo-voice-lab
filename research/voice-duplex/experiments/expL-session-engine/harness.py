"""Replays a tape of user utterances against an engine, backend and speaker.

Three kinds of user timing, each applied identically to every policy:
- `at`: a fixed time (scripted focused tapes).
- `gap`: after the caller's previous utterance; the caller also waits up to
  PATIENCE_MS for the assistant to stop talking, then talks anyway.
- `trigger`: relative to something the caller hears (the n-th figure, a clarification).
The realized user log, ledger change times and speaker log are all the scorer sees.
"""

from engine import Engine
from sim import Loop, SimBackend, Speaker

VAD_MS = 60.0
ENDPOINT_MS = 300.0
PATIENCE_MS = 4000.0


def run_episode(tape, policy, *, seed, backend_kw=None, until=1_200_000):
    loop = Loop()
    backend = SimBackend(loop, seed, **(backend_kw or {}))
    speaker = Speaker(loop)
    engine = Engine(loop, backend, speaker, policy)
    user_log, ledger_log = [], []
    state = {"figures": 0, "clarify": 0, "by_label": {}}
    reactive = [u for u in tape["utterances"] if u.get("trigger")]
    chain = [u for u in tape["utterances"] if not u.get("trigger") and "gap" in u]
    fired = set()

    def start(utt):
        t = loop.now
        entry = {**{k: v for k, v in utt.items() if k not in ("trigger", "partial")},
                 "start": t, "end": t + utt["dur"]}
        user_log.append(entry)
        loop.after(VAD_MS, engine.on_user_start, utt["id"], utt["kind"] == "backchannel")
        if utt.get("partial"):
            partial = {**utt, "slots": utt["partial"]["slots"]}
            loop.after(utt["dur"] * utt["partial"]["frac"], engine.on_user_partial, partial)
        loop.after(utt["dur"], engine.on_user_end, utt["id"])
        loop.after(utt["dur"] + ENDPOINT_MS, engine.on_user_final, dict(utt))

    def polite(utt, since):
        busy = speaker.speaking or any(u["end"] > loop.now for u in user_log)
        if busy and loop.now - since < PATIENCE_MS:
            loop.after(50, polite, utt, since)
            return
        start(utt)
        nxt = chain.index(utt) + 1
        if nxt < len(chain):
            due = loop.now + utt["dur"] + chain[nxt]["gap"]
            loop.at(due, polite, chain[nxt], due)

    def on_speaker(event, entry, figure):
        if event == "figure_start":
            state["figures"] += 1
            label = figure["meta"]["label"]
            state["by_label"][label] = state["by_label"].get(label, 0) + 1
            key = ("figure_start", state["figures"], label)
        elif event == "done" and entry["kind"] == "clarify":
            state["clarify"] += 1
            key = ("clarify", state["clarify"], None)
        else:
            return
        for utt in reactive:
            trig = utt["trigger"]
            if utt["id"] in fired or trig["on"] != key[0]:
                continue
            if trig.get("label") and trig["label"] != key[2]:
                continue
            count = state["by_label"][key[2]] if trig.get("label") else key[1]
            if trig.get("nth", 1) != count:
                continue
            fired.add(utt["id"])
            loop.after(trig.get("offset", 0), start, utt)

    speaker.listeners.append(on_speaker)
    for utt in tape["utterances"]:
        if not utt.get("trigger") and utt.get("at") is not None:
            loop.at(utt["at"], start, utt)
    if chain:
        loop.at(chain[0]["gap"], polite, chain[0], chain[0]["gap"])
    for t in tape.get("ledger_changes", ()):
        def change():
            ledger_log.append((loop.now, backend.ledger_version + 1))
            backend.change_ledger()
        loop.at(t, change)
    end = loop.run(until)
    speech_ms = sum((e["end"] if e["end"] is not None else e["start"]) - e["start"] for e in speaker.log)
    return {"user": user_log, "ledger": ledger_log, "speaker": speaker.log, "end": end,
            "speech_ms": speech_ms, "engine": dict(engine.stats),
            "backend": {"submitted": backend.submitted, "busy_ms": round(backend.busy_ms, 1)}}
