"""Scores what the caller heard against what the caller asked for.

Uses only the realized user log (with the caller's intended referents), the
ledger change times and the speaker log. Engine internals are never read.
"""

from statistics import median

from harness import ENDPOINT_MS
from sim import ledger_cents

RACE_MS = ENDPOINT_MS + 400.0      # a change this recent may still be in flight to the engine


def oracle(user_log):
    """Per-label list of (effective_ms, slots or None if cancelled)."""
    states, mentions, chats = {}, [], []

    def push(label, slots, t):
        states.setdefault(label, []).append((t, slots))
        if label in mentions:
            mentions.remove(label)
        mentions.append(label)

    def current(label):
        return states[label][-1][1] if label in states else None

    def last_slots(label):
        for _, slots in reversed(states.get(label, [])):
            if slots is not None:
                return slots
        return None

    for u in sorted(user_log, key=lambda u: u["end"]):
        t, kind = u["end"], u["kind"]
        ref = u.get("intended") or u.get("ref")
        if ref == "last":
            ref = mentions[-1] if mentions else None
        if kind == "request":
            if current(u["label"]) != u["slots"]:
                push(u["label"], dict(u["slots"]), t)
        elif kind == "correct" and ref in states:
            new = {**last_slots(ref), **u["changes"]}
            if current(ref) != new:
                push(ref, new, t)
        elif kind == "cancel" and ref in states and current(ref) is not None:
            push(ref, None, t)
        elif kind == "resume" and ref in states and current(ref) is None:
            push(ref, last_slots(ref), t)
        elif kind == "branch" and ref in states:
            push(u["label"], {**last_slots(ref), **u["changes"]}, t)
        elif kind == "cancel_all":
            for label in list(states):
                if current(label) is not None:
                    push(label, None, t)
        elif kind == "chat":
            chats.append(u)
        elif ref in states:
            if ref in mentions:
                mentions.remove(ref)
            mentions.append(ref)
    return states, chats


def version_at(ledger_log, t):
    v = 0
    for when, version in ledger_log:
        if when <= t:
            v = version
    return v


def classify(fig, states, ledger_log):
    meta = fig["meta"]
    label, t = meta["label"], fig["start"]
    history = states.get(label)
    if not history:
        return "wrong", None
    idx = max((i for i, (eff, _) in enumerate(history) if eff <= t), default=None)
    if idx is None:
        return "early", None

    def matches(slots, when):
        if slots is None or meta["category"] != slots["category"] or meta["period"] != slots["period"]:
            return False
        okay = {ledger_cents(slots["category"], slots["period"], version_at(ledger_log, w))
                for w in (when, when - RACE_MS)}
        return meta["cents"] in okay

    if matches(history[idx][1], t):
        return "correct", idx
    for j in range(idx - 1, -1, -1):
        if history[j + 1][0] > t - RACE_MS and matches(history[j][1], t):
            return "race", j
    if history[idx][1] is None:
        return "stale_cancelled", idx
    if any(s and s["category"] == meta["category"] and s["period"] == meta["period"]
           for _, s in history[:idx]):
        return "stale", idx
    return "wrong", idx


def overlap(a0, a1, b0, b1):
    return max(0.0, min(a1, b1) - max(a0, b0))


def score(run):
    states, chats = oracle(run["user"])
    heard = [f for e in run["speaker"] for f in e["figures"]]
    out = {"tasks": 0, "delivered": 0, "missed": 0, "cancelled_ok": 0, "latencies": [],
           "correct": 0, "race": 0, "stale": 0, "stale_cancelled": 0, "wrong": 0, "early": 0,
           "duplicates": 0, "repeats_requested": 0, "truncated": 0, "chats": len(chats), "chat_missed": 0, "chat_latencies": [],
           "talk_over_ms": 0.0}
    correct_by_state = {}
    for e in heard:
        if e["truncated"]:
            out["truncated"] += 1
        if not e["heard"]:
            continue
        verdict, idx = classify(e, states, run["ledger"])
        out[verdict] += 1
        if verdict == "correct":
            key = (e["meta"]["label"], idx)
            if key in correct_by_state:
                asked = any(u["kind"] == "status" and correct_by_state[key] <= u["end"] <= e["start"]
                            and (u.get("ref") == key[0]) for u in run["user"])
                out["repeats_requested" if asked else "duplicates"] += 1
            else:
                correct_by_state[key] = e["end"]
    for label, history in states.items():
        eff, final = history[-1]
        if final is None:
            out["cancelled_ok"] += 1
            continue
        out["tasks"] += 1
        heard_at = correct_by_state.get((label, len(history) - 1))
        if heard_at is None:
            out["missed"] += 1
        else:
            out["delivered"] += 1
            out["latencies"].append(heard_at - eff)
    for u in chats:
        replies = [e["start"] for e in run["speaker"] if e["kind"] == "reply"
                   and e["meta"].get("reply_to") == u["id"]]
        if replies:
            out["chat_latencies"].append(min(replies) - u["end"])
        else:
            out["chat_missed"] += 1
    talking = [u for u in run["user"] if u["kind"] != "backchannel"]
    for e in run["speaker"]:
        end = e["end"] if e["end"] is not None else e["start"]
        for u in talking:
            out["talk_over_ms"] += overlap(e["start"], end, u["start"], u["end"])
    return out


def pct(values, q):
    if not values:
        return None
    values = sorted(values)
    return round(values[min(len(values) - 1, int(q * len(values)))], 1)


def aggregate(scores, runs):
    keys = ("tasks", "delivered", "missed", "cancelled_ok", "correct", "race", "stale",
            "stale_cancelled", "wrong", "early", "duplicates", "repeats_requested", "truncated", "chats", "chat_missed")
    total = {k: sum(s[k] for s in scores) for k in keys}
    lat = [x for s in scores for x in s["latencies"]]
    chat = [x for s in scores for x in s["chat_latencies"]]
    total.update({
        "latency_median_ms": round(median(lat), 1) if lat else None,
        "latency_p95_ms": pct(lat, 0.95),
        "chat_median_ms": round(median(chat), 1) if chat else None,
        "chat_p95_ms": pct(chat, 0.95),
        "talk_over_ms": round(sum(s["talk_over_ms"] for s in scores), 1),
        "backend_attempts": sum(r["backend"]["submitted"] for r in runs),
        "backend_busy_s": round(sum(r["backend"]["busy_ms"] for r in runs) / 1000, 1),
        "barge_stops": sum(r["engine"]["barge_stops"] for r in runs),
        "engine_cancels": sum(r["engine"]["engine_cancels"] for r in runs),
        "clarifications": sum(r["engine"]["clarifications"] for r in runs),
        "reasked": sum(r["engine"]["reasked"] for r in runs),
        "speech_s": round(sum(r["speech_ms"] for r in runs) / 1000, 1),
    })
    return total
