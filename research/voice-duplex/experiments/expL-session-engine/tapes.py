"""Focused call tapes and a seeded generator of mixed calls.

Each utterance is what the listening layer would label after hearing it:
kind, referents and slots. `intended` records whom an ambiguous phrase meant;
only the scorer reads it.
"""

from random import Random

CATEGORIES = ("groceries", "dining", "rent", "travel", "transport", "utilities",
              "subscriptions", "insurance", "coffee", "clothing")
PERIODS = ("november", "october", "september", "last year", "this week")


def req(i, at, label, period, dur=1800, kind="read", partial=None):
    u = {"id": f"u{i}", "at": at, "dur": dur, "kind": "request", "label": label,
         "slots": {"category": label, "period": period}, "task_kind": kind}
    if partial:
        u["partial"] = {"frac": 0.5, "slots": {"category": label, "period": partial}}
    return u


def chat(i, at, dur=1400, **extra):
    return {"id": f"u{i}", "at": at, "dur": dur, "kind": "chat", **extra}


def act(i, at, kind, ref, dur=1200, **extra):
    return {"id": f"u{i}", "at": at, "dur": dur, "kind": kind, "ref": ref, **extra}


def on_figure(nth=1, label=None, offset=300):
    trig = {"on": "figure_start", "nth": nth, "offset": offset}
    if label:
        trig["label"] = label
    return trig


def focused():
    six = [req(i, 300 + 2100 * i, c, "november") for i, c in enumerate(CATEGORIES[:6])]
    return [
        {"name": "small_talk", "utterances": [chat(0, 300), chat(1, 3500), chat(2, 7000)]},
        {"name": "single_delegation", "utterances": [req(0, 300, "groceries", "november")]},
        {"name": "six_concurrent", "utterances": six},
        {"name": "six_with_small_talk", "utterances": six + [chat(10, 13_200), chat(11, 15_400)]},
        {"name": "out_of_order", "utterances": [
            req(0, 300, "travel", "last year", kind="investigate"),
            req(1, 2400, "coffee", "this week"), req(2, 4500, "rent", "october")]},
        {"name": "task_correction_in_flight", "utterances": [
            req(0, 300, "groceries", "november"), req(1, 2400, "dining", "november"),
            req(2, 4500, "rent", "november"),
            act(3, 6600, "correct", "dining", changes={"period": "october"})]},
        {"name": "correction_after_heard", "utterances": [
            req(0, 300, "groceries", "november"),
            act(1, None, "correct", "groceries", trigger=on_figure(1, offset=2500),
                changes={"period": "october"})]},
        {"name": "cancel_one_of_three", "utterances": [
            req(0, 300, "groceries", "november"), req(1, 2400, "travel", "last year", kind="investigate"),
            req(2, 4500, "rent", "november"), act(3, 6600, "cancel", "travel")]},
        {"name": "ambiguous_cancel", "utterances": [
            req(0, 300, "dining", "november", kind="investigate"),
            req(1, 2400, "travel", "november", kind="investigate"),
            act(2, 4500, "cancel", "ambiguous", candidates=["dining", "travel"], intended="dining"),
            act(3, None, "cancel", "dining", dur=900, trigger={"on": "clarify", "nth": 1, "offset": 400})]},
        {"name": "barge_stop_mid_figure", "utterances": [
            req(0, 300, "groceries", "november"), req(1, 2400, "dining", "november"),
            act(2, None, "stop", None, dur=700, trigger=on_figure(1, offset=300))]},
        {"name": "barge_correction_mid_figure", "utterances": [
            req(0, 300, "groceries", "november"), req(1, 2400, "dining", "november"),
            act(2, None, "correct", "groceries", dur=1300, trigger=on_figure(1, "groceries", 300),
                changes={"period": "october"})]},
        {"name": "barge_chat_mid_figure", "utterances": [
            req(0, 300, "groceries", "november"), req(1, 2400, "rent", "november"),
            chat(2, None, trigger=on_figure(1, offset=400))]},
        {"name": "backchannel_over_figures", "utterances": [
            req(0, 300, "groceries", "november"), req(1, 2400, "dining", "november"),
            {"id": "u2", "dur": 450, "kind": "backchannel", "trigger": on_figure(1, offset=200)},
            {"id": "u3", "dur": 450, "kind": "backchannel", "trigger": on_figure(2, offset=200)}]},
        {"name": "status_check", "utterances": [
            req(0, 300, "travel", "last year", kind="investigate"),
            act(1, 2600, "status", "travel", dur=1300)]},
        {"name": "cancel_then_resume", "utterances": [
            req(0, 300, "insurance", "last year", kind="investigate"),
            act(1, 2400, "cancel", "insurance"), act(2, 6000, "resume", "insurance")]},
        {"name": "branch", "utterances": [
            req(0, 300, "groceries", "november"),
            act(1, 2400, "branch", "groceries", label="groceries last year",
                changes={"period": "last year"})]},
        {"name": "ledger_change_in_flight", "ledger_changes": [2600], "utterances": [
            req(0, 300, "groceries", "november"), req(1, 1000, "dining", "november", dur=1200)]},
        {"name": "self_correction_within_request", "utterances": [
            req(0, 300, "groceries", "november", dur=2600, partial="october")]},
        {"name": "speculation_holds", "utterances": [
            req(0, 300, "groceries", "november", dur=2600, partial="november")]},
    ]


def generate(seed):
    """A mixed call: 1-6 tasks with chit-chat, corrections, cancels, branches and interruptions.

    Utterances carry a `gap` after the caller's previous utterance; the harness also waits
    (up to its patience) for the assistant to stop talking, as a polite caller would.
    Interruptions are keyed to figures the caller hears.
    """
    rng = Random(seed)
    n = rng.choice((1, 2, 3, 4, 5, 6, 6))
    labels = rng.sample(CATEGORIES, n)
    utts, i = [], 0

    def add(u, gap):
        u.pop("at", None)
        u["gap"] = gap
        utts.append(u)

    for k, label in enumerate(labels):
        period = rng.choice(PERIODS)
        partial = None
        if rng.random() < 0.4:
            partial = period if rng.random() < 0.6 else rng.choice([p for p in PERIODS if p != period])
        kind = "investigate" if rng.random() < 0.25 else "read"
        add(req(i, None, label, period, dur=rng.uniform(1500, 2600), kind=kind, partial=partial),
            300.0 if k == 0 else rng.uniform(400, 2200))
        i += 1
        if rng.random() < 0.35:
            add(chat(i, None, dur=rng.uniform(1100, 2000)), rng.uniform(400, 1500))
            i += 1
    live, cancelled, n_amb = list(labels), [], 0
    for _ in range(rng.randint(0, 4)):
        r = rng.random()
        d = rng.uniform(800, 1600)
        gap = rng.uniform(300, 2500)
        if r < 0.30 and live:
            add(act(i, None, "correct", rng.choice(live), dur=d, changes={"period": rng.choice(PERIODS)}), gap)
        elif r < 0.45 and live:
            target = rng.choice(live)
            live.remove(target)
            cancelled.append(target)
            add(act(i, None, "cancel", target, dur=d), gap)
        elif r < 0.55 and cancelled:
            target = cancelled.pop()
            live.append(target)
            add(act(i, None, "resume", target, dur=d), gap)
        elif r < 0.70 and live:
            add(act(i, None, "status", rng.choice(live), dur=d), gap)
        elif r < 0.80 and live:
            base = rng.choice(live)
            label = f"{base} last year"
            if label not in live:
                live.append(label)
                add(act(i, None, "branch", base, dur=d, label=label, changes={"period": "last year"}), gap)
        elif r < 0.90 and len(live) >= 2:
            a, b = rng.sample(live, 2)
            n_amb += 1
            add(act(i, None, "cancel", "ambiguous", dur=d, candidates=[a, b], intended=a), gap)
            i += 1
            utts.append(act(i, None, "cancel", a, dur=900,
                            trigger={"on": "clarify", "nth": n_amb, "offset": 400}))
            live.remove(a)
            cancelled.append(a)
        else:
            add(chat(i, None, dur=d), gap)
        i += 1
    for nth in range(1, 4):
        r = rng.random()
        offset = rng.uniform(100, 1200)
        if r < 0.20:
            utts.append(act(i, None, "stop", None, dur=rng.uniform(500, 900), trigger=on_figure(nth, offset=offset)))
        elif r < 0.35:
            utts.append(chat(i, None, dur=rng.uniform(900, 1500), trigger=on_figure(nth, offset=offset)))
        elif r < 0.60:
            utts.append({"id": f"u{i}", "dur": rng.uniform(300, 600), "kind": "backchannel",
                         "trigger": on_figure(nth, offset=offset)})
        elif r < 0.70 and live:
            target = rng.choice(live)
            utts.append(act(i, None, "correct", target, dur=rng.uniform(900, 1500),
                            trigger=on_figure(1, target, offset), changes={"period": rng.choice(PERIODS)}))
        i += 1
    ledger = [rng.uniform(1000, 15000)] if rng.random() < 0.2 else []
    return {"name": f"gen{seed}", "utterances": utts, "ledger_changes": ledger}
