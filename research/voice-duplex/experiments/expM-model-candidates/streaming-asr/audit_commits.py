"""Audit LOG 33's commit claim using the retained train/dev traces. Print aggregates only."""

from collections import Counter
import json

from common import NUMBER_CURRENCY, OUT, norm_text


def financial(text):
    return [w for w in norm_text(text) if w in NUMBER_CURRENCY]


def audit(refs, traces):
    counts = Counter()
    for clip, trace in traces.items():
        row = refs[clip]
        a, b = (financial(row[k]) for k in ("ref_parakeet_sherpa", "ref_whisper_turbo"))
        hyp = financial(trace["final"])
        counts["clips"] += 1
        if a != b:
            counts["teachers_disagree"] += 1
            continue
        if a:
            counts["agreed_nonempty"] += 1
            counts["final_differs"] += a != hyp
        else:
            counts["agreed_empty"] += 1
            counts["extra_in_final"] += bool(hyp)
    return dict(sorted(counts.items()))


def check_counterexamples():
    from score import analyse_clip

    # A consistently wrong number never reaches the anchored-word denominator.
    wrong = "pay fifty euros"
    trace = dict(series=[[1, 1, wrong, ""], [2, 2, wrong, ""]], dur=2, final_emit=2)
    ref = dict(anchor_words=[("pay", 0, .2), ("fifteen", .2, .6), ("euros", .6, 1)])
    assert analyse_clip(trace, ref)["la_wrong"]["num"] == [0, 1]
    # An incorrect promise beyond final length also drops out of the old counter.
    trace["series"] = [[1, 1, "pay fifteen", ""], [2, 2, "pay fifteen now", ""], [3, 3, "pay", ""]]
    trace.update(dur=3, final_emit=3)
    assert analyse_clip(trace, dict(anchor_words=[("pay", 0, .2)]))["la_wrong"]["num"] == [0, 0]
    assert norm_text("€4.05") == norm_text("$4.5")


if __name__ == "__main__":
    check_counterexamples()
    refs = json.loads((OUT / "refs.json").read_text(encoding="utf-8"))["clips"]
    for stem in ("nemotron_3.5_stream", "pku_default", "whisper_base_prefix500", "parakeet_sherpa_prefix500"):
        data = json.loads((OUT / "series" / (stem + ".json")).read_text(encoding="utf-8"))
        if refs.keys() != data["rows"].keys():
            raise ValueError("Incomplete paired candidate")
        print(stem, audit(refs, data["rows"]))
