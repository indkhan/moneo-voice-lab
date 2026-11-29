"""Aggregate streaming-replay series into results.json (aggregate numbers only; no text, clip or speaker names).

Reads private audio/experiments/expM/streaming-asr/{refs.json,series/*.json}. Proxy references: offline Parakeet Unified
int8 (A) and offline Whisper large-v3-turbo (B). Neither is a human transcript.
"""
import argparse, difflib, json
from collections import Counter
import numpy as np
from common import *


def words_of(text):
    return norm_text(text or "")


def wer_pair(h, r):
    return edit_distance(h, r), len(r)


def num_tokens(ws):
    return [w for w in ws if w in NUMBER_CURRENCY]


def pct(v, q):
    return float(np.percentile(v, q)) if len(v) else None


def stats(v):
    return {"n": len(v), "median": pct(v, 50), "p90": pct(v, 90)} if len(v) else {"n": 0, "median": None, "p90": None}


def anchor_words(row):
    out = []
    for text, t0, t1 in row.get("anchor_words", []):
        for w in norm_word(text):
            out.append((w, t0, t1))
    return out


def analyse_clip(r, ref):
    """Stability, lag and commit metrics for one replayed clip."""
    series = r["series"]
    ser = [(e[0], e[1], words_of(e[2]), words_of(e[3])) for e in series]
    F = ser[-1][2]
    out = {"n_final": len(F)}
    # stable time per final-word position, first shown time, and whether any earlier shown value differed
    stable = [None] * len(F); first_shown = [None] * len(F); revised = [False] * len(F)
    for k in range(len(F)):
        ok_from = None
        for i in range(len(ser) - 1, -1, -1):
            w = ser[i][2]
            if len(w) > k and w[k] == F[k]: ok_from = i
            else: break
        stable[k] = ser[ok_from][0] if ok_from is not None else None
        for t, a, w, c in ser:
            if len(w) > k:
                if first_shown[k] is None: first_shown[k] = t
                if w[k] != F[k]: revised[k] = True
    maxlen = max(len(s[2]) for s in ser)
    out["emitted_positions"] = maxlen
    out["revised_positions"] = sum(revised) + max(0, maxlen - len(F))
    churn = 0; prev = []
    for t, a, w, c in ser:
        churn += sum(1 for k in range(min(len(prev), len(w))) if prev[k] != w[k]) + max(0, len(prev) - len(w))
        prev = w
    out["churn"] = churn
    # local-agreement-2 commit: a word is committed once two consecutive partials share the prefix through it
    commit_len, la_commit = 0, [None] * len(F)
    prev = []
    for t, a, w, c in ser:
        lcp = 0
        while lcp < min(len(prev), len(w)) and prev[lcp] == w[lcp]: lcp += 1
        if t == ser[-1][0]: lcp = len(w)
        if lcp > commit_len:
            for k in range(commit_len, min(lcp, len(F))):
                la_commit[k] = (t, w[k] == F[k])
            commit_len = lcp
        prev = w
    # native committed text (append-only in the model's own policy)
    nat = [None] * len(F)
    for t, a, w, c in ser:
        for k in range(min(len(c), len(F))):
            if nat[k] is None: nat[k] = (t, c[k] == F[k])
    # anchor alignment (offline Parakeet word timestamps)
    anch = anchor_words(ref)
    lags = {"all": [], "num": []}; first_lags = {"all": [], "num": []}; la = {"num": [], "all": []}; natl = {"num": [], "all": []}
    la_wrong = {"num": [0, 0], "all": [0, 0]}; first_wrong = [0, 0]
    if anch and F:
        sm = difflib.SequenceMatcher(a=[a[0] for a in anch], b=F, autojunk=False)
        for blk in sm.get_matching_blocks():
            for d in range(blk.size):
                ai, k = blk.a + d, blk.b + d
                end = anch[ai][2]; isnum = F[k] in NUMBER_CURRENCY
                groups = ["all"] + (["num"] if isnum else [])
                for g in groups:
                    if stable[k] is not None: lags[g].append(stable[k] - end)
                    if first_shown[k] is not None: first_lags[g].append(first_shown[k] - end)
                    if la_commit[k] is not None:
                        la[g].append(la_commit[k][0] - end); la_wrong[g][1] += 1; la_wrong[g][0] += (not la_commit[k][1])
                    if nat[k] is not None: natl[g].append(nat[k][0] - end)
                if isnum:
                    first_wrong[1] += 1; first_wrong[0] += revised[k]
    out.update(lags=lags, first_lags=first_lags, la=la, la_wrong=la_wrong, natl=natl, num_revised=first_wrong,
               num_final=sum(1 for w in F if w in NUMBER_CURRENCY))
    out["partial_latency"] = [t - a for t, a, w, c in ser[:-1]]
    out["final_latency"] = r["final_emit"] - r["dur"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=HERE / "results.json")
    a = ap.parse_args()
    refs = json.loads((OUT / "refs.json").read_text(encoding="utf-8"))
    R = refs["clips"]
    results = {"meta": {k: refs["meta"][k] for k in ("stride", "max_s", "threads", "versions", "failures", "offline_rtf", "manifest_sha256")}, "candidates": {}}
    ids = list(R)
    A = {i: words_of(R[i].get("ref_parakeet_sherpa")) for i in ids}
    B = {i: words_of(R[i].get("ref_whisper_turbo")) for i in ids}
    have_B = all(R[i].get("ref_whisper_turbo") is not None for i in ids)
    cons = [i for i in ids if have_B and A[i] and edit_distance(A[i], B[i]) <= 0.10 * len(A[i])] if have_B else []
    results["meta"].update(clips=len(ids), audio_s=round(sum(R[i]["dur"] for i in ids), 1), ref_words=sum(len(A[i]) for i in ids),
                           consensus_clips=len(cons), consensus_audio_s=round(sum(R[i]["dur"] for i in cons), 1),
                           consensus_rule="clips where WER(A,B) <= 10%; A is the reference there", ref_clips_with_numbers=sum(1 for i in ids if num_tokens(A[i])))
    if have_B:
        e = sum(edit_distance(A[i], B[i]) for i in ids); n = sum(len(B[i]) for i in ids)
        results["meta"]["wer_A_vs_B"] = e / n
    # offline finals of each model against the proxies (context for how much disagreement is intrinsic)
    results["offline_vs_proxy"] = {}
    for key in ("own_parakeet-unified-en-0.6b", "own_nemotron-speech-streaming-en-0.6b", "own_nemotron-3.5-asr-streaming-0.6b", "own_moonshine-streaming-tiny", "own_moonshine-streaming-small", "own_moonshine-streaming-medium", "own_whisper_base"):
        if not all(key in R[i] for i in ids): continue
        H = {i: words_of(R[i][key]) for i in ids}
        results["offline_vs_proxy"][key] = {"wer_vs_A": sum(edit_distance(H[i], A[i]) for i in ids) / sum(len(A[i]) for i in ids),
                                           "wer_vs_B": sum(edit_distance(H[i], B[i]) for i in ids) / sum(len(B[i]) for i in ids) if have_B else None,
                                           "wer_vs_A_on_consensus": (sum(edit_distance(H[i], A[i]) for i in cons) / sum(len(A[i]) for i in cons)) if cons else None}
    own_key = {"pku": "own_parakeet-unified-en-0.6b", "nemotron_speech_stream": "own_nemotron-speech-streaming-en-0.6b", "nemotron_3.5_stream": "own_nemotron-3.5-asr-streaming-0.6b",
               "moonshine_tiny": "own_moonshine-streaming-tiny", "moonshine_small": "own_moonshine-streaming-small", "moonshine_medium": "own_moonshine-streaming-medium",
               "whisper_base": "own_whisper_base", "parakeet_sherpa": "ref_parakeet_sherpa"}
    for f in sorted((OUT / "series").glob("*.json")):
        d = json.loads(f.read_text(encoding="utf-8")); info, rows = d["info"], d["rows"]
        res = {"info": {k: v for k, v in info.items() if k != "candidate"}}
        if not rows:
            results["candidates"][f.stem] = res; continue
        ids_c = [i for i in ids if i in rows]
        okey = next((v for k, v in own_key.items() if f.stem.startswith(k)), None)
        H = {i: words_of(rows[i]["final"]) for i in ids_c}
        audio = sum(rows[i]["dur"] for i in ids_c)
        res["clips"] = len(ids_c)
        if "display_final" in rows[ids_c[0]]:
            Dd = {i: words_of(rows[i]["display_final"]) for i in ids_c}
            res["wer_display_view_vs_full_final"] = sum(edit_distance(Dd[i], H[i]) for i in ids_c) / max(1, sum(len(H[i]) for i in ids_c))
        res["rtf"] = sum(rows[i]["compute_s"] for i in ids_c) / audio
        res["mean_call_ms"] = 1000 * sum(rows[i]["compute_s"] for i in ids_c) / sum(rows[i]["n_calls"] for i in ids_c)
        res["max_call_ms"] = 1000 * max(rows[i]["max_call_s"] for i in ids_c)
        res["clips_final_after_audio_end_gt_2s"] = sum(1 for i in ids_c if rows[i]["final_emit"] - rows[i]["dur"] > 2.0)
        if okey and all(okey in R[i] for i in ids_c):
            O = {i: words_of(R[i][okey]) for i in ids_c}
            res["wer_vs_own_offline"] = sum(edit_distance(H[i], O[i]) for i in ids_c) / max(1, sum(len(O[i]) for i in ids_c))
        res["wer_vs_A"] = sum(edit_distance(H[i], A[i]) for i in ids_c) / sum(len(A[i]) for i in ids_c)
        if have_B: res["wer_vs_B"] = sum(edit_distance(H[i], B[i]) for i in ids_c) / sum(len(B[i]) for i in ids_c)
        cc = [i for i in cons if i in rows]
        if cc: res["wer_vs_consensus"] = sum(edit_distance(H[i], A[i]) for i in cc) / sum(len(A[i]) for i in cc)
        # number/currency agreement
        def numagree(refd, subset):
            exact = tot = 0; tp = fp = fn = 0
            for i in subset:
                rn, hn = num_tokens(refd[i]), num_tokens(H[i])
                if rn: tot += 1; exact += (rn == hn)
                c = Counter(rn) & Counter(hn); tp += sum(c.values()); fp += len(hn) - sum(c.values()); fn += len(rn) - sum(c.values())
            return {"clips_with_numbers": tot, "sequence_exact": exact / tot if tot else None, "token_recall": tp / (tp + fn) if tp + fn else None, "token_precision": tp / (tp + fp) if tp + fp else None}
        res["numbers_vs_A"] = numagree(A, ids_c)
        if have_B:
            res["numbers_vs_B"] = numagree(B, ids_c)
            res["numbers_vs_consensus"] = numagree(A, cc)
        if okey and all(okey in R[i] for i in ids_c):
            res["numbers_vs_own_offline"] = numagree({i: O[i] for i in ids_c}, ids_c)
        # stability and latency
        an = [analyse_clip(rows[i], R[i]) for i in ids_c]
        emitted = sum(x["emitted_positions"] for x in an); rev = sum(x["revised_positions"] for x in an)
        res["stability"] = {"words_revised_frac": rev / emitted, "churn_per_final_word": sum(x["churn"] for x in an) / max(1, sum(x["n_final"] for x in an))}
        cat = lambda key, g: [v for x in an for v in x[key][g]]
        res["lag_stable_all_s"] = stats(cat("lags", "all")); res["lag_stable_number_s"] = stats(cat("lags", "num"))
        res["lag_first_shown_all_s"] = stats(cat("first_lags", "all")); res["lag_first_shown_number_s"] = stats(cat("first_lags", "num"))
        res["lag_la2_commit_number_s"] = stats(cat("la", "num")); res["lag_la2_commit_all_s"] = stats(cat("la", "all"))
        res["lag_native_commit_number_s"] = stats(cat("natl", "num")); res["lag_native_commit_all_s"] = stats(cat("natl", "all"))
        nw = sum(x["la_wrong"]["num"][1] for x in an)
        res["la2_commit_wrong_number_frac"] = sum(x["la_wrong"]["num"][0] for x in an) / nw if nw else None
        nr = sum(x["num_revised"][1] for x in an)
        res["number_words_revised_frac"] = sum(x["num_revised"][0] for x in an) / nr if nr else None
        res["anchored_number_words"] = nw
        res["partial_latency_s"] = stats([v for x in an for v in x["partial_latency"]])
        res["final_latency_s"] = stats([x["final_latency"] for x in an])
        results["candidates"][f.stem] = res
    args_out = a.out
    args_out.write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(json.dumps(results, indent=1)[:6000])


if __name__ == "__main__":
    main()
