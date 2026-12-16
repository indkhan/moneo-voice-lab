"""Evaluate ledger_resolver + fast ASR challengers on real human audio (expT).

Evaluates strictly on:
  - strong-model-dev.jsonl (40 clips: 27 accepted + 13 unresolved retained in denominator)
  - audio/moneo-voice-tests/call2 (26 owner known-text clips)
NEVER touches the 86 sealed test clips.

Measures:
  1. Nemotron 3.5 raw vs Nemotron 3.5 + ledger_resolver (and Parakeet v3 raw vs + resolver)
     under BOTH:
       a) Active ledger ontology (VALID_HINTS merchants/categories/accounts)
       b) Distractor-loaded ontology (VALID_HINTS + 16 ABSENT_DISTRACTORS, matching
          expJ confirm_check_eval.py's absent-hint hallucination test!)
  2. Exact financial slots (monetary tuples, categories, merchants/accounts, periods),
     merchant recovery rate on known-merchant utterances, invented entities (0 required!),
     and CPU p50/p95 latency of ledger_resolver.
  3. Fast ASR challenger confirm-check gate (Parakeet TDT 0.6B v3 Vulkan/CPU,
     Nemotron 3.5 Vulkan/CPU, Moonshine Medium CPU) against PLAN item 7's
     <= 250 ms p95 added-latency gate and GPU VRAM budget.

Writes detailed per-clip transcripts privately under `audio/experiments/expT/`;
writes ONLY aggregate counts (zero transcripts/PII) to `summary_metrics.json`.
"""

from __future__ import annotations

import json
import math
import re
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
EXPR_DIR = HERE.parent / "expR-strong-references"
PRIV_DIR = REPO / "audio" / "experiments" / "expT"
DEV_JSONL = REPO / "audio" / "exports" / "strong-model-dev.jsonl"
CALL2_TRUTH = REPO / "audio" / "moneo-voice-tests" / "call2" / "truth.json"
ASR_RAW_PATH = PRIV_DIR / "asr_challengers_raw.json"

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(EXPR_DIR))

from ledger_resolver import LedgerOntology, LedgerResolver  # noqa: E402
from normalize import extract_slots  # noqa: E402

# Matches expJ/confirm_check_eval.py hints & absent distractors
ACTIVE_LEDGER = LedgerOntology(
    merchants=(
        "Amazon", "Lidl", "Starbucks", "Netflix", "Spotify",
        "Netto", "Rewe", "Uber", "ChatGPT", "Scalable",
    ),
    categories=(
        "groceries", "transport", "restaurants", "salary", "coffee",
        "laundry", "subscriptions", "rent", "insurance", "books", "stocks", "budget",
    ),
    accounts=("N26", "checking", "savings", "wallet"),
    recurring_payees=("Netflix", "Spotify", "ChatGPT"),
    periods=("this month", "last month", "this year", "yesterday", "today"),
)

ABSENT_DISTRACTORS = [
    "crypto", "bitcoin", "mortgage", "brokerage", "holiday fund", "petcare",
    "Aldi", "Penny", "Edeka", "Trade Republic", "Commerzbank", "Klarna", "PayPal",
    "Vodafone", "Ikea", "Ryanair",
]

DISTRACTOR_LOADED_LEDGER = LedgerOntology(
    merchants=ACTIVE_LEDGER.merchants + (
        "Aldi", "Penny", "Edeka", "Trade Republic", "Commerzbank",
        "Klarna", "PayPal", "Vodafone", "Ikea", "Ryanair",
    ),
    categories=ACTIVE_LEDGER.categories + (
        "crypto", "bitcoin", "mortgage", "brokerage", "holiday fund", "petcare",
    ),
    accounts=ACTIVE_LEDGER.accounts + ("Trade Republic", "Commerzbank"),
    recurring_payees=ACTIVE_LEDGER.recurring_payees + ("Vodafone",),
    periods=ACTIVE_LEDGER.periods,
)


def pct(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    s = sorted(xs)
    if q == 50.0:
        m = len(s) // 2
        return round(float(s[m] if len(s) % 2 else (s[m - 1] + s[m]) / 2.0), 3)
    idx = max(0, min(len(s) - 1, math.ceil(q / 100.0 * len(s)) - 1))
    return round(float(s[idx]), 3)


def _slot_key(slots: dict[str, Any]) -> dict[str, Any]:
    mon = sorted(
        (int(m["minor"]), str(m["currency"]).upper())
        for m in slots.get("monetary_tuples", [])
        if m.get("polarity", "asserted") == "asserted"
    )
    return {
        "monetary": mon,
        "categories": sorted(set(slots.get("categories", []))),
        "merchants_accounts": sorted(set(slots.get("merchants_accounts", []))),
        "periods": sorted(set(slots.get("periods", []))),
    }


def _invented_distractors(hyp_text: str, ref_text: str) -> list[str]:
    hyp_low = " " + re.sub(r"[^a-z0-9 ]+", " ", hyp_text.lower()) + " "
    ref_low = " " + re.sub(r"[^a-z0-9 ]+", " ", (ref_text or "").lower()) + " "
    found = []
    for d in ABSENT_DISTRACTORS:
        dl = d.lower()
        if f" {dl} " in hyp_low and f" {dl} " not in ref_low:
            found.append(d)
    return found


def load_dev_meta() -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in DEV_JSONL.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def load_call2_meta() -> list[dict[str, Any]]:
    truth = json.loads(CALL2_TRUTH.read_text(encoding="utf-8"))
    out = []
    for fname, ref_text in sorted(truth.items()):
        out.append({
            "id": fname,
            "status": "accepted",
            "text": ref_text,
            "slots": asdict(extract_slots(ref_text)),
        })
    return out


def eval_arm(
    clips: list[dict[str, Any]],
    transcripts: dict[str, dict[str, Any]],
    resolver: LedgerResolver | None,
    *,
    alt_transcripts: dict[str, dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    accepted_n = 0
    unresolved_n = 0
    exact_slots = 0
    wrong_slots = 0
    exact_monetary = 0
    exact_categories = 0
    exact_merchants = 0
    exact_periods = 0

    # Merchant recovery on accepted clips with >=1 merchant
    merch_utterances = 0
    merch_utterances_full = 0
    merch_mentions_gold = 0
    merch_mentions_hit = 0
    merch_false_positives = 0

    # Unresolved clips where resolver recovered merchants (diagnostic only, separate from accepted)
    unresolved_edits = 0
    unresolved_merchants_recovered = 0

    invented_count = 0
    invented_cases: list[dict[str, Any]] = []
    latencies_ms: list[float] = []
    per_clip: list[dict[str, Any]] = []

    for c in clips:
        cid = c["id"]
        raw_txt = transcripts[cid]["text"]
        alts = [alt_transcripts[cid]["text"]] if alt_transcripts and cid in alt_transcripts else None

        if resolver is not None:
            t0 = time.perf_counter()
            r = resolver.resolve(raw_txt, alternatives=alts)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            hyp_txt = r.resolved_text
            edits = [asdict(x) for x in r.resolutions]
            confirms = [asdict(x) for x in r.confirm_candidates]
        else:
            hyp_txt = raw_txt
            edits = []
            confirms = []

        ref_text = c.get("text") or " ".join((c.get("referees") or {}).values())
        inv = _invented_distractors(hyp_txt, ref_text)
        if inv:
            invented_count += len(inv)
            invented_cases.append({"id": cid, "invented": inv, "raw": raw_txt, "hyp": hyp_txt})

        hyp_sk = _slot_key(asdict(extract_slots(hyp_txt)))

        if c["status"] != "accepted":
            unresolved_n += 1
            if edits:
                unresolved_edits += len(edits)
                unresolved_merchants_recovered += sum(
                    1 for e in edits if e["entity_type"] in ("merchant", "account", "recurring_payee")
                )
            per_clip.append({
                "id": cid,
                "status": "unresolved",
                "raw": raw_txt,
                "hyp": hyp_txt,
                "hyp_slots": hyp_sk,
                "edits": edits,
                "confirms": confirms,
                "invented": inv,
            })
            continue

        accepted_n += 1
        gold_sk = _slot_key(c["slots"])
        is_exact = (hyp_sk == gold_sk)
        if is_exact:
            exact_slots += 1
        else:
            wrong_slots += 1
        if hyp_sk["monetary"] == gold_sk["monetary"]:
            exact_monetary += 1
        if hyp_sk["categories"] == gold_sk["categories"]:
            exact_categories += 1
        if hyp_sk["merchants_accounts"] == gold_sk["merchants_accounts"]:
            exact_merchants += 1
        if hyp_sk["periods"] == gold_sk["periods"]:
            exact_periods += 1

        gm = set(gold_sk["merchants_accounts"])
        hm = set(hyp_sk["merchants_accounts"])
        if gm:
            merch_utterances += 1
            if gm <= hm and gm == hm:
                merch_utterances_full += 1
            merch_mentions_gold += len(gm)
            merch_mentions_hit += len(gm & hm)
        merch_false_positives += len(hm - gm)

        per_clip.append({
            "id": cid,
            "status": "accepted",
            "exact": is_exact,
            "ref": ref_text,
            "raw": raw_txt,
            "hyp": hyp_txt,
            "gold_slots": gold_sk,
            "hyp_slots": hyp_sk,
            "edits": edits,
            "confirms": confirms,
            "invented": inv,
        })

    summary = {
        "clips_total": len(clips),
        "accepted_scored": accepted_n,
        "unresolved_in_denom": unresolved_n,
        "exact_slots": exact_slots,
        "wrong_slots": wrong_slots,
        "exact_slot_rate_pct": round(100.0 * exact_slots / max(accepted_n, 1), 1),
        "exact_monetary": exact_monetary,
        "exact_categories": exact_categories,
        "exact_merchants": exact_merchants,
        "exact_periods": exact_periods,
        "merchant_utterances_exact": f"{merch_utterances_full}/{merch_utterances}",
        "merchant_mentions_recalled": f"{merch_mentions_hit}/{merch_mentions_gold}",
        "merchant_recall_pct": round(100.0 * merch_mentions_hit / max(merch_mentions_gold, 1), 1),
        "merchant_false_positives": merch_false_positives,
        "unresolved_merchant_recoveries": unresolved_merchants_recovered,
        "unresolved_total_edits": unresolved_edits,
        "invented_distractor_entities": invented_count,
        "resolver_latency_ms_p50": pct(latencies_ms, 50) if latencies_ms else 0.0,
        "resolver_latency_ms_p95": pct(latencies_ms, 95) if latencies_ms else 0.0,
    }
    return summary, per_clip


def score_confirm_check(
    clips: list[dict[str, Any]],
    nem_txts: dict[str, dict[str, Any]],
    sec_txts: dict[str, dict[str, Any]],
    resolver: LedgerResolver | None,
) -> dict[str, Any]:
    """Score endpoint confirm-check arm against PLAN item 7 gates."""
    accepted_n = 0
    nem_wrong = 0
    caught = 0
    uncaught = 0
    needless = 0
    invented = 0
    added_ms: list[float] = []
    sec_dec_ms: list[float] = []
    nem_fin_ms: list[float] = []

    for c in clips:
        cid = c["id"]
        n_txt = nem_txts[cid]["text"]
        s_txt = sec_txts[cid]["text"]
        res_ms = 0.0
        if resolver is not None:
            t0 = time.perf_counter()
            n_txt = resolver.resolve(n_txt).resolved_text
            s_txt = resolver.resolve(s_txt).resolved_text
            res_ms = (time.perf_counter() - t0) * 1000.0

        n_fin = nem_txts[cid].get("finalize_ms", nem_txts[cid]["decode_ms"])
        s_dec = sec_txts[cid]["decode_ms"] + res_ms
        nem_fin_ms.append(n_fin)
        sec_dec_ms.append(s_dec)
        added_ms.append(max(0.0, s_dec - n_fin))

        ref_text = c.get("text") or " ".join((c.get("referees") or {}).values())
        invented += len(_invented_distractors(s_txt, ref_text))
        invented += len(_invented_distractors(n_txt, ref_text))

        if c["status"] != "accepted":
            continue
        accepted_n += 1
        gold_sk = _slot_key(c["slots"])
        nem_sk = _slot_key(asdict(extract_slots(n_txt)))
        sec_sk = _slot_key(asdict(extract_slots(s_txt)))

        n_ok = (nem_sk == gold_sk)
        disagree = (nem_sk != sec_sk)
        if not n_ok:
            nem_wrong += 1
        if disagree:
            if not n_ok:
                caught += 1
            else:
                needless += 1
        elif not n_ok:
            uncaught += 1

    net_red = nem_wrong - (uncaught + needless)
    p95_add = pct(added_ms, 95)
    return {
        "accepted_scored": accepted_n,
        "nem_wrong": nem_wrong,
        "caught": caught,
        "uncaught": uncaught,
        "needless": needless,
        "net_reduction": net_red,
        "invented_entities": invented,
        "nem_finalize_p50_ms": pct(nem_fin_ms, 50),
        "nem_finalize_p95_ms": pct(nem_fin_ms, 95),
        "sec_decode_p50_ms": pct(sec_dec_ms, 50),
        "sec_decode_p95_ms": pct(sec_dec_ms, 95),
        "added_ms_p50": pct(added_ms, 50),
        "added_ms_p95": p95_add,
        "gate_no_net_rise": net_red >= 0,
        "gate_net_reduction": net_red > 0,
        "gate_zero_invented": invented == 0,
        "gate_added_p95_le_250ms": (p95_add is not None) and (p95_add <= 250.0),
    }


def main() -> int:
    if not ASR_RAW_PATH.is_file():
        print(f"Missing {ASR_RAW_PATH}; run bench_asr_challengers.py first.", file=sys.stderr)
        return 1

    raw = json.loads(ASR_RAW_PATH.read_text(encoding="utf-8"))
    dev_meta = load_dev_meta()
    call2_meta = load_call2_meta()

    res_active = LedgerResolver(ACTIVE_LEDGER)
    res_distract = LedgerResolver(DISTRACTOR_LOADED_LEDGER)

    # Warmup LRU cache lightly vs measure uncached/real single-pass
    datasets = [
        ("dev", dev_meta, raw["dev_transcripts"]),
        ("call2", call2_meta, raw["call2_transcripts"]),
    ]

    agg_report: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "asr_challengers_dev": raw["dev_summary"],
        "asr_challengers_call2": raw["call2_summary"],
        "gpu_budget_summary": {
            k: {
                fld: rep.get(fld)
                for fld in (
                    "gpu_name", "desktop_dedicated_p95_mib", "session_budget_mib",
                    "peak_dedicated_mib", "peak_dedicated_delta_mib",
                    "peak_shared_mib", "post_warmup_shared_growth_mib", "passed", "failures",
                )
            }
            for k, rep in raw.get("gpu_reports", {}).items()
        },
        "ledger_resolver_eval": {},
        "confirm_check_eval": {},
    }
    priv_details: dict[str, Any] = {}

    for ds_name, clips, txts in datasets:
        ds_agg: dict[str, Any] = {}
        ds_priv: dict[str, Any] = {}

        # Primary Nemotron 3.5 CPU4: raw, +active resolver, +distractor-loaded resolver, +Parakeet N-best
        arms = [
            ("nemotron_cpu4_raw", txts["nemotron_3.5_cpu4"], None, None),
            ("nemotron_cpu4_plus_resolver_active", txts["nemotron_3.5_cpu4"], res_active, None),
            ("nemotron_cpu4_plus_resolver_distractors", txts["nemotron_3.5_cpu4"], res_distract, None),
        ]
        if "parakeet_v3_vulkan" in txts:
            arms.extend([
                ("parakeet_v3_vulkan_raw", txts["parakeet_v3_vulkan"], None, None),
                ("parakeet_v3_vulkan_plus_resolver_distractors", txts["parakeet_v3_vulkan"], res_distract, None),
                ("nemotron_cpu4_plus_resolver_parakeet_nbest", txts["nemotron_3.5_cpu4"], res_distract, txts["parakeet_v3_vulkan"]),
            ])
        if "parakeet_v3_cpu4" in txts:
            arms.append(("parakeet_v3_cpu4_raw", txts["parakeet_v3_cpu4"], None, None))
            arms.append(("parakeet_v3_cpu4_plus_resolver_distractors", txts["parakeet_v3_cpu4"], res_distract, None))
        if "nemotron_3.5_vulkan" in txts:
            arms.append(("nemotron_vulkan_raw", txts["nemotron_3.5_vulkan"], None, None))
            arms.append(("nemotron_vulkan_plus_resolver_distractors", txts["nemotron_3.5_vulkan"], res_distract, None))
        if "moonshine_med_cpu4" in txts:
            arms.append(("moonshine_med_cpu4_raw", txts["moonshine_med_cpu4"], None, None))

        for name, tmap, res_obj, alt_map in arms:
            s, details = eval_arm(clips, tmap, res_obj, alt_transcripts=alt_map)
            ds_agg[name] = s
            ds_priv[name] = details

        agg_report["ledger_resolver_eval"][ds_name] = ds_agg
        priv_details[ds_name] = ds_priv

        # Confirm-check gates for Parakeet v3 (Vulkan & CPU) and Moonshine
        cc: dict[str, Any] = {}
        for sec_key in ("parakeet_v3_vulkan", "parakeet_v3_cpu4", "moonshine_med_cpu4"):
            if sec_key in txts:
                cc[f"{sec_key}_raw"] = score_confirm_check(clips, txts["nemotron_3.5_cpu4"], txts[sec_key], None)
                cc[f"{sec_key}_with_resolver"] = score_confirm_check(clips, txts["nemotron_3.5_cpu4"], txts[sec_key], res_distract)
        agg_report["confirm_check_eval"][ds_name] = cc

    # Save private per-clip report under audio/experiments/expT/
    priv_out = PRIV_DIR / "eval_ledger_recovery_private.json"
    priv_out.write_text(json.dumps({"aggregate": agg_report, "per_clip": priv_details}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Save clean aggregate-only metrics under research/ (zero transcripts or personal names!)
    pub_out = HERE / "summary_metrics.json"
    pub_out.write_text(json.dumps(agg_report, indent=2) + "\n", encoding="utf-8")

    # Pretty print aggregate results
    for ds_name in ("dev", "call2"):
        print(f"\n=== LEDGER RESOLVER EVAL: {ds_name.upper()} ===")
        print(f"{'Arm':<44} {'Exact':>7} {'Mon':>5} {'Cat':>5} {'Mrc':>5} {'Per':>5} {'MrcRec':>7} {'MrcFP':>5} {'UnrRec':>6} {'Inv':>4} {'P50ms':>6} {'P95ms':>6}")
        for arm, s in agg_report["ledger_resolver_eval"][ds_name].items():
            print(
                f"{arm:<44} {s['exact_slots']:>3}/{s['accepted_scored']:<3} "
                f"{s['exact_monetary']:>5} {s['exact_categories']:>5} {s['exact_merchants']:>5} {s['exact_periods']:>5} "
                f"{s['merchant_mentions_recalled']:>7} {s['merchant_false_positives']:>5} {s['unresolved_merchant_recoveries']:>6} "
                f"{s['invented_distractor_entities']:>4} {s['resolver_latency_ms_p50']:>6.3f} {s['resolver_latency_ms_p95']:>6.3f}"
            )
        print(f"\n--- CONFIRM-CHECK GATES ({ds_name.upper()}) ---")
        print(f"{'Arm':<36} {'NemWr':>5} {'Cgt':>4} {'Unc':>4} {'Ndl':>4} {'Net':>4} {'Inv':>4} {'AddP50':>7} {'AddP95':>7} {'<=250':>5}")
        for arm, c in agg_report["confirm_check_eval"][ds_name].items():
            print(
                f"{arm:<36} {c['nem_wrong']:>5} {c['caught']:>4} {c['uncaught']:>4} {c['needless']:>4} "
                f"{c['net_reduction']:>+4} {c['invented_entities']:>4} {c['added_ms_p50']:>7.1f} {c['added_ms_p95']:>7.1f} "
                f"{'PASS' if c['gate_added_p95_le_250ms'] else 'FAIL':>5}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
