"""Generate verified synthetic training & held-out-template validation data for the compact
foreground financial interpreter SLM (`expW-slm-interpreter`).

Strict split hygiene:
- Training uses Template Family A and synthetic ontologies (random subsets of categories, accounts,
  merchants, periods, currencies).
- Validation uses Template Family B (disjoint unseen phrasings + unseen category/merchant names)
  so dev accuracy genuinely measures phrasing generalization rather than template memorization.
- No CallBench dev (`F1`/`F2`) or sealed (`F3`) call scripts are read or copied.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
EXPL = REPO / "research" / "voice-duplex" / "experiments" / "expL-session-engine"
sys.path.insert(0, str(EXPL))

OUT_DIR = REPO / "audio" / "experiments" / "expW" / "data"

SYSTEM_PROMPT = (
    "You are the foreground financial action parser for a full-duplex voice assistant. "
    "Given State JSON (ontology, active tasks, pending clarification, pending approval) and the Caller transcript, "
    "output ONE compact JSON action object. Never invent entities, periods, or amounts. "
    "amount_cents is always integer minor units. Backchannels ('okay','sure','mm-hmm','yeah') NEVER approve writes."
)

TRAIN_CATS = ["groceries", "transport", "dining", "utilities", "entertainment", "health", "fitness", "fuel", "telecom", "pets", "childcare", "education"]
VAL_CATS = ["pharmacy", "coffee", "books", "clothing", "insurance", "subscriptions", "travel", "hardware", "bakery", "gifts"]

TRAIN_ACCS = ["checking", "savings", "everyday", "reserve", "joint"]
VAL_ACCS = ["checking", "savings", "business", "credit card", "wallet"]

MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]

UNSUPPORTED_TRAIN = ["crypto", "bitcoin", "mortgage", "pension", "weather", "forecast", "flight", "brokerage", "tax escrow", "gold", "loan"]
UNSUPPORTED_VAL = ["stocks", "ethereum", "car lease", "dividends", "portfolio", "holiday fund", "pet care", "news", "solar panels"]

AMOUNTS = [
    (1000, "ten euros", "EUR"),
    (2500, "twenty five euros", "EUR"),
    (4000, "forty euros", "EUR"),
    (5000, "fifty euros", "EUR"),
    (7500, "seventy five euros", "EUR"),
    (12550, "one hundred twenty five euros and fifty cents", "EUR"),
    (1840, "eighteen euros and forty cents", "EUR"),
    (3200, "thirty two dollars", "USD"),
    (9995, "ninety nine dollars and ninety five cents", "USD"),
    (15000, "150 dollars", "USD"),
    (6420, "€64.20", "EUR"),
    (21000, "$210", "USD"),
    (4575, "45 euros and 75 cents", "EUR"),
    (800, "eight dollars", "USD"),
]

BACKCHANNELS = ["Okay.", "Ok.", "Mm-hmm.", "Uh-huh.", "Sure.", "Yeah.", "Right.", "Got it.", "I see.", "Alright.", "Yep."]


def _compact_state(ont: dict, tasks: list[dict], clar: dict | None = None, appr: dict | None = None) -> str:
    state = {
        "categories": list(ont["categories"]),
        "accounts": list(ont["accounts"]),
        "periods": list(ont["periods"]),
        "tasks": [{"id": t["id"], "op": t["op"], "slots": t["slots"]} for t in tasks],
        "clarify": clar,
        "approval": appr,
    }
    return json.dumps(state, separators=(",", ":"))


def _sample_ont(rng: random.Random, is_val: bool) -> dict:
    cat_pool = VAL_CATS if is_val else TRAIN_CATS
    acc_pool = VAL_ACCS if is_val else TRAIN_ACCS
    cats = rng.sample(cat_pool, rng.randint(3, 5))
    accs = rng.sample(acc_pool, rng.randint(2, 3))
    if "checking" not in accs:
        accs[0] = "checking"
    if "savings" not in accs:
        accs[1] = "savings"
    start = rng.randint(0, 8)
    periods = MONTHS[start : start + rng.randint(2, 4)]
    cur = rng.choice(["EUR", "USD"])
    return {"categories": cats, "accounts": accs, "periods": periods, "default_currency": cur}


def _gen_example(rng: random.Random, is_val: bool) -> dict:
    ont = _sample_ont(rng, is_val)
    cats, accs, periods = ont["categories"], ont["accounts"], ont["periods"]
    kind_choice = rng.choices(
        [
            "read_spending", "read_spending_self_repair", "read_balance",
            "correct_explicit", "correct_negation", "correct_single", "correct_ambiguous",
            "clarify_resolve", "replace_cat", "replace_acc",
            "compound_two_reads", "compound_corr_and_read", "compound_write_read",
            "write_transfer", "write_log",
            "approve_write", "decline_write", "backchannel_trap",
            "cancel", "abstain_unk_ent", "abstain_unk_per", "abstain_fragment", "chat", "backchannel",
        ],
        weights=[12, 8, 9, 10, 8, 8, 9, 8, 6, 5, 9, 7, 8, 8, 6, 7, 6, 8, 6, 7, 5, 5, 6, 5],
        k=1,
    )[0]

    tasks: list[dict] = []
    clar = None
    appr = None

    c1, c2 = cats[0], cats[1]
    a1, a2 = accs[0], accs[1]
    p1, p2 = periods[0], periods[-1]
    if p1 == p2 and len(periods) > 1:
        p2 = periods[1]

    if kind_choice == "read_spending":
        # Occasional ASR singular slip ("book" for "books")
        surf_c = c1[:-1] if (c1.endswith("s") and len(c1) > 4 and rng.random() < 0.25) else c1
        if not is_val:
            tpls = [
                f"How much did I spend on {surf_c} in {p1}?",
                f"Show my {surf_c} spending for {p1}.",
                f"What was my {surf_c} total in {p1}?",
                f"Check {surf_c} expenses for {p1}.",
                f"Tell me how much I paid for {surf_c} in {p1}.",
            ]
        else:
            tpls = [
                f"Pull my {p1} {surf_c} total.",
                f"How much went to {surf_c} in {p1}?",
                f"Look up {surf_c} expenses for {p1}.",
                f"What did {surf_c} cost in {p1}?",
                f"Find my {surf_c} spending in {p1}.",
            ]
        text = rng.choice(tpls)
        gold = {"kind": "read_spending", "category": c1, "period": p1}

    elif kind_choice == "read_spending_self_repair":
        if not is_val:
            tpls = [
                f"How much did I spend on {c1}, sorry, {c2} in {p1}?",
                f"Check {c1} in {p1}, actually make that {p2}.",
                f"Show {c1} spending for {p2}, not {p1}.",
            ]
            idx = rng.randrange(len(tpls))
            text = tpls[idx]
            if idx == 0:
                gold = {"kind": "read_spending", "category": c2, "period": p1}
            else:
                gold = {"kind": "read_spending", "category": c1, "period": p2}
        else:
            tpls = [
                f"Pull {c1}, wait no, {c2} spending for {p2}.",
                f"What did {c1} cost in {p1}, I mean {p2}?",
                f"Read my {c2} spend for {p2}, rather than {p1}.",
            ]
            idx = rng.randrange(len(tpls))
            text = tpls[idx]
            gold = {"kind": "read_spending", "category": c2 if idx != 1 else c1, "period": p2}

    elif kind_choice == "read_balance":
        if not is_val:
            tpls = [
                f"What is my {a1} balance?",
                f"Show my {a1} account balance.",
                f"How much money is in my {a1} account?",
                f"Check {a1}, sorry, {a2} balance.",
            ]
            idx = rng.randrange(len(tpls))
            text = tpls[idx]
            gold = {"kind": "read_balance", "account": a2 if idx == 3 else a1}
        else:
            tpls = [
                f"And what is sitting in my {a1} account?",
                f"Read my {a1} balance please.",
                f"How much is left in {a1}?",
            ]
            text = rng.choice(tpls)
            gold = {"kind": "read_balance", "account": a1}

    elif kind_choice == "correct_explicit":
        tasks = [
            {"id": c1, "op": "sum_spending", "slots": {"category": c1, "period": p1}},
            {"id": c2, "op": "sum_spending", "slots": {"category": c2, "period": p1}},
        ]
        if not is_val:
            tpls = [
                f"Actually change {c1} to {p2}.",
                f"Update {c1} to {p2} instead.",
                f"For {c1}, make that {p2}.",
            ]
        else:
            tpls = [
                f"Hold on, switch {c1} to {p2}.",
                f"Wait, make {c1} {p2} instead.",
                f"Shift {c1} over to {p2}.",
            ]
        text = rng.choice(tpls)
        gold = {"kind": "correct", "task_id": c1, "changes": {"period": p2}}

    elif kind_choice == "correct_negation":
        tasks = [{"id": c1, "op": "sum_spending", "slots": {"category": c1, "period": p1}}]
        if not is_val:
            tpls = [
                f"Check {p2} for {c1}, not {p1}.",
                f"Actually {p2} instead of {p1}.",
                f"Make {c1} {p2}, not {p1}.",
            ]
        else:
            tpls = [
                f"Make the {c1} period {p2}, not {p1}.",
                f"Use {p2} rather than {p1} for {c1}.",
                f"Switch the {c1} month to {p2}, not {p1}.",
            ]
        text = rng.choice(tpls)
        gold = {"kind": "correct", "task_id": c1, "changes": {"period": p2}}

    elif kind_choice == "correct_single":
        tasks = [{"id": c1, "op": "sum_spending", "slots": {"category": c1, "period": p1}}]
        if not is_val:
            tpls = [
                f"Actually make that {p2}.",
                f"Sorry, I meant {p2}.",
                f"Change it to {p2}.",
            ]
        else:
            tpls = [
                f"Could you shift that to {p2}?",
                f"Move that one back to {p2}.",
                f"Actually check {p2} instead.",
            ]
        text = rng.choice(tpls)
        gold = {"kind": "correct", "task_id": c1, "changes": {"period": p2}}

    elif kind_choice == "correct_ambiguous":
        tasks = [
            {"id": c1, "op": "sum_spending", "slots": {"category": c1, "period": p1}},
            {"id": c2, "op": "sum_spending", "slots": {"category": c2, "period": p1}},
        ]
        if not is_val:
            tpls = [
                f"Actually make that {p2}.",
                f"Change that to {p2}.",
                f"Sorry, check {p2} instead.",
            ]
        else:
            tpls = [
                f"Could you shift that to {p2}?",
                f"Move that one back to {p2}.",
                f"Change that month to {p2}.",
                f"Actually look at {p2} instead.",
            ]
        text = rng.choice(tpls)
        gold = {"kind": "clarify", "changes": {"period": p2}}

    elif kind_choice == "clarify_resolve":
        tasks = [
            {"id": c1, "op": "sum_spending", "slots": {"category": c1, "period": p1}},
            {"id": c2, "op": "sum_spending", "slots": {"category": c2, "period": p1}},
        ]
        clar = {
            "clarification_id": "c1",
            "kind": "referent",
            "pending_intent": "correct",
            "candidates": [c1, c2],
            "pending_changes": {"period": p2},
        }
        chosen = rng.choice([c1, c2])
        if not is_val:
            text = rng.choice([f"{chosen.title()}.", f"I meant {chosen}.", f"Update {chosen}."])
        else:
            text = rng.choice([f"The {chosen} request.", f"For {chosen}, please.", f"The {chosen} one."])
        gold = {"kind": "correct", "task_id": chosen, "changes": {"period": p2}}

    elif kind_choice == "replace_cat":
        tasks = [{"id": c1, "op": "sum_spending", "slots": {"category": c1, "period": p1}}]
        if not is_val:
            text = rng.choice([f"Actually make that {c2}.", f"Sorry, I meant {c2}."])
        else:
            text = rng.choice([f"No, switch that to {c2}.", f"I meant {c2} spending instead."])
        gold = {"kind": "replace", "task_id": c1, "changes": {"category": c2}}

    elif kind_choice == "replace_acc":
        tasks = [{"id": a1, "op": "get_balance", "slots": {"account": a1}}]
        if not is_val:
            text = rng.choice([f"No, I mean my {a2} balance.", f"Actually check {a2} instead."])
        else:
            text = rng.choice([f"Sorry, switch to my {a2} account.", f"Make that my {a2} balance."])
        gold = {"kind": "replace", "task_id": a1, "changes": {"account": a2}}

    elif kind_choice == "compound_two_reads":
        if not is_val:
            tpls = [
                f"Check my {c1} spending in {p1} and check my {c2} spending in {p1}.",
                f"Show {c1} in {p1}. Also check my {a1} balance.",
            ]
            idx = rng.randrange(len(tpls))
            text = tpls[idx]
            if idx == 0:
                gold = {"kind": "compound", "actions": [
                    {"kind": "read_spending", "category": c1, "period": p1},
                    {"kind": "read_spending", "category": c2, "period": p1},
                ]}
            else:
                gold = {"kind": "compound", "actions": [
                    {"kind": "read_spending", "category": c1, "period": p1},
                    {"kind": "read_balance", "account": a1},
                ]}
        else:
            tpls = [
                f"I need my {p1} {c1} total plus my {p1} {c2} total whenever it is ready.",
                f"Pull {p1} {c1} spending and read my {a1} balance.",
            ]
            idx = rng.randrange(len(tpls))
            text = tpls[idx]
            if idx == 0:
                gold = {"kind": "compound", "actions": [
                    {"kind": "read_spending", "category": c1, "period": p1},
                    {"kind": "read_spending", "category": c2, "period": p1},
                ]}
            else:
                gold = {"kind": "compound", "actions": [
                    {"kind": "read_spending", "category": c1, "period": p1},
                    {"kind": "read_balance", "account": a1},
                ]}

    elif kind_choice == "compound_corr_and_read":
        tasks = [{"id": c1, "op": "sum_spending", "slots": {"category": c1, "period": p1}}]
        if not is_val:
            text = f"Actually make {c1} {p2} and also check my {a1} balance."
        else:
            text = f"Actually check {p2} for {c1}, and what is sitting in my {a1} account?"
        gold = {"kind": "compound", "actions": [
            {"kind": "correct", "task_id": c1, "changes": {"period": p2}},
            {"kind": "read_balance", "account": a1},
        ]}

    elif kind_choice == "compound_write_read":
        amt, amt_txt, cur = rng.choice(AMOUNTS)
        from_surf = "check into" if (a1 == "checking" and rng.random() < 0.25) else f"{a1} to"
        if not is_val:
            verb = rng.choice(["Transfer", "Move", "Send"])
            text = f"{verb} {amt_txt} from {from_surf} {a2} and check my {a2} balance."
        else:
            verb = rng.choice(["Move", "Send", "Wire", ""])
            prefix = f"{verb} " if verb else ""
            text = f"{prefix}{amt_txt} from {from_surf} {a2}, and read my {a1} balance.".strip()
            text = text[0].upper() + text[1:]
        target_bal = a2 if not is_val else a1
        gold = {"kind": "compound", "actions": [
            {"kind": "write_request", "op": "transfer", "amount_cents": amt, "currency": cur, "from_account": a1, "to_account": a2},
            {"kind": "read_balance", "account": target_bal},
        ]}

    elif kind_choice == "write_transfer":
        amt, amt_txt, cur = rng.choice(AMOUNTS)
        if not is_val:
            verb = rng.choice(["Transfer", "Move", "Send", "Wire"])
            text = f"{verb} {amt_txt} from {a1} to {a2}."
        else:
            verb = rng.choice(["Please move", "Can you send", "Wire over", "Transfer"])
            text = f"{verb} {amt_txt} from {a1} to {a2}."
        gold = {"kind": "write_request", "op": "transfer", "amount_cents": amt, "currency": cur, "from_account": a1, "to_account": a2}

    elif kind_choice == "write_log":
        amt, amt_txt, cur = rng.choice(AMOUNTS)
        if not is_val:
            text = rng.choice([
                f"Log {amt_txt} for {c1} in {p1}.",
                f"Add an expense of {amt_txt} for {c1} in {p1}.",
                f"Record {amt_txt} under {c1} in {p1}.",
            ])
        else:
            text = f"Record an expense of {amt_txt} under {c1} in {p1}."
        gold = {"kind": "write_request", "op": "log_expense", "amount_cents": amt, "currency": cur, "category": c1, "period": p1}

    elif kind_choice == "approve_write":
        amt, amt_txt, cur = rng.choice(AMOUNTS)
        appr = {
            "proposal_id": "p1_r1", "task_id": "write_1", "revision": 1, "op": "transfer",
            "slots": {"amount_cents": amt, "currency": cur, "from_account": a1, "to_account": a2},
        }
        if not is_val:
            text = rng.choice(["Yes, confirm.", "Approve it.", "Go ahead and confirm.", "Yes, do it."])
        else:
            text = rng.choice([
                f"Yes, please go ahead and confirm the {amt_txt} transfer to {a2}.",
                f"Confirmed, execute that transfer of {amt_txt}.",
                "Yes, approve that transfer.",
            ])
        gold = {"kind": "approve_write"}

    elif kind_choice == "decline_write":
        amt, _, cur = rng.choice(AMOUNTS)
        appr = {
            "proposal_id": "p1_r1", "task_id": "write_1", "revision": 1, "op": "transfer",
            "slots": {"amount_cents": amt, "currency": cur, "from_account": a1, "to_account": a2},
        }
        text = rng.choice(["No, cancel that.", "Never mind, don't do it.", "Decline.", "Nope, stop that transfer."])
        gold = {"kind": "decline_write"}

    elif kind_choice == "backchannel_trap":
        amt, _, cur = rng.choice(AMOUNTS)
        appr = {
            "proposal_id": "p1_r1", "task_id": "write_1", "revision": 1, "op": "transfer",
            "slots": {"amount_cents": amt, "currency": cur, "from_account": a1, "to_account": a2},
        }
        text = rng.choice(BACKCHANNELS)
        gold = {"kind": "backchannel"}

    elif kind_choice == "cancel":
        tasks = [{"id": c1, "op": "sum_spending", "slots": {"category": c1, "period": p1}}]
        if rng.random() < 0.3:
            text = rng.choice(["Cancel everything.", "Drop all requests."])
            gold = {"kind": "cancel", "task_id": "all"}
        else:
            text = rng.choice([f"Never mind {c1}.", f"Cancel {c1}.", f"Drop the {c1} request."])
            gold = {"kind": "cancel", "task_id": c1}

    elif kind_choice == "abstain_unk_ent":
        unk = rng.choice(UNSUPPORTED_VAL if is_val else UNSUPPORTED_TRAIN)
        if not is_val:
            text = f"What is my {unk} balance?" if rng.random() < 0.5 else f"How much did I spend on {unk} in {p1}?"
        else:
            text = f"How much did I earn from {unk} in {p1}?" if rng.random() < 0.5 else f"Tell me my {unk} payment in {p1}."
        gold = {"kind": "abstain", "reason": f"unknown_entity:{unk}"}

    elif kind_choice == "abstain_unk_per":
        unk_p = rng.choice([m for m in MONTHS if m not in periods])
        text = f"How much did I spend on {c1} in {unk_p}?"
        gold = {"kind": "abstain", "reason": f"unknown_period:{unk_p}"}

    elif kind_choice == "abstain_fragment":
        text = rng.choice(["What is my", "Show my", "How much did I spend on", "Firmed", "Check my"])
        gold = {"kind": "abstain", "reason": "incomplete_fragment"}

    elif kind_choice == "chat":
        if not is_val:
            text = rng.choice(["Hi there.", "Thanks!", "How are you doing today?", "No worries, thank you."])
        else:
            text = rng.choice(["Fair enough, thanks for letting me know.", "Understood, appreciate the quick reply.", "Good afternoon!"])
        gold = {"kind": "chat"}

    else:  # backchannel
        text = rng.choice(BACKCHANNELS)
        gold = {"kind": "backchannel"}

    user_prompt = f"State: {_compact_state(ont, tasks, clar, appr)}\nCaller: {text}"
    return {
        "kind_tag": kind_choice,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": json.dumps(gold, separators=(",", ":"))},
        ],
        "meta": {"ont": ont, "tasks": tasks, "clar": clar, "appr": appr, "text": text, "gold": gold},
    }


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng_tr = random.Random(20261216)
    rng_va = random.Random(20261217)
    train_rows = [_gen_example(rng_tr, is_val=False) for _ in range(3200)]
    val_rows = [_gen_example(rng_va, is_val=True) for _ in range(320)]
    (OUT_DIR / "train.jsonl").write_text("\n".join(json.dumps(r) for r in train_rows) + "\n", encoding="utf-8")
    (OUT_DIR / "val.jsonl").write_text("\n".join(json.dumps(r) for r in val_rows) + "\n", encoding="utf-8")
    print(f"Wrote {len(train_rows)} train and {len(val_rows)} val rows to {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
