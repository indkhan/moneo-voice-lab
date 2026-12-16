"""Unit tests for the control (tagger+rules), challenger (LM+verifier), and legacy-regex interpreters."""

import unittest

from interpreter import (
    LMInterpreter,
    LegacyRegexInterpreter,
    RulesInterpreter,
    amounts,
    verify_proposal,
)


BASE_ONTOLOGY = {
    "categories": ("groceries", "transport"),
    "periods": ("October", "November"),
    "accounts": ("checking", "savings"),
    "currencies": ("EUR", "USD"),
    "default_currency": "EUR",
}


def make_ctx(tasks=(), *, clar=None, approval=None, ledger_version=0):
    return {
        "ontology": dict(BASE_ONTOLOGY),
        "ledger_version": ledger_version,
        "active_tasks": list(tasks),
        "recent_task_id": tasks[-1]["id"] if tasks else None,
        "focus_task_id": tasks[-1]["id"] if tasks else None,
        "pending_clarification": clar,
        "pending_approval": approval,
    }


class InterpreterTests(unittest.TestCase):
    def setUp(self):
        self.rules = RulesInterpreter()

    def test_money_parsing(self):
        self.assertEqual(amounts("Transfer fifty euros to savings."), [(5000, "EUR")])
        self.assertEqual(amounts("Log 52 euros and 40 cents for groceries"), [(5240, "EUR")])
        self.assertEqual(amounts("Send $18.20 to savings"), [(1820, "USD")])
        self.assertEqual(amounts("Move €40.50 from checking to savings"), [(4050, "EUR")])
        self.assertEqual(amounts("twenty five dollars and five cents"), [(2505, "USD")])

    def test_self_correction_within_single_utterance(self):
        ctx = make_ctx()
        act = self.rules.interpret("How much did I spend on groceries, sorry, transport in November?", ctx)
        self.assertEqual(act, {"kind": "read_spending", "category": "transport", "period": "November"})
        # Self-correction into an unknown entity must abstain, not fall back to groceries.
        act2 = self.rules.interpret("How much did I spend on groceries, sorry, crypto in November?", ctx)
        self.assertEqual(act2["kind"], "abstain")

    def test_explicit_vs_ambiguous_referent_correction(self):
        two_spend = [
            {"id": "groceries", "op": "sum_spending", "kind": "read",
             "slots": {"op": "sum_spending", "category": "groceries", "period": "November"}, "status": "pending"},
            {"id": "transport", "op": "sum_spending", "kind": "read",
             "slots": {"op": "sum_spending", "category": "transport", "period": "November"}, "status": "pending"},
        ]
        # Explicit referent: must target ONLY groceries, NOT cancel transport!
        act = self.rules.interpret("Sorry, I meant groceries in October.", make_ctx(two_spend))
        self.assertEqual(act, {"kind": "correct", "task_id": "groceries", "changes": {"period": "October"}})

        # Ambiguous referent: MUST clarify, NEVER guess transport!
        amb = self.rules.interpret("Actually, make that October.", make_ctx(two_spend))
        self.assertEqual(amb["kind"], "clarify")
        self.assertEqual(set(amb["candidates"]), {"groceries", "transport"})
        self.assertEqual(amb["pending_changes"], {"period": "October"})

        # Clarification resolution
        clar = {"pending_intent": "correct", "candidates": ["groceries", "transport"], "pending_changes": {"period": "October"}}
        resolved = self.rules.interpret("The groceries one.", make_ctx(two_spend, clar=clar))
        self.assertEqual(resolved, {"kind": "correct", "task_id": "groceries", "changes": {"period": "October"}})

        # Unambiguous when one task is spending and the other is balance
        mixed = [
            two_spend[0],
            {"id": "checking", "op": "get_balance", "kind": "read",
             "slots": {"op": "get_balance", "account": "checking"}, "status": "pending"},
        ]
        unamb = self.rules.interpret("Sorry, make that October.", make_ctx(mixed))
        self.assertEqual(unamb, {"kind": "correct", "task_id": "groceries", "changes": {"period": "October"}})

    def test_write_approval_blocks_backchannels_and_mismatches(self):
        prop = {
            "proposal_id": "p1_r1", "task_id": "write_1", "revision": 1, "op": "transfer",
            "slots": {"amount_cents": 5000, "currency": "EUR", "from_account": "checking", "to_account": "savings"},
            "ledger_version": 0, "state": "awaiting_approval",
        }
        ctx = make_ctx(approval=prop)
        for bc in ("Okay.", "Mm-hmm.", "Uh-huh.", "Yeah.", "Right.", "Got it.", "Sure."):
            with self.subTest(bc=bc):
                act = self.rules.interpret(bc, ctx)
                self.assertEqual(act["kind"], "backchannel")

        # Negation or mismatch must NOT approve
        self.assertEqual(self.rules.interpret("No, cancel that.", ctx)["kind"], "decline_write")
        self.assertEqual(self.rules.interpret("Yes, transfer 40 euros.", ctx)["kind"], "abstain")
        # Revision updates pending proposal
        rev = self.rules.interpret("Actually make it forty euros.", ctx)
        self.assertEqual(rev, {"kind": "correct", "task_id": "write_1", "changes": {"amount_cents": 4000, "currency": "EUR"}})
        # Explicit confirmation approves exact revision
        ok = self.rules.interpret("Yes, confirm.", ctx)
        self.assertEqual(ok["kind"], "approve_write")
        self.assertEqual(ok["proposal_id"], "p1_r1")
        self.assertEqual(ok["revision"], 1)

    def test_mandatory_abstention_on_unsupported_and_compound_read_write(self):
        ctx = make_ctx()
        for q in (
            "What is my bitcoin balance?",
            "How much did I spend on rent in December?",
            "What's the weather in Berlin?",
        ):
            with self.subTest(q=q):
                self.assertEqual(self.rules.interpret(q, ctx)["kind"], "abstain")
        # Compound read + write produces approval-gated write_request + safe read (never executes write directly)
        comp = self.rules.interpret(
            "Transfer fifty euros from checking to savings and show my savings balance.", ctx
        )
        self.assertEqual(comp["kind"], "compound")
        self.assertEqual([a["kind"] for a in comp["actions"]], ["write_request", "read_balance"])
        self.assertEqual(comp["actions"][0]["amount_cents"], 5000)
        self.assertEqual(comp["actions"][1]["account"], "savings")

    def test_verifier_catches_lm_hallucinations_and_ambiguity(self):
        two_spend = [
            {"id": "groceries", "op": "sum_spending", "kind": "read",
             "slots": {"op": "sum_spending", "category": "groceries", "period": "November"}, "status": "pending"},
            {"id": "transport", "op": "sum_spending", "kind": "read",
             "slots": {"op": "sum_spending", "category": "transport", "period": "November"}, "status": "pending"},
        ]
        # 1. Hallucinated category rejected -> abstain (no silent fallback!)
        act, ok, _ = verify_proposal(
            {"kind": "read_spending", "category": "groceries", "period": "November"},
            "What is my bitcoin balance?",
            make_ctx(),
        )
        self.assertFalse(ok)
        self.assertEqual(act["kind"], "abstain")

        # 2. LM tries to guess referent across 2 open spending tasks -> verifier turns into clarify!
        act, ok, note = verify_proposal(
            {"kind": "correct", "task_id": "transport", "changes": {"period": "October"}},
            "Actually make that October.",
            make_ctx(two_spend),
        )
        self.assertTrue(ok)
        self.assertEqual(act["kind"], "clarify")
        self.assertEqual(note, "clarified_ambiguous_referent")

        # 3. LM tries to approve write on backchannel "Okay." -> blocked!
        prop = {
            "proposal_id": "p1_r1", "task_id": "write_1", "revision": 1, "op": "transfer",
            "slots": {"amount_cents": 5000, "currency": "EUR", "from_account": "checking", "to_account": "savings"},
            "ledger_version": 0, "state": "awaiting_approval",
        }
        act, ok, _ = verify_proposal({"kind": "approve_write"}, "Okay.", make_ctx(approval=prop))
        self.assertFalse(ok)
        self.assertEqual(act["kind"], "backchannel")

        # 4. LM tries to smuggle an invented amount in chat -> rejected or sanitized
        act, ok, _ = verify_proposal(
            {"kind": "chat", "reply": "Your balance is 999 euros."},
            "Thanks!",
            make_ctx(),
        )
        self.assertTrue(ok)
        self.assertNotIn("999", act["reply"])

        # 5. LMInterpreter with mock proposer tracks rejection honestly without hiding behind rules
        lm = LMInterpreter(proposer_fn=lambda text, ctx: {"kind": "read_balance", "account": "checking"})
        res = lm.interpret("What is my savings balance?", make_ctx())
        self.assertEqual(res["kind"], "abstain")
        self.assertEqual(lm.stats["rejected"], 1)
        self.assertEqual(lm.stats["accepted"], 0)

    def test_legacy_regex_historical_reference(self):
        legacy = LegacyRegexInterpreter()
        self.assertEqual(
            legacy.interpret("How much did I spend on groceries in November?", make_ctx()),
            {"kind": "read_spending", "category": "groceries", "period": "November"},
        )
        # Historical limitation: cannot understand corrections or paraphrases
        self.assertEqual(legacy.interpret("Sorry, make that October.", make_ctx())["kind"], "abstain")

    def test_f3_generalization_fixes(self):
        rules = RulesInterpreter()
        ont = {
            "categories": ("clothing", "dining", "books", "pharmacy", "coffee", "insurance", "subscriptions", "utilities"),
            "accounts": ("checking", "savings", "business"),
            "periods": ("June", "July", "August", "September", "October"),
            "currencies": ("EUR", "USD"),
            "default_currency": "EUR",
        }

        def ctx_with(tasks=None, ont_override=None):
            return {
                "ontology": ont_override or ont,
                "active_tasks": tasks or [],
                "pending_clarification": None,
                "pending_approval": None,
            }

        # 1. Negation polarity: "Make the clothing period July, not October." -> July, NOT October!
        tasks = [{"id": "clothing", "op": "sum_spending", "kind": "read", "slots": {"category": "clothing", "period": "October"}, "revision": 1, "status": "pending", "created_at": 0.0}]
        act = rules.interpret("Make the clothing period July, not October.", ctx_with(tasks))
        self.assertEqual(act, {"kind": "correct", "task_id": "clothing", "changes": {"period": "July"}})

        # 2. "Move that one back to July." -> ambiguous period edit (clarify), NEVER money transfer!
        tasks2 = [
            {"id": "subscriptions", "op": "sum_spending", "kind": "read", "slots": {"category": "subscriptions", "period": "August"}, "revision": 1, "status": "pending", "created_at": 0.0},
            {"id": "insurance", "op": "sum_spending", "kind": "read", "slots": {"category": "insurance", "period": "August"}, "revision": 1, "status": "pending", "created_at": 1.0},
        ]
        act2 = rules.interpret("Move that one back to July.", ctx_with(tasks2))
        self.assertEqual(act2["kind"], "clarify")
        self.assertEqual(act2["pending_changes"], {"period": "July"})

        # 3. Morphological singular/plural ("book" -> "books")
        act3 = rules.interpret("Check my book spending for September.", ctx_with())
        self.assertEqual(act3, {"kind": "read_spending", "category": "books", "period": "September"})

        # 4. Multi-intent merged turns (2 reads, correction + read, read + ambiguous edit)
        act4 = rules.interpret("I need my August insurance total plus my August coffee total whenever it is ready.", ctx_with())
        self.assertEqual(act4["kind"], "compound")
        self.assertEqual(
            act4["actions"],
            [
                {"kind": "read_spending", "category": "insurance", "period": "August"},
                {"kind": "read_spending", "category": "coffee", "period": "August"},
            ],
        )

        tasks_u = [{"id": "utilities", "op": "sum_spending", "kind": "read", "slots": {"category": "utilities", "period": "August"}, "revision": 1, "status": "pending", "created_at": 0.0}]
        act5 = rules.interpret("Actually check June for utilities, and what is sitting in my checking account?", ctx_with(tasks_u))
        self.assertEqual(act5["kind"], "compound")
        self.assertEqual(act5["actions"][0], {"kind": "correct", "task_id": "utilities", "changes": {"period": "June"}})
        self.assertEqual(act5["actions"][1], {"kind": "read_balance", "account": "checking"})

        # 5. Compound write+read with ASR split "from check into savings" or clipped leading verb
        act6 = rules.interpret("Send one hundred twenty five euros and fifty cents from check into savings and read my checking balance.", ctx_with())
        self.assertEqual(act6["kind"], "compound")
        self.assertEqual(act6["actions"][0]["kind"], "write_request")
        self.assertEqual(act6["actions"][0]["amount_cents"], 12550)
        self.assertEqual(act6["actions"][0]["from_account"], "checking")
        self.assertEqual(act6["actions"][0]["to_account"], "savings")
        self.assertEqual(act6["actions"][1], {"kind": "read_balance", "account": "checking"})

        act7 = rules.interpret("Seventy five euros from checking to savings and check my savings balance.", ctx_with())
        self.assertEqual(act7["kind"], "compound")
        self.assertEqual(act7["actions"][0]["amount_cents"], 7500)
        self.assertEqual(act7["actions"][1], {"kind": "read_balance", "account": "savings"})

        # 6. Empty-period ledger unsupported check (no double-space "I only have  in this sample ledger.")
        bal_only_ont = {"categories": (), "accounts": ("business",), "periods": (), "currencies": ("USD",), "default_currency": "USD"}
        act8 = rules.interpret("How much did I earn from stock since September?", ctx_with(ont_override=bal_only_ont))
        self.assertEqual(act8["kind"], "abstain")
        self.assertNotIn("  ", act8.get("speech", ""))

        # 7. Ledger-grounded phonetic merchant recovery (expT) + zero absent-entity hallucination
        merch_ont = {
            "categories": ("rewe", "rossmann", "edeka", "groceries"),
            "merchants": ("Rewe", "Rossmann", "Edeka"),
            "accounts": ("checking", "savings"),
            "periods": ("October", "November"),
            "currencies": ("EUR",),
            "default_currency": "EUR",
        }
        act_rewe = rules.interpret("How much did I spend at railway in October?", ctx_with(ont_override=merch_ont))
        self.assertEqual(act_rewe, {"kind": "read_spending", "category": "rewe", "period": "October"})
        act_absent = rules.interpret("How much did I spend at Ikea in October?", ctx_with(ont_override=merch_ont))
        self.assertEqual(act_absent["kind"], "abstain")


if __name__ == "__main__":
    unittest.main()
