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


if __name__ == "__main__":
    unittest.main()
