"""Unit tests for expL LiveSession and LedgerBackend."""

import unittest

from ledger_backend import LedgerBackend, SyntheticLedger, format_money
from live_session import LiveSession, SessionPolicy


class LedgerBackendAndLiveSessionTests(unittest.TestCase):
    def test_format_money_integer_cents(self):
        self.assertEqual(format_money(5240, "EUR"), "52 euros and 40 cents")
        self.assertEqual(format_money(5000, "EUR"), "50 euros")
        self.assertEqual(format_money(101, "USD"), "1 dollar and 1 cent")
        self.assertEqual(format_money(1820, "USD"), "18 dollars and 20 cents")

    def test_out_of_order_two_concurrent_tasks(self):
        backend = LedgerBackend(delays={"groceries": 4000, "transport": 200})
        session = LiveSession(backend)
        session.tick(0.0)
        session.apply_action({"kind": "read_spending", "category": "groceries", "period": "November"}, at=0.0, turn=1)
        session.apply_action({"kind": "read_spending", "category": "transport", "period": "November"}, at=0.5, turn=2)

        session.tick(1.0)
        first = session.next_speech(1.0)
        self.assertIsNotNone(first)
        self.assertEqual(first.task_id, "transport")
        self.assertEqual(first.result["cents"], 1820)
        session.on_speech_complete(first, at=2.0)

        self.assertIsNone(session.next_speech(2.0))
        session.tick(4.1)
        second = session.next_speech(4.1)
        self.assertIsNotNone(second)
        self.assertEqual(second.task_id, "groceries")
        self.assertEqual(second.result["cents"], 5240)
        session.on_speech_complete(second, at=5.0)
        self.assertFalse(session.has_pending_work())

    def test_correction_mid_read_fences_obsolete_event(self):
        # Backend still delivers cancelled attempt to stress-test the revision fence.
        backend = LedgerBackend(
            delays={("sum_spending", "groceries", "November"): 4000, ("sum_spending", "groceries", "October"): 500, "checking": 200},
            deliver_cancelled=True,
        )
        session = LiveSession(backend, SessionPolicy(revise_in_place=False))
        session.tick(0.0)
        session.apply_action({"kind": "read_spending", "category": "groceries", "period": "November"}, at=0.0, turn=1)
        session.apply_action({"kind": "correct", "task_id": "groceries", "changes": {"period": "October"}}, at=0.4, turn=2)
        session.apply_action({"kind": "read_balance", "account": "checking"}, at=0.6, turn=3)

        delivered = []
        for step in range(1, 300):
            t = step * 0.02
            session.tick(t)
            plan = session.next_speech(t)
            if plan is not None:
                self.assertTrue(session.is_speech_valid(plan))
                delivered.append((plan.task_id, plan.revision, plan.result["cents"]))
                session.on_speech_complete(plan, at=t + 0.01)

        self.assertEqual(sorted(delivered), [("checking", 1, 124560), ("groceries", 2, 4125)])
        self.assertEqual(backend.delivered_obsolete, 1)
        self.assertEqual(session.stats["fenced_results"], 1)

    def test_barge_in_does_not_cancel_tasks_and_redelivers_cut_result(self):
        backend = LedgerBackend(delays={"groceries": 200, "transport": 200})
        session = LiveSession(backend)
        session.tick(0.0)
        session.apply_action({"kind": "read_spending", "category": "groceries", "period": "November"}, at=0.0, turn=1)
        session.tick(0.3)
        plan_a = session.next_speech(0.3)
        self.assertEqual(plan_a.task_id, "groceries")

        # Barge in mid-answer to ask transport; groceries was cut before its figure completed.
        session.on_barge_in(0.5)
        session.on_speech_cut(plan_a, "barge", at=0.5, figure_heard=False)
        session.apply_action({"kind": "read_spending", "category": "transport", "period": "November"}, at=0.8, turn=2)
        session.tick(1.1)

        spoken = []
        while (p := session.next_speech(1.1)) is not None:
            spoken.append((p.task_id, p.result["cents"]))
            session.on_speech_complete(p, at=1.2)
        self.assertEqual(sorted(spoken), [("groceries", 5240), ("transport", 1820)])
        self.assertEqual(session.stats["redelivered"], 1)

    def test_ledger_advance_fences_in_flight_and_queued_speech(self):
        backend = LedgerBackend(delays={"checking": 2000})
        session = LiveSession(backend)
        session.tick(0.0)
        session.apply_action({"kind": "read_balance", "account": "checking"}, at=0.0, turn=1)
        # Advance ledger while rev 1 is in flight (snapshot captured at t=0 had 124560).
        session.tick(0.5)
        backend.notify_ledger_change(lambda l: l.update_balance("checking", 119_560), at=0.5)
        session.tick(0.5)
        # At t=2.1, the obsolete v0 snapshot arrives -> must be fenced and resubmitted!
        session.tick(2.1)
        self.assertIsNone(session.next_speech(2.1))
        self.assertEqual(session.stats["fenced_results"], 1)
        self.assertEqual(session.stats["resubmits_ledger"], 1)
        # At t=4.2, the fresh v1 snapshot arrives.
        session.tick(4.2)
        plan = session.next_speech(4.2)
        self.assertIsNotNone(plan)
        self.assertEqual(plan.result["cents"], 119_560)
        self.assertEqual(plan.ledger_version, 1)

    def test_write_requires_explicit_current_revision_approval(self):
        ledger = SyntheticLedger.default()
        backend = LedgerBackend(ledger, default_delay_ms=100)
        session = LiveSession(backend)
        session.tick(0.0)

        # Request write -> proposal only, zero executed writes.
        session.apply_action(
            {"kind": "write_request", "op": "transfer", "amount_cents": 5000,
             "currency": "EUR", "from_account": "checking", "to_account": "savings"},
            at=0.0, turn=1,
        )
        session.tick(0.5)
        self.assertEqual(len(ledger.executed_writes), 0)
        prompt = session.next_speech(0.5)
        self.assertEqual(prompt.kind, "approval_prompt")
        self.assertIn("50 euros", prompt.text)

        # Revise the proposal -> revision bumps to 2.
        session.apply_action(
            {"kind": "correct", "task_id": "write_1", "changes": {"amount_cents": 4000}},
            at=0.6, turn=2,
        )
        # Trying to approve revision 1 MUST fail!
        session.apply_action({"kind": "approve_write", "revision": 1}, at=0.7, turn=3)
        session.tick(1.0)
        self.assertEqual(len(ledger.executed_writes), 0)
        self.assertEqual(session.stats["rejected_approvals"], 1)

        # Approve current revision 2 -> executes exactly once and updates ledger.
        session.apply_action({"kind": "approve_write", "revision": 2}, at=1.1, turn=4)
        session.tick(1.3)
        self.assertEqual(len(ledger.executed_writes), 1)
        self.assertEqual(ledger.executed_writes[0]["amount_cents"], 4000)
        self.assertEqual(ledger.balances["checking"]["cents"], 120_560)
        self.assertEqual(ledger.balances["savings"]["cents"], 254_000)
        self.assertEqual(session.known_ledger, 1)

    def test_write_decline_executes_nothing(self):
        ledger = SyntheticLedger.default()
        backend = LedgerBackend(ledger, default_delay_ms=100)
        session = LiveSession(backend)
        session.tick(0.0)
        session.apply_action(
            {"kind": "write_request", "op": "transfer", "amount_cents": 5000,
             "currency": "EUR", "from_account": "checking", "to_account": "savings"},
            at=0.0, turn=1,
        )
        session.apply_action({"kind": "decline_write"}, at=0.2, turn=2)
        session.tick(0.5)
        self.assertEqual(len(ledger.executed_writes), 0)
        self.assertEqual(session.stats["declined_writes"], 1)
        self.assertIsNone(session.pending_approval)


if __name__ == "__main__":
    unittest.main()
