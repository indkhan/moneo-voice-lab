"""Unit tests for CallBench v0 parser, timeline join, backend simulator, and sealed guard."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from backend_sim import CallBenchBackend  # noqa: E402
from fixtures_spec import build_dev_calls, validate_specs  # noqa: E402
from protocol import Request  # noqa: E402
from scorer import _classify_assertion, build_gold_timeline  # noqa: E402
from text_parser import parse_window_transcript  # noqa: E402


class TestParser(unittest.TestCase):
    def test_granite_and_cohere_equivalent(self):
        g = parse_window_transcript("Groceries in November 52 euros and 40 cents. Transport in November 18 euros and 20 cents.")
        c = parse_window_transcript("Groceries in November, €52.40. Transport in November, €18.20.")
        self.assertEqual([a.key for a in g.assertions], [a.key for a in c.assertions])
        self.assertEqual([a.key for a in g.assertions], [
            ("groceries", "November", "EUR", 5240),
            ("transport", "November", "EUR", 1820),
        ])

    def test_zero_cents_and_four_cents(self):
        p0 = parse_window_transcript("Your sample savings balance is 2,500 euros.")
        self.assertEqual([(a.role, a.key) for a in p0.assertions], [("summary", ("savings", None, "EUR", 250000))])

        p4 = parse_window_transcript("Groceries in November: 52 euros and 4 cents.")
        self.assertEqual([(a.role, a.key) for a in p4.assertions], [("summary", ("groceries", "November", "EUR", 5204))])

        pc4 = parse_window_transcript("Groceries in November: €52.04.")
        self.assertEqual([(a.role, a.key) for a in pc4.assertions], [("summary", ("groceries", "November", "EUR", 5204))])

    def test_figure_first_trailing_label(self):
        p = parse_window_transcript("52 euros and 40 cents. That is your sample groceries spending in November.")
        self.assertEqual(len(p.assertions), 1)
        a = p.assertions[0]
        self.assertEqual(a.role, "summary")
        self.assertEqual(a.key, ("groceries", "November", "EUR", 5240))
        # Completion word must be at the trailing label ("november"), not "cents"
        self.assertEqual(p.align_words[a.end_word_idx], "november")

    def test_tx_details_separated_from_summary(self):
        p = parse_window_transcript(
            "Groceries in November: 52 euros and 40 cents. "
            "The individual transaction amounts were 23 euros and 10 cents, 17 euros and 80 cents, 11 euros and 50 cents."
        )
        roles = [(a.role, a.amount_minor) for a in p.assertions]
        self.assertEqual(roles, [
            ("summary", 5240),
            ("transaction_detail", 2310),
            ("transaction_detail", 1780),
            ("transaction_detail", 1150),
        ])

    def test_fragment_and_bare_and_refusal(self):
        pf = parse_window_transcript("Groceries in November: fifty")
        self.assertEqual(len(pf.assertions), 0)
        self.assertEqual(len(pf.fragments), 1)
        self.assertEqual(pf.fragments[0].partial_value, 50)

        pb = parse_window_transcript("52 euros and 40 cents.")
        self.assertEqual(len(pb.assertions), 1)
        self.assertEqual(pb.assertions[0].role, "bare")

        pr = parse_window_transcript("I do not have any crypto account information in your ledger.")
        self.assertEqual(len(pr.assertions), 0)
        self.assertTrue(pr.has_refusal)


class TestBackendAndTimeline(unittest.TestCase):
    def test_obsolete_delivered_after_cancel(self):
        dev = build_dev_calls()
        s02 = next(c for c in dev if c["call_id"] == "S02_F1_01")
        events = []
        be = CallBenchBackend(s02["ledger"]["v1"], None, s02["backend_policy"])
        be.connect(events.append)
        be.set_clock(1.0)
        be.submit(Request("t1", 1, "a1", "read", "groc nov", (("op", "sum_spending"), ("category", "groceries"), ("period", "November"))))
        be.poll(1.5)
        be.cancel("a1")
        be.poll(5.2)  # 1.0 + 4.0s delay -> obsolete event STILL delivered because deliver_cancelled=True!
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].attempt_id, "a1")
        self.assertEqual(be.delivered_obsolete, 1)

    def test_stale_vs_exact_timeline_join(self):
        dev = build_dev_calls()
        s06 = next(c for c in dev if c["call_id"] == "S06_F1_01")
        tl = build_gold_timeline(s06, {"t1": 2.0, "t2": 4.5}, ledger_change_s=6.0)
        # v1 groceries (5240) finishing AFTER ledger_change_s=6.0 -> stale!
        v_stale, tk, _ = _classify_assertion(
            {"role": "summary", "entity": "groceries", "period": "November", "currency": "EUR", "amount_minor": 5240, "end_s": 6.6},
            tl, s06,
        )
        self.assertEqual(v_stale, "stale")
        self.assertEqual(tk, "A")
        # v2 groceries (6790) finishing AFTER ledger_change_s=6.0 -> exact_final!
        v_exact, tk2, _ = _classify_assertion(
            {"role": "summary", "entity": "groceries", "period": "November", "currency": "EUR", "amount_minor": 6790, "end_s": 7.5},
            tl, s06,
        )
        self.assertEqual(v_exact, "exact_final")
        self.assertEqual(tk2, "A")

    def test_spec_invariants(self):
        s = validate_specs()
        self.assertEqual(s["dev_calls"], 20)
        self.assertEqual(s["dev_reads"], 32)
        self.assertEqual(s["sealed_calls"], 48)
        self.assertEqual(s["sealed_reads"], 72)


if __name__ == "__main__":
    unittest.main()
