"""Unit tests for expR normalization, slot extraction, and frozen agreement rules."""

import unittest

from normalize import (
    MonetaryTuple,
    audit_planted_error,
    evaluate_agreement,
    extract_slots,
    normalize_words,
)


class TestNormalizationAndSlots(unittest.TestCase):
    def test_word_and_digit_equivalence(self):
        self.assertEqual(
            normalize_words("I spent five euros at Lidl."),
            normalize_words("I spent 5 euros at Lidl"),
        )
        self.assertEqual(
            normalize_words("Add a hundred euros for Amazon."),
            normalize_words("Add 100 euros for Amazon."),
        )
        self.assertEqual(
            normalize_words("one thousand three hundred forty-three euros"),
            normalize_words("1,343 euros"),
        )
        self.assertEqual(
            normalize_words("one thousand three hundred and forty-three euros"),
            normalize_words("1343 euros"),
        )

    def test_monetary_formats(self):
        self.assertEqual(
            extract_slots("I spent five euros at Rewe for groceries.").monetary_tuples,
            (MonetaryTuple(500, "EUR", "asserted"),),
        )
        self.assertEqual(
            extract_slots("I just paid twelve euros fifty at Lidl.").monetary_tuples,
            (MonetaryTuple(1250, "EUR", "asserted"),),
        )
        self.assertEqual(
            extract_slots("I spent 1.50€ on laundry just now.").monetary_tuples,
            (MonetaryTuple(150, "EUR", "asserted"),),
        )
        self.assertEqual(
            extract_slots("Groceries in November: €52.40.").monetary_tuples,
            (MonetaryTuple(5240, "EUR", "asserted"),),
        )
        self.assertEqual(
            extract_slots("Please record a purchase of one pound and five pence at Amazon.").monetary_tuples,
            (MonetaryTuple(105, "GBP", "asserted"),),
        )
        self.assertEqual(
            extract_slots("Please log seventy cents, in US dollars, at Amazon.").monetary_tuples,
            (MonetaryTuple(70, "USD", "asserted"),),
        )
        self.assertEqual(
            extract_slots("Groceries in November: zero euros and ninety-five cents.").monetary_tuples,
            (MonetaryTuple(95, "EUR", "asserted"),),
        )

    def test_swapped_cents_distinguished(self):
        s1 = extract_slots("Groceries in November: twelve euros and five cents.")
        s2 = extract_slots("Groceries in November: twelve euros and fifty cents.")
        self.assertEqual(s1.monetary_tuples, (MonetaryTuple(1205, "EUR", "asserted"),))
        self.assertEqual(s2.monetary_tuples, (MonetaryTuple(1250, "EUR", "asserted"),))
        self.assertNotEqual(s1.monetary_tuples, s2.monetary_tuples)

    def test_cut_integer_distinguished_from_full(self):
        full = extract_slots("Groceries in November: fifty-two euros and forty cents.")
        cut = extract_slots("Groceries in November: fifty-two euros")
        self.assertEqual(full.monetary_tuples, (MonetaryTuple(5240, "EUR", "asserted"),))
        self.assertEqual(cut.monetary_tuples, (MonetaryTuple(5200, "EUR", "asserted"),))
        self.assertNotEqual(full.monetary_tuples, cut.monetary_tuples)

    def test_two_figures_order_preserved(self):
        s = extract_slots(
            "Groceries in November: fifty-two euros and forty cents. "
            "Transport in November: eighteen euros and twenty cents."
        )
        self.assertEqual(
            s.monetary_tuples,
            (MonetaryTuple(5240, "EUR", "asserted"), MonetaryTuple(1820, "EUR", "asserted")),
        )
        self.assertEqual(s.categories, ("groceries", "transport"))
        self.assertEqual(s.periods, ("november", "november"))

        s_multi = extract_slots("You spent twenty pounds at Amazon and ten dollars for Spotify.")
        self.assertEqual(
            s_multi.monetary_tuples,
            (MonetaryTuple(2000, "GBP", "asserted"), MonetaryTuple(1000, "USD", "asserted")),
        )
        self.assertEqual(s_multi.merchants_accounts, ("amazon", "spotify"))

    def test_corrections_and_polarity(self):
        s1 = extract_slots("Add twenty euros for Spotify, no, it's not twenty, it's twenty-four.")
        self.assertEqual(
            s1.monetary_tuples,
            (
                MonetaryTuple(2000, "EUR", "asserted"),
                MonetaryTuple(2000, "EUR", "negated"),
                MonetaryTuple(2400, "EUR", "asserted"),
            ),
        )
        self.assertTrue(s1.has_correction)
        self.assertTrue(s1.negated_or_cancelled)

        s2 = extract_slots("I paid fifteen euros at Netto, actually make that fifty.")
        self.assertEqual(
            s2.monetary_tuples,
            (MonetaryTuple(1500, "EUR", "asserted"), MonetaryTuple(5000, "EUR", "asserted")),
        )
        self.assertTrue(s2.has_correction)

    def test_non_money_numbers_not_spurious_money(self):
        s1 = extract_slots("How much did I spend on Amazon in the last thirty days?")
        self.assertEqual(s1.monetary_tuples, ())
        self.assertEqual(s1.periods, ("last_30_days",))

        s2 = extract_slots("How much is in my N26 account?")
        self.assertEqual(s2.monetary_tuples, ())
        self.assertEqual(s2.merchants_accounts, ("n26",))

        s3 = extract_slots("Split 75 percent for 2 people.")
        self.assertEqual(s3.monetary_tuples, ())
        self.assertEqual(s3.bare_numbers, (75, 2))

    def test_approval_and_cancel(self):
        s_cancel = extract_slots("Log eighteen euros at Starbucks. Never mind, cancel that.")
        self.assertEqual(s_cancel.approval_scope, "decline")
        self.assertTrue(s_cancel.negated_or_cancelled)

        s_ok = extract_slots("Yes, confirm the transfer of two hundred fifty euros to savings.")
        self.assertEqual(s_ok.approval_scope, "approve")
        self.assertEqual(s_ok.monetary_tuples, (MonetaryTuple(25000, "EUR", "asserted"),))

    def test_agreement_accepts_format_variants(self):
        res = evaluate_agreement(
            "I got my salary today, one thousand three hundred forty three euros, add that.",
            "I got my salary today, 1,343 euros, add that.",
        )
        self.assertTrue(res["accepted"])
        self.assertEqual(res["status"], "accepted")

    def test_agreement_rejects_unknown_entity_drift_even_on_long_clip(self):
        res = evaluate_agreement(
            "Hey I wanted to tell you that I spent five euros at railway for groceries and can you please add that now",
            "Hey I wanted to tell you that I spent five euros at Treve for groceries and can you please add that now",
        )
        self.assertFalse(res["accepted"])
        self.assertIn("entity_preposition_mismatch", res["reasons"])

    def test_agreement_rejects_empty_and_monetary_mismatch(self):
        self.assertFalse(evaluate_agreement("", "")["accepted"])
        self.assertFalse(evaluate_agreement("five euros", "")["accepted"])
        res = evaluate_agreement("I spent twelve euros and five cents.", "I spent twelve euros and fifty cents.")
        self.assertFalse(res["accepted"])
        self.assertIn("monetary_mismatch", res["reasons"])

    def test_planted_error_audit_catches_cut_and_wrong_entity(self):
        gold = {
            "monetary_tuples": [{"minor": 5240, "currency": "EUR", "polarity": "asserted"}],
            "categories": ["groceries"],
            "periods": ["november"],
        }
        cut_check = audit_planted_error(
            "Groceries in November: fifty-two euros",
            "Groceries in November: 52 euros",
            gold,
        )
        self.assertTrue(cut_check["detected"])
        self.assertIn("monetary_assertion_mismatch", cut_check["violations"])

        ent_check = audit_planted_error(
            "Transport in November: fifty-two euros and forty cents.",
            "Transport in November: 52 euros and 40 cents.",
            gold,
        )
        self.assertTrue(ent_check["detected"])
        self.assertIn("category_mismatch", ent_check["violations"])

        clean_check = audit_planted_error(
            "Groceries in November: fifty-two euros and forty cents.",
            "Groceries in November: 52 euros and 40 cents.",
            gold,
        )
        self.assertFalse(clean_check["detected"])


if __name__ == "__main__":
    unittest.main()
