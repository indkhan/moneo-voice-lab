"""Comprehensive unit tests for financial_verbalizer.py."""

from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from financial_verbalizer import (  # noqa: E402
    int_to_words,
    ordinal_day_to_words,
    verbalize,
    verbalize_financial_text,
    verbalize_money,
)


class TestIntToWords(unittest.TestCase):
    def test_small_and_tens(self) -> None:
        self.assertEqual(int_to_words(0), "zero")
        self.assertEqual(int_to_words(1), "one")
        self.assertEqual(int_to_words(13), "thirteen")
        self.assertEqual(int_to_words(16), "sixteen")
        self.assertEqual(int_to_words(20), "twenty")
        self.assertEqual(int_to_words(41), "forty one")
        self.assertEqual(int_to_words(52), "fifty two")
        self.assertEqual(int_to_words(91), "ninety one")
        self.assertEqual(int_to_words(99), "ninety nine")

    def test_zero_in_middle_hundreds_killers(self) -> None:
        # Exact figures that broke Gradium Phonon in LOG 53
        self.assertEqual(int_to_words(100), "one hundred")
        self.assertEqual(int_to_words(101), "one hundred one")
        self.assertEqual(int_to_words(101, include_and=True), "one hundred and one")
        self.assertEqual(int_to_words(130), "one hundred thirty")
        self.assertEqual(int_to_words(140), "one hundred forty")
        self.assertEqual(int_to_words(160), "one hundred sixty")
        self.assertEqual(int_to_words(160, include_and=True), "one hundred and sixty")
        self.assertEqual(int_to_words(180), "one hundred eighty")
        self.assertEqual(int_to_words(308), "three hundred eight")
        self.assertEqual(int_to_words(705), "seven hundred five")
        self.assertEqual(int_to_words(909), "nine hundred nine")

    def test_thousands_up_to_999999(self) -> None:
        self.assertEqual(int_to_words(1000), "one thousand")
        self.assertEqual(int_to_words(1005), "one thousand five")
        self.assertEqual(int_to_words(1005, include_and=True), "one thousand and five")
        self.assertEqual(int_to_words(1245), "one thousand two hundred forty five")
        self.assertEqual(int_to_words(1245, include_and=True), "one thousand two hundred and forty five")
        self.assertEqual(int_to_words(1820), "one thousand eight hundred twenty")
        self.assertEqual(int_to_words(2500), "two thousand five hundred")
        self.assertEqual(int_to_words(2550), "two thousand five hundred fifty")
        self.assertEqual(int_to_words(4200), "four thousand two hundred")
        self.assertEqual(int_to_words(10000), "ten thousand")
        self.assertEqual(int_to_words(100000), "one hundred thousand")
        self.assertEqual(
            int_to_words(999999),
            "nine hundred ninety nine thousand nine hundred ninety nine",
        )

    def test_negative_integers(self) -> None:
        self.assertEqual(int_to_words(-45), "minus forty five")
        self.assertEqual(int_to_words(-160), "minus one hundred sixty")


class TestVerbalizeMoney(unittest.TestCase):
    def test_eur_usd_gbp_singular_plural_and_zero_cents(self) -> None:
        self.assertEqual(verbalize_money(0, "EUR"), "zero euros")
        self.assertEqual(verbalize_money(100, "EUR"), "one euro")
        self.assertEqual(verbalize_money(101, "EUR"), "one euro and one cent")
        self.assertEqual(verbalize_money(50, "EUR"), "zero euros and fifty cents")
        self.assertEqual(verbalize_money(16016, "USD"), "one hundred sixty dollars and sixteen cents")
        self.assertEqual(verbalize_money(18080, "USD"), "one hundred eighty dollars and eighty cents")
        self.assertEqual(verbalize_money(13013, "USD"), "one hundred thirty dollars and thirteen cents")
        self.assertEqual(verbalize_money(14090, "EUR"), "one hundred forty euros and ninety cents")
        self.assertEqual(verbalize_money(182000, "USD"), "one thousand eight hundred twenty dollars")
        self.assertEqual(verbalize_money(420000, "EUR"), "four thousand two hundred euros")
        self.assertEqual(verbalize_money(70501, "GBP"), "seven hundred five pounds and one penny")
        self.assertEqual(verbalize_money(70512, "GBP"), "seven hundred five pounds and twelve pence")
        self.assertEqual(verbalize_money(100, "GBP"), "one pound")
        self.assertEqual(verbalize_money(-4550, "EUR"), "minus forty five euros and fifty cents")


class TestVerbalizeFinancialText(unittest.TestCase):
    def test_ledger_word_format_utterances(self) -> None:
        r = verbalize_financial_text("Groceries in November: 160 euros and 16 cents.")
        self.assertEqual(r.spoken_text, "Groceries in November: one hundred sixty euros and sixteen cents.")
        self.assertTrue(r.has_money)
        self.assertTrue(r.has_nonzero_cents)
        self.assertFalse(r.has_repair_prefix)
        self.assertEqual(len(r.spans), 1)
        sp = r.spans[0]
        self.assertEqual(sp.currency, "EUR")
        self.assertEqual(sp.amount_minor, 16016)
        self.assertEqual(sp.spoken_figure, "one hundred sixty euros and sixteen cents")
        self.assertEqual(r.spoken_text[sp.char_start:sp.char_end], sp.spoken_figure)
        words = r.spoken_text.split()
        self.assertEqual(words[sp.word_start], "one")
        self.assertEqual(words[sp.currency_word_idx], "euros")

    def test_symbol_and_comma_amounts(self) -> None:
        cases = [
            ("Utilities in October: $160.16.", "Utilities in October: one hundred sixty dollars and sixteen cents."),
            ("Utilities in November: $180.80.", "Utilities in November: one hundred eighty dollars and eighty cents."),
            ("Dining in November: $130.13.", "Dining in November: one hundred thirty dollars and thirteen cents."),
            ("Insurance in November: €140.90.", "Insurance in November: one hundred forty euros and ninety cents."),
            ("Checking balance: €1,245.60.", "Checking balance: one thousand two hundred forty five euros and sixty cents."),
            ("Checking balance: $1,820.", "Checking balance: one thousand eight hundred twenty dollars."),
            ("Savings balance: €4,200.", "Savings balance: four thousand two hundred euros."),
            ("Groceries in October: €41.25.", "Groceries in October: forty one euros and twenty five cents."),
            ("Groceries in November: €52.40.", "Groceries in November: fifty two euros and forty cents."),
            ("Coffee in October: $91.", "Coffee in October: ninety one dollars."),
            ("Savings balance: €2,550.", "Savings balance: two thousand five hundred fifty euros."),
            ("Travel in May: £705.01.", "Travel in May: seven hundred five pounds and one penny."),
            ("European comma: €52,40.", "European comma: fifty two euros and forty cents."),
            ("Suffix symbol: 52.40€.", "Suffix symbol: fifty two euros and forty cents."),
            ("ISO prefix: EUR 140.90.", "ISO prefix: one hundred forty euros and ninety cents."),
            ("ISO suffix: 140.90 EUR.", "ISO suffix: one hundred forty euros and ninety cents."),
        ]
        for raw, expected in cases:
            with self.subTest(raw=raw):
                out = verbalize(raw)
                self.assertEqual(out, expected)
                # Ensure zero raw digits remain
                self.assertIsNone(re.search(r"\d", out), f"Digits leaked in {out!r}")

    def test_negative_amounts(self) -> None:
        self.assertEqual(
            verbalize("Checking balance: -€45.50."),
            "Checking balance: minus forty five euros and fifty cents.",
        )
        self.assertEqual(
            verbalize("Checking balance: €-45.50."),
            "Checking balance: minus forty five euros and fifty cents.",
        )
        self.assertEqual(
            verbalize("Utilities in October: -$160.16."),
            "Utilities in October: minus one hundred sixty dollars and sixteen cents.",
        )
        r = verbalize_financial_text("Checking balance: minus 45 euros and 50 cents.")
        self.assertEqual(r.spoken_text, "Checking balance: minus forty five euros and fifty cents.")
        self.assertEqual(r.spans[0].amount_minor, -4550)
        self.assertTrue(r.spans[0].negative)

    def test_repair_prefixes_and_em_dash_cleanup(self) -> None:
        r1 = verbalize_financial_text("Sorry, Utilities in October: 160 dollars and 16 cents.")
        self.assertTrue(r1.has_repair_prefix)
        self.assertEqual(
            r1.spoken_text,
            "Sorry, Utilities in October: one hundred sixty dollars and sixteen cents.",
        )
        # Em-dash cleanup (LOG 53)
        r2 = verbalize_financial_text("Sorry, updated — Groceries in October: 41 euros and 25 cents.")
        self.assertTrue(r2.has_repair_prefix)
        self.assertNotIn("—", r2.spoken_text)
        self.assertEqual(
            r2.spoken_text,
            "Sorry, updated, Groceries in October: forty one euros and twenty five cents.",
        )

    def test_dates_and_months(self) -> None:
        self.assertEqual(ordinal_day_to_words(1), "first")
        self.assertEqual(ordinal_day_to_words(22), "twenty second")
        self.assertEqual(ordinal_day_to_words(31), "thirty first")
        self.assertEqual(
            verbalize("Payment on November 15: €52.40."),
            "Payment on November fifteenth: fifty two euros and forty cents.",
        )
        self.assertEqual(
            verbalize("Statement date 2026-11-05: $1,820."),
            "Statement date November fifth, two thousand twenty six: one thousand eight hundred twenty dollars.",
        )

    def test_include_and_style_toggle(self) -> None:
        out = verbalize("Utilities in October: $160.16.", include_and_in_hundreds=True)
        self.assertEqual(out, "Utilities in October: one hundred and sixty dollars and sixteen cents.")

    def test_replace_label_colon_preserves_span_offsets(self) -> None:
        r = verbalize_financial_text(
            "Sorry, Checking balance: 1245 euros and 60 cents.",
            include_and_in_hundreds=True,
            replace_label_colon=", ",
        )
        self.assertEqual(
            r.spoken_text,
            "Sorry, Checking balance, one thousand two hundred and forty five euros and sixty cents.",
        )
        self.assertEqual(len(r.spans), 1)
        sp = r.spans[0]
        self.assertEqual(r.spoken_text[sp.char_start:sp.char_end], sp.spoken_figure)
        words = r.spoken_text.split()
        self.assertEqual(words[sp.word_start], "one")
        self.assertEqual(words[sp.currency_word_idx], "euros")

        out_is = verbalize(
            "Checking balance: $1,820.",
            include_and_in_hundreds=True,
            replace_label_colon=" is ",
        )
        self.assertEqual(out_is, "Checking balance is one thousand eight hundred and twenty dollars.")

    def test_span_safe_hints_zero_vs_nonzero_cents(self) -> None:
        r_nz = verbalize_financial_text("Groceries in November: 52 euros and 40 cents.")
        hints_nz = r_nz.span_safe_hints()
        self.assertTrue(hints_nz["has_money"])
        self.assertTrue(hints_nz["has_nonzero_cents"])
        self.assertEqual(hints_nz["first_figure_word_idx"], 3)
        self.assertEqual(hints_nz["first_currency_word_idx"], 5)
        self.assertGreater(hints_nz["first_currency_start_frac"], hints_nz["first_figure_start_frac"])

        r_z = verbalize_financial_text("Checking balance: $1,820.")
        hints_z = r_z.span_safe_hints()
        self.assertTrue(hints_z["has_money"])
        self.assertFalse(hints_z["has_nonzero_cents"])
        self.assertEqual(r_z.spans[0].amount_minor, 182000)

    def test_non_money_utterance(self) -> None:
        r = verbalize_financial_text("Transfer complete.")
        self.assertEqual(r.spoken_text, "Transfer complete.")
        self.assertFalse(r.has_money)
        self.assertFalse(r.has_nonzero_cents)
        self.assertIsNone(r.first_figure_word_idx)
        self.assertIsNone(r.first_currency_word_idx)

    def test_roundtrip_compatibility_with_callbench_parser(self) -> None:
        """Verify verbalized outputs parse back to the exact gold minor units in expS text_parser."""
        exps_dir = HERE.parent / "expS-callbench"
        if not exps_dir.is_dir():
            self.skipTest("expS-callbench not present")
        sys.path.insert(0, str(exps_dir))
        from text_parser import parse_window_transcript

        samples = [
            ("Utilities in October: $160.16.", "utilities", "October", "USD", 16016),
            ("Utilities in November: $180.80.", "utilities", "November", "USD", 18080),
            ("Dining in November: $130.13.", "dining", "November", "USD", 13013),
            ("Insurance in November: €140.90.", "insurance", "November", "EUR", 14090),
            ("Checking balance: €1,245.60.", "checking", None, "EUR", 124560),
            ("Checking balance: $1,820.", "checking", None, "USD", 182000),
            ("Savings balance: €4,200.", "savings", None, "EUR", 420000),
            ("Sorry, Groceries in October: €41.25.", "groceries", "October", "EUR", 4125),
        ]
        for raw, ent, per, cur, minor in samples:
            for inc_and in (False, True):
                spoken = verbalize(raw, include_and_in_hundreds=inc_and)
                pw = parse_window_transcript(spoken)
                self.assertEqual(len(pw.assertions), 1, f"Expected 1 assertion for {spoken!r}, got {pw.assertions}")
                a = pw.assertions[0]
                self.assertEqual((a.entity, a.period, a.currency, a.amount_minor), (ent, per, cur, minor))


if __name__ == "__main__":
    unittest.main()
