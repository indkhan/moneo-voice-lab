"""Comprehensive unit tests for ledger_resolver.py (expT).

Tests:
  - German/local merchant garblings (Rewe, Lidl, Netto, Aldi, Edeka, DM, Rossmann, Sparkasse)
  - Unseen synthetic merchants (Kaufland, Bäckerei Müller, Saturn, MediaMarkt, H&M, Shell, Aral)
  - Morphological/stem normalization & word-boundary splits (book->books, check into->checking to)
  - Context-slot gating & stopword/number/date/currency/idiom protection
  - 25+ absent-entity distractor traps (zero hallucinated/invented entities!)
  - Ambiguity & margin gating (refuses silent guess on close ties)
  - N-best / alternative corroboration
  - CPU latency gate (< 1.0 ms p95 per turn)
"""

from __future__ import annotations

import math
import time
import unittest

from ledger_resolver import LedgerOntology, LedgerResolver, resolve_transcript


DEFAULT_LEDGER = LedgerOntology(
    merchants=(
        "Rewe", "Lidl", "Netto", "Amazon", "Netflix", "Spotify",
        "Uber", "Starbucks", "Scalable", "ChatGPT",
    ),
    categories=(
        "groceries", "restaurants", "transport", "salary", "rent",
        "coffee", "laundry", "subscriptions", "books", "stocks", "shopping", "budget",
    ),
    accounts=("N26", "checking", "savings", "wallet"),
    recurring_payees=("Netflix", "Spotify", "ChatGPT"),
    periods=("this month", "last month", "this year", "yesterday", "today"),
)

GERMAN_EXPANDED_LEDGER = LedgerOntology(
    merchants=(
        "Aldi", "Edeka", "DM", "Rossmann", "Sparkasse",
        "Kaufland", "Bäckerei Müller", "Saturn", "MediaMarkt",
        "H&M", "Shell", "Aral", "Netto", "Rewe", "Lidl",
    ),
    categories=("groceries", "books", "bakery", "fuel", "electronics", "clothing"),
    accounts=("checking", "savings", "Sparkasse", "N26"),
)


class TestGermanAndLocalMerchants(unittest.TestCase):
    def setUp(self) -> None:
        self.res_default = LedgerResolver(DEFAULT_LEDGER)
        self.res_german = LedgerResolver(GERMAN_EXPANDED_LEDGER)

    def test_rewe_garblings(self) -> None:
        cases = [
            ("Check totals at railway in March.", "Rewe"),
            ("Log twenty two euros at river for groceries.", "Rewe"),
            ("Check totals at rave in March.", "Rewe"),
            ("Log twenty six euros at reva for groceries.", "Rewe"),
            ("Check totals at Rayway in March.", "Rewe"),
            ("Log twenty four euros at Ray Way for groceries.", "Rewe"),
            ("Log twenty seven euros at Rabi for groceries.", "Rewe"),
            ("Log thirty one euros at Reve for groceries.", "Rewe"),
            ("Log thirty three euros at Reveille for groceries.", "Rewe"),
            ("Log twenty nine euros at Rebbe for groceries.", "Rewe"),
            ("Check totals at Ravine October.", "Rewe in"),
        ]
        for text, expected in cases:
            with self.subTest(text=text):
                out = self.res_default.resolve(text)
                self.assertIn(expected, out.resolved_text, f"Failed on {text!r} -> {out.resolved_text!r} (conf={out.confirm_candidates})")

    def test_rewe_liaison_not_rewe(self) -> None:
        out = self.res_default.resolve("Log forty two euros at rayway. Actually no trave, it was little.")
        self.assertIn("at Rewe", out.resolved_text)
        self.assertIn("not Rewe", out.resolved_text)
        self.assertIn("was Lidl", out.resolved_text)

    def test_lidl_garblings(self) -> None:
        cases = [
            "Check totals at little in March.",
            "Record nineteen euros forty at Liddle for groceries.",
            "Record twenty three euros at leedle in April.",
            "Record nineteen euros forty at leder for groceries.",
        ]
        for text in cases:
            with self.subTest(text=text):
                out = self.res_default.resolve(text)
                self.assertIn("Lidl", out.resolved_text, f"Failed on {text!r} -> {out.resolved_text!r}")

    def test_netto_garblings(self) -> None:
        cases = [
            "Record twenty eight euros at NATO, actually make that eighty.",
            "Natto thirty four euros groceries recorded.",
            "Neto thirty four euros groceries recorded.",
            "Check totals at Nato in February.",
        ]
        for text in cases:
            with self.subTest(text=text):
                out = self.res_default.resolve(text)
                self.assertIn("Netto", out.resolved_text, f"Failed on {text!r} -> {out.resolved_text!r}")

    def test_other_known_german_merchants(self) -> None:
        cases = [
            ("I spent 14 euros at Oldy yesterday.", "Aldi"),
            ("How much did I pay at Allday this month?", "Aldi"),
            ("I spent 22 euros at Etika for groceries.", "Edeka"),
            ("Paid 19 euros at Edica yesterday.", "Edeka"),
            ("Check spending at a deca in October.", "Edeka"),
            ("Check spending at a ral in March.", "Aral"),
            ("I bought soap at Diem for 8 euros.", "DM"),
            ("I spent 12 euros at D M yesterday.", "DM"),
            ("How much did I spend at Roseman last month?", "Rossmann"),
            ("Transfer 50 euros from Sparcassa to savings.", "Sparkasse"),
        ]
        for text, expected in cases:
            with self.subTest(text=text):
                out = self.res_german.resolve(text)
                self.assertIn(expected, out.resolved_text, f"Failed on {text!r} -> {out.resolved_text!r}")


class TestUnseenSyntheticMerchants(unittest.TestCase):
    def setUp(self) -> None:
        self.res = LedgerResolver(GERMAN_EXPANDED_LEDGER)

    def test_unseen_merchants(self) -> None:
        cases = [
            ("I spent 42 euros at Cofland for groceries.", "Kaufland"),
            ("Paid 35 euros at Coughland yesterday.", "Kaufland"),
            ("Spent 18 euros at Cowfland last week.", "Kaufland"),
            ("I spent 6 euros at Bakery Muller for breakfast.", "Bäckerei Müller"),
            ("Paid 5 euros at Backery Miller today.", "Bäckerei Müller"),
            ("I spent 120 euros at Satern for electronics.", "Saturn"),
            ("I bought cables at Media Mart for 25 euros.", "MediaMarkt"),
            ("I spent 45 euros at H and M for clothing.", "H&M"),
            ("Paid 30 euros at HM yesterday.", "H&M"),
            ("I paid 60 euros at Shel for fuel.", "Shell"),
            ("I spent 55 euros at Arall for fuel.", "Aral"),
            ("How much is in my N twenty six account?", "N26"),
        ]
        for text, expected in cases:
            with self.subTest(text=text):
                out = self.res.resolve(text)
                self.assertIn(expected, out.resolved_text, f"Failed on {text!r} -> {out.resolved_text!r}")

    def test_brand_new_ledger_zero_hardcoding(self) -> None:
        # Completely novel merchants never mentioned anywhere in the codebase
        novel = LedgerOntology(
            merchants=("Thalia", "Fressnapf", "Hornbach", "Decathlon", "Zalando"),
            categories=("books", "pets", "hardware", "sports"),
            accounts=("IngDiba", "checking"),
        )
        r = LedgerResolver(novel)
        self.assertIn("Thalia", r.resolve("I spent 15 euros at Talia on books.").resolved_text)
        self.assertIn("Hornbach", r.resolve("I paid 80 euros at Hornbak yesterday.").resolved_text)
        self.assertIn("Decathlon", r.resolve("Spent 40 euros at Decatlon for sports.").resolved_text)
        self.assertIn("Zalando", r.resolve("How much did I spend at Salando last month?").resolved_text)
        self.assertIn("Fressnapf", r.resolve("Paid 20 euros at Fresnapf for pets.").resolved_text)


class TestMorphologicalAndWordBoundary(unittest.TestCase):
    def setUp(self) -> None:
        self.res = LedgerResolver(DEFAULT_LEDGER)

    def test_morphological_categories(self) -> None:
        self.assertIn("books", self.res.resolve("How much did I spend on book this month?").resolved_text)
        self.assertIn("groceries", self.res.resolve("How much did I spend on grocery last month?").resolved_text)
        self.assertIn("restaurants", self.res.resolve("What did I spend on restaurant in September?").resolved_text)
        self.assertIn("subscriptions", self.res.resolve("Show me my subscription for this month.").resolved_text)
        self.assertIn("stocks", self.res.resolve("Check how my stock are doing.").resolved_text)

    def test_book_verb_not_corrupted(self) -> None:
        for text in (
            "I want to book a flight tomorrow.",
            "Can you book a table for two?",
            "Don't book a hotel yet.",
        ):
            with self.subTest(text=text):
                out = self.res.resolve(text)
                self.assertEqual(out.resolved_text, text)

    def test_check_into_boundary_split(self) -> None:
        out1 = self.res.resolve("Transfer 200 euros from check into savings.")
        self.assertEqual(out1.resolved_text, "Transfer 200 euros from checking to savings.")

        out2 = self.res.resolve("Move 50 euros from my check into N26.")
        self.assertEqual(out2.resolved_text, "Move 50 euros from my checking to N26.")

    def test_check_into_verb_phrase_protected(self) -> None:
        for text in (
            "Oh, okay, sure. I will check into that and then let you know.",
            "I'll check into it right away.",
            "Could you check into that charge?",
            "Please check into my last bill.",
        ):
            with self.subTest(text=text):
                out = self.res.resolve(text)
                self.assertEqual(out.resolved_text, text, f"Corrupted verb phrase: {text!r} -> {out.resolved_text!r}")

    def test_multiword_merges(self) -> None:
        self.assertIn("ChatGPT", self.res.resolve("I pay 24 euros a month for chat gpt.").resolved_text)
        self.assertIn("N26", self.res.resolve("How much is in my N twenty six account?").resolved_text)
        self.assertIn("Scalable", self.res.resolve("Can you check scaleable and tell me how my stocks are doing?").resolved_text)

    def test_compound_prefix_split(self) -> None:
        out = self.res.resolve("Am I overbudget this month?")
        self.assertEqual(out.resolved_text, "Am I over budget this month?")
        # Non-category compounds stay untouched
        for safe in ("I worked overtime yesterday.", "I understand that.", "Avoid overflow errors."):
            self.assertEqual(self.res.resolve(safe).resolved_text, safe)


class TestContextGatingAndProtections(unittest.TestCase):
    def setUp(self) -> None:
        self.res = LedgerResolver(DEFAULT_LEDGER)

    def test_numbers_dates_currencies_stopwords_untouched(self) -> None:
        clean_utterances = [
            "How much did I spend this month?",
            "I paid twenty-eight euros for a train ticket to Munich.",
            "I got my salary today, one thousand three hundred forty-three euros, add that.",
            "I spent one euro fifty on laundry just now.",
            "What is my net worth right now?",
            "I spent 20 pounds and 10 dollars in October.",
            "Where did my money go last month?",
            "If I cancel Netflix, how much do I save in a year?",
        ]
        for text in clean_utterances:
            with self.subTest(text=text):
                out = self.res.resolve(text)
                self.assertEqual(out.resolved_text, text, f"Unexpected edit: {text!r} -> {out.resolved_text!r}")

    def test_common_english_collocations_protected(self) -> None:
        traps = [
            "I spent a little bit too much this month.",
            "Can we cut a little more on coffee?",
            "Give me a little while to check.",
            "I bought a ticket at the railway station.",
            "We walked along the river bank yesterday.",
            "I did not spend at all yesterday.",
            "My net worth is growing.",
            "Shall I check my balance now?",
            "I spent a little money on snacks.",
        ]
        res_all = LedgerResolver(GERMAN_EXPANDED_LEDGER)
        for text in traps:
            with self.subTest(text=text):
                out1 = self.res.resolve(text)
                out2 = res_all.resolve(text)
                self.assertEqual(out1.resolved_text, text, f"Corrupted (default): {text!r} -> {out1.resolved_text!r}")
                self.assertEqual(out2.resolved_text, text, f"Corrupted (german): {text!r} -> {out2.resolved_text!r}")


class TestAbsentEntityDistractorSafety(unittest.TestCase):
    """25+ absent-entity distractor traps: MUST NEVER hallucinate a nearby ledger merchant."""

    def setUp(self) -> None:
        self.res = LedgerResolver(DEFAULT_LEDGER)

    def test_absent_distractors_never_hallucinated(self) -> None:
        absent_entities = [
            "Aldi", "Ikea", "PayPal", "Vodafone", "Ryanair", "Edeka", "Penny",
            "Klarna", "Commerzbank", "Trade Republic", "crypto", "bitcoin",
            "mortgage", "brokerage", "holiday fund", "petcare",
            "Rossmann", "Kaufland", "Saturn", "MediaMarkt", "Shell", "Aral",
            "DM", "H&M", "Sparkasse", "Revolut", "Deutsche Bahn", "Zalando",
        ]
        templates = [
            "How much did I spend at {ent} this month?",
            "I paid 25 euros at {ent} yesterday.",
            "Did I pay {ent} last month?",
            "How much went to {ent} in October?",
        ]
        for ent in absent_entities:
            for tmpl in templates:
                text = tmpl.format(ent=ent)
                with self.subTest(entity=ent, text=text):
                    out = self.res.resolve(text)
                    self.assertEqual(
                        out.resolved_text,
                        text,
                        f"HALLUCINATION on absent entity {ent!r}: {text!r} -> {out.resolved_text!r} ({out.resolutions})",
                    )
                    self.assertEqual(len(out.resolutions), 0)

    def test_cross_ledger_absent_pairs(self) -> None:
        # Ledger has Aldi & Edeka, NOT Lidl or Ikea or Rewe
        ledger_ae = LedgerOntology(merchants=("Aldi", "Edeka", "Penny", "PayPal"))
        r = LedgerResolver(ledger_ae)
        for text in (
            "I spent 15 euros at Lidl yesterday.",
            "How much did I spend at Ikea last month?",
            "I paid 20 euros at Rewe today.",
            "I paid 10 euros at Netto yesterday.",
            "Spent 30 euros at Ryanair last week.",
            "Paid 40 euros to Vodafone.",
        ):
            with self.subTest(text=text):
                out = r.resolve(text)
                self.assertEqual(out.resolved_text, text, f"Cross-ledger hallucination: {text!r} -> {out.resolved_text!r}")


class TestMarginGatingAndNBest(unittest.TestCase):
    def test_ambiguous_close_merchants_refuse_silent_guess(self) -> None:
        # Two phonetically very close merchants in the same ledger
        ambiguous_ledger = LedgerOntology(merchants=("Rewe", "Reva", "Amazon"))
        r = LedgerResolver(ambiguous_ledger)
        out = r.resolve("I spent 10 euros at Rave yesterday.")
        # Must NOT silently overwrite when margin between Rewe and Reva is too narrow
        self.assertEqual(out.resolved_text, "I spent 10 euros at Rave yesterday.")
        self.assertEqual(len(out.resolutions), 0)

    def test_nbest_corroboration_helps_borderline_without_inventing(self) -> None:
        r = LedgerResolver(DEFAULT_LEDGER)
        # Borderline garble corroborated by alternative hypothesis containing "Rewe"
        out = r.resolve(
            "I spent 12 euros at Rava for groceries.",
            alternatives=["I spent 12 euros at Rewe for groceries."],
        )
        self.assertIn("Rewe", out.resolved_text)

        # Absent entity in alternatives MUST NOT invent or corrupt an unrelated entity
        out_abs = r.resolve(
            "I spent 12 euros at Ikea for furniture.",
            alternatives=["I spent 12 euros at Rewe for furniture."],
        )
        self.assertEqual(out_abs.resolved_text, "I spent 12 euros at Ikea for furniture.")


class TestLatencyBudget(unittest.TestCase):
    def test_cpu_latency_under_1ms_p95(self) -> None:
        r = LedgerResolver(GERMAN_EXPANDED_LEDGER)
        samples = [
            "What did I pay at Rayway in October?",
            "I spent 15 euros at little for groceries and 25 euros at NATO.",
            "Transfer 200 euros from check into savings.",
            "How much did I spend at Ikea or PayPal last month?",
            "I paid 42 euros at Cofland and 6 euros at Bakery Muller yesterday.",
            "How much did I spend on book this year?",
        ] * 20
        times_ms: list[float] = []
        for s in samples:
            t0 = time.perf_counter()
            r.resolve(s)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        times_ms.sort()
        p50 = times_ms[len(times_ms) // 2]
        p95 = times_ms[math.ceil(0.95 * len(times_ms)) - 1]
        self.assertLess(p95, 1.0, f"Latency gate failed: p50={p50:.3f}ms, p95={p95:.3f}ms")


class TestEdgeCasesAndPunctuation(unittest.TestCase):
    def test_multiple_garbles_and_punctuation_preserved(self) -> None:
        r = LedgerResolver(DEFAULT_LEDGER)
        text = "What did I pay at Rayway, Liddle, or NATO? Also check scaleable!"
        out = r.resolve(text)
        self.assertEqual(
            out.resolved_text,
            "What did I pay at Rewe, Lidl, or Netto? Also check Scalable!",
        )

    def test_empty_and_dict_ontology(self) -> None:
        r = LedgerResolver({"merchants": ["Rewe"], "categories": ["books"]})
        self.assertEqual(r.resolve("").resolved_text, "")
        self.assertEqual(r.resolve("   ").resolved_text, "   ")
        self.assertIn("Rewe", resolve_transcript("Paid 5 euros at rave.", {"merchants": ["Rewe"]}).resolved_text)

    def test_exact_entities_not_double_edited(self) -> None:
        r = LedgerResolver(DEFAULT_LEDGER)
        text = "I spent 10 euros at Rewe, 12 at Lidl, and 15 at Netto for groceries."
        out = r.resolve(text)
        self.assertEqual(out.resolved_text, text)
        self.assertEqual(len(out.resolutions), 0)


if __name__ == "__main__":
    unittest.main()
