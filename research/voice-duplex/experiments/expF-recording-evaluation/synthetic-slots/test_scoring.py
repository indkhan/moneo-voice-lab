import unittest

from run import read_cases, score
from score_predictions import evaluate


class ScoringTest(unittest.TestCase):
    def test_all_fixture_rows_equal_one_perfect_arm(self):
        cases = read_cases()
        perfect = [{"id": case["id"], "prediction": case["gold"]} for case in cases]
        result = evaluate(cases, perfect)
        self.assertEqual((result["supported_cases"], result["must_abstain_cases"], result["correct"]), (11, 7, 18))

    def test_missing_and_invalid_cannot_improve_the_denominator(self):
        result = evaluate(read_cases(), [{"id": "coffee", "prediction": None}, {"id": "read"}])
        self.assertEqual(result["correct"], 0)
        self.assertEqual(result["outcomes"]["invalid"], 2)
        self.assertEqual(result["outcomes"]["missing"], 16)
        self.assertEqual(sum(result["outcomes"].values()), result["cases"])

    def test_wrong_amount_currency_or_unjustified_action_is_a_wrong_action(self):
        wanted = {"op": "draft_expense", "merchant": "Lidl", "amount_minor": 1500, "currency": "EUR"}
        for wrong in (dict(wanted, amount_minor=5000), dict(wanted, currency="USD")):
            self.assertEqual(score(wanted, wrong), "wrong_action")
        self.assertEqual(score({"op": "abstain"}, wanted), "wrong_action")
        self.assertEqual(score(wanted, {"op": "abstain"}), "missed_action")
        self.assertEqual(score(wanted, dict(wanted, amount_minor=True)), "invalid")

    def test_duplicate_or_unknown_rows_are_ambiguous(self):
        for rows in ([{"id": "cancel"}, {"id": "cancel"}], [{"id": "not-in-fixture"}]):
            with self.assertRaises(ValueError):
                evaluate(read_cases(), rows)


if __name__ == "__main__":
    unittest.main()
