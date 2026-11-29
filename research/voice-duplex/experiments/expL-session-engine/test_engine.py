import copy
import unittest

from engine import policy
from harness import run_episode
from run import hash_seed
from score import score
from tapes import focused, generate

TAPES = {t["name"]: t for t in focused()}


def run(name, pol="concurrent", **kw):
    tape = TAPES[name]
    return run_episode(tape, policy(pol), seed=hash_seed(name), backend_kw=kw)


class EngineTests(unittest.TestCase):
    def test_small_talk_stays_in_foreground(self):
        r = run("small_talk")
        self.assertEqual(r["backend"]["submitted"], 0)
        s = score(r)
        self.assertEqual(s["chat_missed"], 0)
        self.assertLess(max(s["chat_latencies"]), 700)

    def test_six_concurrent_tasks_all_delivered(self):
        s = score(run("six_concurrent"))
        self.assertEqual((s["tasks"], s["delivered"], s["stale"], s["wrong"]), (6, 6, 0, 0))

    def test_stopping_speech_keeps_reasoning(self):
        s = score(run("barge_stop_mid_figure"))
        self.assertEqual(s["delivered"], 2)
        control = score(run("barge_stop_mid_figure", "interrupt_cancels"))
        self.assertGreater(control["missed"], 0)

    def test_mid_figure_correction_never_heard_stale(self):
        s = score(run("barge_correction_mid_figure"))
        self.assertEqual((s["delivered"], s["stale"], s["wrong"]), (2, 0, 0))

    def test_correction_targets_only_its_task(self):
        r = run("task_correction_in_flight")
        s = score(r)
        self.assertEqual((s["delivered"], s["stale"], s["wrong"]), (3, 0, 0))
        periods = {f["meta"]["label"]: f["meta"]["period"] for e in r["speaker"] for f in e["figures"]
                   if f["heard"]}
        self.assertEqual(periods, {"groceries": "november", "dining": "october", "rent": "november"})

    def test_ambiguous_reference_is_clarified(self):
        r = run("ambiguous_cancel")
        s = score(r)
        self.assertEqual((s["delivered"], s["cancelled_ok"], s["stale_cancelled"]), (1, 1, 0))
        self.assertEqual(r["engine"]["clarifications"], 1)

    def test_resume_reuses_late_result(self):
        r = run("cancel_then_resume")
        self.assertEqual(score(r)["delivered"], 1)

    def test_ledger_change_is_fenced(self):
        s = score(run("ledger_change_in_flight"))
        self.assertEqual((s["delivered"], s["wrong"]), (2, 0))

    def test_backchannel_does_not_stop_playback(self):
        r = run("backchannel_over_figures")
        self.assertEqual(r["engine"]["barge_stops"], 0)
        naive = run("backchannel_over_figures", "concurrent_naive_barge")
        self.assertGreater(naive["engine"]["barge_stops"], 0)

    def test_scorer_rejects_tampered_amount(self):
        r = run("single_delegation")
        tampered = copy.deepcopy(r)
        fig = next(f for e in tampered["speaker"] for f in e["figures"])
        fig["meta"]["cents"] += 1
        s = score(tampered)
        self.assertEqual((s["wrong"], s["missed"]), (1, 1))

    def test_scorer_rejects_figure_for_cancelled_task(self):
        r = run("cancel_one_of_three")
        tampered = copy.deepcopy(r)
        cancel_end = next(u["end"] for u in r["user"] if u["kind"] == "cancel")
        fig = next(f for e in tampered["speaker"] for f in e["figures"] if f["heard"])
        fig["meta"].update(label="travel", category="travel", period="last year")
        fig["start"], fig["end"] = cancel_end + 5000, cancel_end + 6000
        self.assertEqual(score(tampered)["stale_cancelled"], 1)

    def test_unfenced_control_is_caught(self):
        wrong = sum(score(run_episode(generate(s), policy("concurrent_unfenced"),
                                      seed=hash_seed(f"gen{s}")))["wrong"] for s in range(40))
        self.assertGreater(wrong, 0)

    def test_deterministic(self):
        a, b = score(run("six_with_small_talk")), score(run("six_with_small_talk"))
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
