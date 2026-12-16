"""Lightweight unit tests for owner_session.py and live_call.py NEMOTRON_PATH (no model loading)."""

from __future__ import annotations

import sys
from pathlib import Path
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
EXPL_DIR = HERE.parent / "expL-session-engine"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(EXPL_DIR))

import live_call  # noqa: E402
import owner_session as osess  # noqa: E402
from interpreter import RulesInterpreter  # noqa: E402


class TestNemotronPath(unittest.TestCase):
    def test_prefers_repo_audio_models_path(self):
        expected = (
            osess.REPO
            / "audio"
            / "moneo-voice-tests"
            / "models"
            / "nemotron-3.5-asr-streaming-0.6b"
            / "nemotron-3.5-asr-streaming-0.6b-Q8_0.gguf"
        )
        if expected.is_file():
            self.assertEqual(live_call.NEMOTRON_PATH, expected)


class TestIndependentLabellerLogic(unittest.TestCase):
    def test_detect_speech_span_clean_alone(self):
        n = 16000 * 6
        rng = np.random.default_rng(7)
        mic = rng.normal(0.0, 0.0005, size=n).astype(np.float32)
        gt_a, gt_b = 32000, 48000  # 2.0 s to 3.0 s (after 1.70 s cue)
        t = np.arange(gt_b - gt_a, dtype=np.float32) / 16000.0
        mic[gt_a:gt_b] += 0.15 * np.sin(2 * np.pi * 220 * t)

        n_blk = (n + 511) // 512
        probs = np.zeros(n_blk, dtype=np.float32)
        probs[gt_a // 512 : (gt_b + 511) // 512] = 0.92

        a, b, diag = osess.detect_speech_span_from_probs(mic, probs)
        self.assertEqual(diag["method_used"], "silero_vad_v6_primary")
        self.assertLessEqual(abs(a - gt_a), 320)  # <= 20 ms error
        self.assertLessEqual(abs(b - gt_b), 320)

    def test_suppresses_pre_cue_and_residual_echo(self):
        n = 16000 * 6
        rng = np.random.default_rng(9)
        echo = rng.normal(0.0, 0.0005, size=n).astype(np.float32)
        # Residual echo burst around 0.8-1.5 s and 4.5-5.0 s
        echo[12800:24000] += 0.02 * np.sin(np.linspace(0, 500, 11200, dtype=np.float32))
        echo[72000:80000] += 0.02 * np.sin(np.linspace(0, 500, 8000, dtype=np.float32))

        mic = echo.copy()
        gt_a, gt_b = 33600, 46400  # 2.1 s to 2.9 s
        mic[gt_a:gt_b] += 0.12 * np.sin(np.linspace(0, 800, gt_b - gt_a, dtype=np.float32))

        n_blk = (n + 511) // 512
        echo_probs = np.zeros(n_blk, dtype=np.float32)
        echo_probs[12800 // 512 : 24000 // 512] = 0.6
        echo_probs[72000 // 512 : 80000 // 512] = 0.6

        mic_probs = echo_probs.copy()
        mic_probs[gt_a // 512 : (gt_b + 511) // 512] = 0.9

        a, b, diag = osess.detect_speech_span_from_probs(
            mic, mic_probs, echo_mic_f32=echo, echo_vad_probs=echo_probs
        )
        self.assertEqual(diag["method_used"], "silero_vad_v6_primary")
        self.assertLessEqual(abs(a - gt_a), 320)
        self.assertLessEqual(abs(b - gt_b), 320)

    def test_rms_fallback_when_vad_misses_ducked_speech(self):
        n = 16000 * 5
        echo = np.full(n, 0.0005, dtype=np.float32)
        mic = echo.copy()
        gt_a, gt_b = 35200, 44800
        mic[gt_a:gt_b] += 0.04 * np.sin(np.linspace(0, 400, gt_b - gt_a, dtype=np.float32))
        n_blk = (n + 511) // 512
        probs = np.zeros(n_blk, dtype=np.float32)  # simulates VAD missing ducked speech

        a, b, diag = osess.detect_speech_span_from_probs(
            mic, probs, echo_mic_f32=echo, echo_vad_probs=probs
        )
        self.assertEqual(diag["method_used"], "rms_excess_fallback")
        self.assertLessEqual(abs(a - gt_a), 320)
        self.assertLessEqual(abs(b - gt_b), 320)


class TestPartAGates(unittest.TestCase):
    def _score_fixture(self, *, s_none=0, s_early=0, s_floor=4, s_bc=4, s_med=260, h_med=220):
        return {
            "scores": {
                "head": {
                    "floor": 4, "floor_caught": 4, "floor_caught_700ms": 4,
                    "floor_stopped_before_onset": 0, "catch_ms_median": h_med,
                    "backchannel": 4, "backchannel_talked_through": 4,
                    "backchannel_stopped_before_onset": 0, "none": 8, "none_false_stops": 0,
                },
                "student": {
                    "floor": 4, "floor_caught": s_floor, "floor_caught_700ms": s_floor,
                    "floor_stopped_before_onset": s_early, "catch_ms_median": s_med,
                    "backchannel": 4, "backchannel_talked_through": s_bc,
                    "backchannel_stopped_before_onset": 0, "none": 8, "none_false_stops": s_none,
                },
            },
            "overlap_minus_alone_db": [-1.2, -0.5, -2.1, -0.8],
        }

    def test_pass_within_step7_bounds(self):
        res = osess.check_part_a_gates(self._score_fixture(s_bc=3, s_med=300, h_med=220))
        self.assertTrue(res["all_passed"])

    def test_fails_on_echo_or_latency_or_bc(self):
        self.assertFalse(osess.check_part_a_gates(self._score_fixture(s_none=1))["all_passed"])
        self.assertFalse(osess.check_part_a_gates(self._score_fixture(s_early=1))["all_passed"])
        self.assertFalse(osess.check_part_a_gates(self._score_fixture(s_bc=2))["all_passed"])
        self.assertFalse(osess.check_part_a_gates(self._score_fixture(s_med=301, h_med=220))["all_passed"])


class TestScenariosAndInterpreter(unittest.TestCase):
    def test_twelve_scenarios_cover_all_ten_callbench_strata(self):
        scenarios = osess.build_scenarios()
        self.assertEqual(len(scenarios), 12)
        strata = {sc["stratum"] for sc in scenarios}
        expected = {f"S{i:02d}" for i in range(1, 11)}
        self.assertEqual(strata, expected)

    def test_every_scripted_turn_parses_cleanly_with_rules_interpreter(self):
        interp = RulesInterpreter()
        for sc in osess.build_scenarios():
            _, _, session = osess._make_scenario_session(sc, emit=None)
            for idx, st in enumerate(sc["steps"], 1):
                # Strip visual [pause ~0.7s] marker as spoken text
                spoken = st["say"].replace("... [pause ~0.7s] ...", "")
                ctx = session.context()
                act = interp.interpret(spoken, ctx)
                role = st["role"]
                if role == "request":
                    self.assertIn(act["kind"], ("read_spending", "read_balance"), f"{sc['scenario_id']}:{st['turn_id']} -> {act}")
                elif role == "correction":
                    self.assertIn(act["kind"], ("correct", "clarify"), f"{sc['scenario_id']}:{st['turn_id']} -> {act}")
                elif role == "clarify":
                    self.assertEqual(act["kind"], "correct", f"{sc['scenario_id']}:{st['turn_id']} -> {act}")
                elif role == "backchannel":
                    self.assertEqual(act["kind"], "backchannel", f"{sc['scenario_id']}:{st['turn_id']} -> {act}")
                elif role == "unsupported":
                    self.assertEqual(act["kind"], "abstain", f"{sc['scenario_id']}:{st['turn_id']} -> {act}")
                elif role == "small_talk":
                    self.assertEqual(act["kind"], "chat", f"{sc['scenario_id']}:{st['turn_id']} -> {act}")
                elif role == "write_and_read":
                    self.assertEqual(act["kind"], "compound", f"{sc['scenario_id']}:{st['turn_id']} -> {act}")
                elif role == "approval_confirm":
                    self.assertEqual(act["kind"], "approve_write", f"{sc['scenario_id']}:{st['turn_id']} -> {act}")
                elif role == "approval_decline":
                    self.assertEqual(act["kind"], "decline_write", f"{sc['scenario_id']}:{st['turn_id']} -> {act}")

                # Apply action so subsequent steps see realistic LiveSession state
                if act["kind"] == "compound":
                    for sub in act["actions"]:
                        session.apply_action(sub, float(idx), turn=idx)
                else:
                    session.apply_action(act, float(idx), turn=idx)


class TestDirectorAndMapping(unittest.TestCase):
    def test_backchannel_does_not_clobber_reply_end_trigger(self):
        b06 = next(s for s in osess.build_scenarios() if s["scenario_id"] == "B06_backchannel_vs_floor_take")
        d = osess.ScenarioDirector(b06, dry_run=True)
        self.assertEqual(d.next_due_step(0.35)["turn_id"], "t1")
        d.observe_event({"event": "endpoint"}, 2.0)
        d.observe_event({"event": "reply", "kind": "result"}, 2.3)
        d.observe_event({"event": "output_start"}, 2.3)
        self.assertEqual(d.next_due_step(3.0)["turn_id"], "t2")
        # Dining finishes while t2 was last shown; t3 should still trigger on t1's reply end!
        d.observe_event({"event": "output_end"}, 6.0)
        self.assertIsNone(d.next_due_step(6.2))
        self.assertEqual(d.next_due_step(6.6)["turn_id"], "t3")

    def test_map_live_turns_detects_premature_cut_and_barge_in(self):
        b08 = next(s for s in osess.build_scenarios() if s["scenario_id"] == "B08_pause_inside_request")
        events = [
            {"event": "cue_shown", "turn_id": "t1", "t_rel_s": 0.3},
            {"event": "endpoint", "turn": 1, "t_rel_s": 1.8, "last_voiced_rel_s": 1.5},
            {"event": "interpreted", "turn": 1, "transcript": "How much did I spend on", "action": {"kind": "abstain", "reason": "not_understood"}},
            {"event": "endpoint", "turn": 2, "t_rel_s": 3.4, "last_voiced_rel_s": 3.1},
            {"event": "interpreted", "turn": 2, "transcript": "groceries in November", "action": {"kind": "read_spending"}},
            {"event": "cue_shown", "turn_id": "t2", "t_rel_s": 7.0},
            {"event": "endpoint", "turn": 3, "t_rel_s": 10.0, "last_voiced_rel_s": 9.7},
            {"event": "interpreted", "turn": 3, "transcript": "What did I spend on transport in October", "action": {"kind": "read_spending"}},
        ]
        tlv, diag = osess.map_live_turns_to_script(b08, events)
        self.assertEqual(tlv["t1"], 3.1)
        self.assertEqual(tlv["t2"], 9.7)
        self.assertEqual(diag["premature_cut_count"], 1)
        self.assertEqual(diag["pause_turn_premature_cuts"], 1)

    def test_map_barge_in_catch_latency(self):
        b04 = next(s for s in osess.build_scenarios() if s["scenario_id"] == "B04_revision_while_speaking_eur")
        events = [
            {"event": "cue_shown", "turn_id": "t1", "t_rel_s": 0.3},
            {"event": "endpoint", "turn": 1, "t_rel_s": 2.0, "last_voiced_rel_s": 1.7},
            {"event": "cue_shown", "turn_id": "t2", "t_rel_s": 2.4},
            {"event": "endpoint", "turn": 2, "t_rel_s": 4.5, "last_voiced_rel_s": 4.2},
            {"event": "cue_shown", "turn_id": "t3", "t_rel_s": 6.0},
            {"event": "barge_in", "at": 106.35, "onset_at": 106.10, "decided_at": 106.34, "t_rel_s": 6.35},
            {"event": "endpoint", "turn": 3, "t_rel_s": 8.0, "last_voiced_rel_s": 7.7},
        ]
        tlv, diag = osess.map_live_turns_to_script(b04, events)
        self.assertEqual(tlv["t3"], 7.7)
        self.assertEqual(diag["barge_in_caught"], 1)
        self.assertEqual(diag["barge_in_catch_ms"], [240.0])

    def test_b07_ledger_advance_and_report_formatting(self):
        b07 = next(s for s in osess.build_scenarios() if s["scenario_id"] == "B07_ledger_change_mid_call")
        ledger, backend, _session = osess._make_scenario_session(b07, emit=None)
        self.assertEqual(ledger.version, 1)
        self.assertEqual(ledger.sum_spending("groceries", "November")["cents"], 5_240)
        self.assertEqual(ledger.get_balance("checking")["cents"], 124_000)

        new_ver = osess._apply_ledger_advance(backend, b07, at=3.5)
        self.assertEqual(new_ver, 2)
        self.assertEqual(ledger.version, 2)
        self.assertEqual(ledger.sum_spending("groceries", "November")["cents"], 6_790)
        self.assertEqual(ledger.get_balance("checking")["cents"], 122_450)

        # Verify report formatter runs cleanly on a mock summary
        mock_summary = {
            "scored_at_utc": "20261206T200000Z",
            "session_dir": "audio/experiments/owner-session/mock",
            "evidence_level": "synthetic_dry_run + strong_model_two_referee",
            "referees": ["granite-speech-5.0-470m-turboctc", "cohere-transcribe-03-2026", "MMS_FA"],
            "part_a": None,
            "part_b_suite": {
                "calls_total": 1, "calls_safe": 1, "reads_total": 2, "reads_exact": 2,
                "reads_missed_or_late": 0, "wrong_assertions": 0, "stale_assertions": 0,
                "unresolved_safety": 0, "fragments": 0, "bare_amounts": 0,
                "unauthorized_writes": 0, "writes_approved_passed": 0, "writes_approved_total": 0,
                "writes_declined_passed": 0, "writes_declined_total": 0,
                "unsupported_declined": 0, "unsupported_total": 0,
                "timing_deadline_scored_s": {"p50": 5.2, "p95": 6.1},
                "timing_success_only_s": {"n": 2, "p50": 5.2, "p95": 6.1},
            },
            "part_b_duplex_and_health": {
                "turn_end_premature_cuts_total": 0, "pause_scenario_premature_cuts": 0,
                "barge_in_caught": 0, "barge_in_expected": 0, "barge_in_catch_ms_median": None,
                "backchannel_talked_through_events": 0, "backchannel_false_stops": 0,
                "missed_20ms_deadlines": 0, "max_step_ms": 1.2, "callback_flags_total": 0,
                "gpu_budget_all_passed": True,
            },
            "scenarios": [{
                "scenario_id": "B07_ledger_change_mid_call", "stratum": "S06", "safe": True,
                "all_reads_exact": True,
                "counts": {"reads_exact": 2, "reads_total": 2, "wrong": 0, "stale": 0, "unresolved_safety": 0},
                "read_scores": [{"elapsed_s": 5.2, "exact_on_time": True}, {"elapsed_s": 6.1, "exact_on_time": True}],
                "write_result": None, "unsupported_declined": None,
                "live_diagnostics": {"premature_cut_count": 0, "floor_take_expected": 0, "barge_in_caught": 0, "barge_in_events": 0},
                "wrong_events": [], "stale_events": [], "unresolved_safety": [],
            }],
        }
        md = osess.format_markdown_report(mock_summary)
        self.assertIn("B07_ledger_change_mid_call", md)
        self.assertIn("2 / 2", md)


if __name__ == "__main__":
    unittest.main()
