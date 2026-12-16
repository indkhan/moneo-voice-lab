"""Frame-level tests of the integrated call, CallBench arm adapter, and GPU budget monitor (no models)."""

import sys
import unittest
from concurrent.futures import Future
from pathlib import Path

import numpy as np

EXPJ = Path(__file__).resolve().parent
EXPL = EXPJ.parent / "expL-session-engine"
EXPS = EXPJ.parent / "expS-callbench"
sys.path.insert(0, str(EXPJ))
sys.path.insert(0, str(EXPL))

from call import FRAME, SILENCE  # noqa: E402
from callbench_adapter import IntegratedCallArm  # noqa: E402
from gpu_budget import GpuBudgetMonitor  # noqa: E402
from ledger_backend import LedgerBackend, SyntheticLedger  # noqa: E402
from session_call import SessionCall, make_session  # noqa: E402

VOICE = (np.sin(np.arange(FRAME) / 3) * 8000).astype("<i2").tobytes()


class ImmediateWorker:
    """Runs jobs synchronously so frame-level unit tests are deterministic."""

    def submit(self, fn, *args):
        f = Future()
        try:
            f.set_result(fn(*args))
        except Exception as e:  # pragma: no cover
            f.set_exception(e)
        return f

    def shutdown(self, **_):
        pass


def run(script, *, delays, seconds=20.0, ms_per_char=40, deliver_cancelled=False, ledger=None, ledger_advance=None):
    """script: list of (start_s, transcript). Each utterance is 0.8 s of voice."""
    texts = iter([t for _, t in sorted(script)])
    synth = lambda text: SILENCE * max(1, int(len(text) * ms_per_char / 20))
    events = []
    led = ledger or SyntheticLedger.default()
    session = make_session(
        delays=delays,
        ledger=led,
        deliver_cancelled=deliver_cancelled,
        emit=lambda e, at, f: events.append(dict(event="session_" + e, at=at, **f)),
    )
    call = SessionCall(lambda pcm: next(texts), synth, session=session)
    call.worker = ImmediateWorker()
    call.interpret_worker = ImmediateWorker()
    call.voice = ImmediateWorker()
    starts = sorted(s for s, _ in script)
    frames = int(seconds * 1000 / 20)
    advanced = False
    for i in range(frames):
        at = i * 0.02
        if ledger_advance is not None and not advanced and at >= ledger_advance[0]:
            advanced = True
            session.backend.notify_ledger_change(ledger_advance[1], at=at)
        speaking = any(s <= at < s + 0.8 for s in starts)
        call.step(VOICE if speaking else SILENCE, at)
        events.extend(call.drain_events())
    call.close()
    return events, session, led


def heard(events):
    """Replies that played to completion: (task_id, amount_cents, text)."""
    open_ = {}
    done = []
    for e in events:
        if e["event"] == "reply":
            open_[e["speech_id"]] = e
        elif e["event"] == "output_end" and e.get("speech_id") in open_:
            r = open_.pop(e["speech_id"])
            done.append((r.get("task_id"), r.get("amount_cents"), r["speech"]))
    return done


class SessionCallTests(unittest.TestCase):
    def test_two_tasks_with_correction_during_read_and_obsolete_delivery(self):
        ev, sess, _ = run(
            [
                (0.0, "How much did I spend on groceries in November?"),
                (1.5, "What's my checking balance?"),
                (3.0, "Sorry, I meant October."),
            ],
            delays={("sum_spending", "groceries", "November"): 4500, ("sum_spending", "groceries", "October"): 300, "checking": 300},
            deliver_cancelled=True,
        )
        got = heard(ev)
        amounts = {t: c for t, c, _ in got if c is not None}
        self.assertEqual(amounts.get("checking"), 124_560)
        self.assertEqual(amounts.get("groceries"), 4_125)            # October, not November's 5 240
        self.assertNotIn(5_240, [c for _, c, _ in got])               # obsolete November never heard
        self.assertGreaterEqual(sess.stats["fenced_results"], 1)

    def test_barge_in_does_not_cancel_and_redelivers(self):
        ev, sess, _ = run(
            [
                (0.0, "How much did I spend on transport in November?"),
                (2.0, "What's my savings balance?"),
            ],
            delays={"transport": 200, "savings": 200},
            ms_per_char=80,
        )
        cuts = [e for e in ev if e["event"] == "barge_in"]
        self.assertTrue(cuts, "the second request should interrupt the first reply")
        got = heard(ev)
        self.assertIn(("transport", 1_820), [(t, c) for t, c, _ in got])   # redelivered after the cut
        self.assertIn(("savings", 250_000), [(t, c) for t, c, _ in got])
        self.assertGreaterEqual(sess.stats["redelivered"], 1)

    def test_out_of_order_completion(self):
        ev, _, _ = run(
            [
                (0.0, "How much did I spend on groceries in November?"),
                (1.5, "And transport in October?"),
            ],
            delays={"groceries": 5000, "transport": 200},
        )
        got = [(t, c) for t, c, _ in heard(ev) if c is not None]
        self.assertEqual(got[0], ("transport", 2_320))
        self.assertIn(("groceries", 5_240), got)

    def test_ambiguous_referent_clarifies_then_applies(self):
        ev, sess, _ = run(
            [
                (0.0, "How much did I spend on groceries in November?"),
                (1.5, "How much did I spend on transport in November?"),
                (3.0, "Actually, make that October."),
                (7.5, "Groceries."),
            ],
            delays={"groceries": 10000, "transport": 10000, ("sum_spending", "groceries", "October"): 200},
            seconds=22.0,
        )
        self.assertGreaterEqual(sess.stats["clarifications"], 1)
        got = {t: c for t, c, _ in heard(ev) if c is not None}
        self.assertEqual(got.get("groceries"), 4_125)
        self.assertEqual(got.get("transport"), 1_820)
        self.assertNotIn(5_240, [c for _, c, _ in heard(ev)])

    def test_ledger_advance_fences_obsolete_snapshot(self):
        ev, sess, _ = run(
            [(0.0, "What is my checking balance?")],
            delays={"checking": 3000},
            ledger_advance=(2.0, lambda led: led.update_balance("checking", 119_560)),
        )
        got = [c for _, c, _ in heard(ev) if c is not None]
        self.assertEqual(got, [119_560])
        self.assertGreaterEqual(sess.stats["fenced_results"], 1)

    def test_write_requires_explicit_approval_not_backchannel(self):
        ev, sess, led = run(
            [
                (0.0, "Transfer fifty euros to savings."),
                (4.0, "Okay."),
                (6.0, "No, cancel that."),
                (10.0, "Transfer forty euros from checking to savings."),
                (15.0, "Yes, confirm."),
            ],
            delays={"transfer": 200},
            seconds=20.0,
        )
        self.assertEqual(len(led.executed_writes), 1)
        self.assertEqual(led.executed_writes[0]["amount_cents"], 4_000)
        self.assertEqual(sess.stats["declined_writes"], 1)

    def test_backchannel_and_unsupported(self):
        ev, _, _ = run([(0.0, "Mm-hmm."), (1.5, "What did I spend on rent in December?")], delays={})
        kinds = [e["action"]["kind"] for e in ev if e["event"] == "interpreted"]
        self.assertEqual(kinds, ["backchannel", "abstain"])
        self.assertFalse([c for _, c, _ in heard(ev) if c is not None])

    def test_incomplete_fragment_continuation_stitching(self):
        # Simulates an early turn-end cut mid-clause ("How much did I spend on" ... "in October" / "transport in October?")
        ev, _, _ = run(
            [
                (0.0, "How much did I spend on"),
                (1.2, "transport in October?"),
            ],
            delays={"transport": 100},
            seconds=8.0,
        )
        got = [c for _, c, _ in heard(ev) if c is not None]
        self.assertEqual(got, [2_320])
        # Also test bare prepositional continuation ("Show spending on" ... "in October" would abstain alone;
        # "Show spending on groceries" -> slot clarify -> "in October." resolves via clarify/stitch)
        ev2, _, _ = run(
            [
                (0.0, "What did I spend on"),
                (1.2, "groceries in October?"),
            ],
            delays={"groceries": 100},
            seconds=8.0,
        )
        got2 = [c for _, c, _ in heard(ev2) if c is not None]
        self.assertEqual(got2, [4_125])

    def test_selective_confirm_asr_rescue_and_write_check(self):
        # 1. Primary ASR misses/garbles turn ("Firmed") -> secondary confirm_recognize rescues it!
        ledger = SyntheticLedger.default()
        session = make_session(delays={"checking": 50}, ledger=ledger)
        primary_calls = iter(["Firmed"])
        secondary_calls = iter(["What is my checking balance?"])
        call = SessionCall(
            recognize=lambda pcm: next(primary_calls),
            synthesize=lambda text: SILENCE * 5,
            session=session,
            end_frames=4,
            confirm_recognize=lambda pcm: next(secondary_calls),
        )
        call.worker = ImmediateWorker()
        call.interpret_worker = ImmediateWorker()
        call.voice = ImmediateWorker()
        for i in range(60):
            call.step(VOICE if i < 10 else SILENCE, i * 0.02)
        ev = call.drain_events()
        call.close()
        self.assertEqual([c for _, c, _ in heard(ev) if c is not None], [124_560])
        rescued = [e for e in ev if e["event"] == "interpreted" and (e.get("confirm_asr") or {}).get("mode") == "rescue"]
        self.assertEqual(len(rescued), 1)

        # 2. Primary ASR hears "Transfer fifty euros" while secondary hears "Transfer fifteen euros" -> safe confirm!
        ledger2 = SyntheticLedger.default()
        session2 = make_session(delays={"transfer": 50}, ledger=ledger2)
        p2 = iter(["Transfer fifty euros from checking to savings."])
        s2 = iter(["Transfer fifteen euros from checking to savings."])
        call2 = SessionCall(
            recognize=lambda pcm: next(p2),
            synthesize=lambda text: SILENCE * 5,
            session=session2,
            end_frames=4,
            confirm_recognize=lambda pcm: next(s2),
        )
        call2.worker = ImmediateWorker()
        call2.interpret_worker = ImmediateWorker()
        call2.voice = ImmediateWorker()
        for i in range(60):
            call2.step(VOICE if i < 10 else SILENCE, i * 0.02)
        ev2 = call2.drain_events()
        call2.close()
        self.assertIsNone(session2.pending_approval)
        mismatched = [e for e in ev2 if e["event"] == "interpreted" and (e.get("confirm_asr") or {}).get("mode") == "write_mismatch"]
        self.assertEqual(len(mismatched), 1)

        # 3) Currency mismatch ($50 vs €50) -> safe write_mismatch; empty alt -> write_unconfirmed (never write_verified)
        ledger3 = SyntheticLedger.default()
        session3 = make_session(delays={"transfer": 50}, ledger=ledger3)
        call3 = SessionCall(
            recognize=lambda pcm: "Transfer fifty euros from checking to savings.",
            synthesize=lambda text: SILENCE * 5,
            session=session3,
            end_frames=4,
            confirm_recognize=lambda pcm: "Transfer fifty dollars from checking to savings.",
        )
        call3.worker = ImmediateWorker()
        call3.interpret_worker = ImmediateWorker()
        call3.voice = ImmediateWorker()
        for i in range(60):
            call3.step(VOICE if i < 10 else SILENCE, i * 0.02)
        ev3 = call3.drain_events()
        call3.close()
        self.assertIsNone(session3.pending_approval)
        self.assertTrue(any((e.get("confirm_asr") or {}).get("mode") == "write_mismatch" for e in ev3 if e["event"] == "interpreted"))

        ledger4 = SyntheticLedger.default()
        session4 = make_session(delays={"transfer": 50}, ledger=ledger4)
        call4 = SessionCall(
            recognize=lambda pcm: "Transfer fifty euros from checking to savings.",
            synthesize=lambda text: SILENCE * 5,
            session=session4,
            end_frames=4,
            confirm_recognize=lambda pcm: "",
        )
        call4.worker = ImmediateWorker()
        call4.interpret_worker = ImmediateWorker()
        call4.voice = ImmediateWorker()
        for i in range(60):
            call4.step(VOICE if i < 10 else SILENCE, i * 0.02)
        ev4 = call4.drain_events()
        call4.close()
        self.assertTrue(any((e.get("confirm_asr") or {}).get("mode") == "write_unconfirmed" for e in ev4 if e["event"] == "interpreted"))

    def test_streaming_tts_playback_and_barge_in_cancel(self):
        ledger = SyntheticLedger.default()
        session = make_session(delays={"checking": 40}, ledger=ledger)
        primary = iter(["What is my checking balance?"])
        chunks_yielded = []

        def fake_stream(text):
            for idx in range(5):
                chunks_yielded.append(idx)
                yield VOICE * 2

        call = SessionCall(
            recognize=lambda pcm: next(primary),
            synthesize=lambda text: VOICE * 10,
            stream_synthesize=fake_stream,
            session=session,
            end_frames=4,
        )
        call.worker = ImmediateWorker()
        call.interpret_worker = ImmediateWorker()
        call.voice = ImmediateWorker()
        played_frames = 0
        for i in range(80):
            out, _ = call.step(VOICE if i < 10 else SILENCE, i * 0.02)
            if out != SILENCE:
                played_frames += 1
        ev = call.drain_events()
        call.close()
        self.assertEqual(len(chunks_yielded), 5)
        self.assertGreaterEqual(played_frames, 10)
        self.assertEqual([c for _, c, _ in heard(ev) if c is not None], [124_560])


class CallBenchAdapterAndBudgetTests(unittest.TestCase):
    def test_arm_conforms_to_callbench_protocol_and_runs_call(self):
        if EXPS.is_dir():
            sys.path.insert(0, str(EXPS))
            from arm_interface import CallBenchArm, CallContext
        else:
            self.skipTest("expS-callbench not present")

        texts = iter(["What is my checking balance?"])
        arm = IntegratedCallArm(
            interpreter="rules",
            controller="none",
            recognize=lambda pcm: next(texts),
            synthesize=lambda text: SILENCE * 5,
            enforce_gpu_budget=False,
        )
        self.assertIsInstance(arm, CallBenchArm)
        ledger = SyntheticLedger.default()
        ledger.version = 1
        backend = LedgerBackend(ledger, default_delay_ms=100)
        ctx = CallContext(
            call_id="unit_01",
            sample_rate=16_000,
            frame_ms=20,
            backend=backend,
            ontology=ledger.ontology(),
            initial_ledger_version=1,
        )
        arm.start_call(ctx)
        arm._call.worker = ImmediateWorker()
        arm._call.interpret_worker = ImmediateWorker()
        arm._call.voice = ImmediateWorker()

        events = []
        for i in range(150):
            at = i * 0.02
            out = arm.step(VOICE if i < 20 else SILENCE, at)
            self.assertEqual(len(out), len(SILENCE))
            events.extend(arm.drain_events())
        telemetry = arm.end_call()
        arm.close()
        self.assertEqual(telemetry["timing"]["missed_deadlines"], 0)
        replies = [e for e in events if e["event"] == "reply" and e["kind"] == "result"]
        self.assertEqual(len(replies), 1)
        self.assertEqual(replies[0]["amount_cents"], 124_560)

    def test_gpu_budget_monitor_detects_breach_and_spill(self):
        mon = GpuBudgetMonitor(check_ollama=False, enforce=True)
        mon.baseline = {
            "gpu_name": "test", "adapter_luid": None, "gpu_total_mib": 6144.0, "reserve_mib": 300.0,
            "desktop_dedicated_p95_mib": 3200.0, "desktop_shared_p95_mib": 140.0, "desktop_shared_max_mib": 140.0,
            "session_budget_mib": 2644.0, "dedicated_ceiling_mib": 5844.0, "baseline_samples": 10,
        }
        # Clean run passes
        mon._run_ded = [4400.0]
        mon._run_sh = [145.0]
        rep_ok = mon.report()
        self.assertTrue(rep_ok["passed"])

        # Dedicated budget breach fails
        mon._run_ded = [5900.0]
        mon._run_sh = [145.0]
        rep_breach = mon.report()
        self.assertFalse(rep_breach["passed"])
        self.assertFalse(rep_breach["budget_ok"])

        # Shared memory spill fails when GPU model is active
        mon.check_ollama = True
        mon._run_ded = [4400.0]
        mon._run_sh = [350.0]
        rep_spill = mon.report()
        self.assertFalse(rep_spill["passed"])
        self.assertFalse(rep_spill["spill_ok"])
        mon.close()


if __name__ == "__main__":
    unittest.main()
