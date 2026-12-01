import unittest
from threading import Event
from unittest.mock import Mock

import numpy as np

from amount_audit import GAP_FRAMES, read_total, speech_windows
from call import Call, END_FRAMES, FRAME, MAX_FRAMES, SILENCE, START_FRAMES, STREAM_FRAMES, finance_answer
from replay import match_capture


VOICE = b"\x00\x10" * FRAME
GROCERIES = "How much did I spend on groceries in November?"
CHECKING = "What's my checking balance?"


class FinanceTests(unittest.TestCase):
    def test_reads_fixture_in_integer_cents(self):
        for text, tool, cents in (
            (GROCERIES, "sum_spending", 5240),
            ("Show spending on groceries in October.", "sum_spending", 4125),
            ("How much did I spend on transport in November?", "sum_spending", 1820),
            (CHECKING, "get_balance", 124560),
        ):
            with self.subTest(text=text):
                answer = finance_answer(text)
                self.assertEqual((answer["tool"], answer["amount_cents"]), (tool, cents))

    def test_refuses_write_and_does_not_execute_embedded_or_ambiguous_reads(self):
        for text, route in (
            ("Please transfer 50 euros to savings.", "refused_write"),
            (f"Delete that and {GROCERIES}", "refused_write"),
            (f"{GROCERIES} And transfer 50 euros.", "unsupported"),
            ("How much did I spend on groceries?", "unsupported"),
        ):
            with self.subTest(text=text):
                answer = finance_answer(text)
                self.assertEqual(answer["tool"], route)
                self.assertNotIn("amount_cents", answer)


class CallTests(unittest.TestCase):
    def test_controller_cut_submits_one_replacement_stream(self):
        controller = Mock(p_stop=0.9)
        controller.take_stop.return_value = 1.
        call = Call(None, lambda _: VOICE, stream_recognize=Mock(), controller=controller)
        self.addCleanup(call.close)
        call.playback, call.playing_since = VOICE * 4, 0.5
        # Count submissions without blocking a real decoder on an orphaned queue.
        call.worker.submit = Mock()
        call.step(VOICE, 1.)
        call.worker.submit.assert_called_once()
        self.assertIs(call.worker.submit.call_args.args[1], call.stream_queue)

    def run_frame(self, call, frame=SILENCE):
        self.at += 0.02
        return call.step(frame, self.at)

    def setUp(self):
        self.at = 0.0

    def end_utterance(self, call):
        for _ in range(END_FRAMES):
            self.assertEqual(self.run_frame(call), (SILENCE, None))
        self.assertIsNotNone(call.pending)
        return call.pending[1]

    def test_barge_in_cuts_same_frame_but_brief_noise_does_not(self):
        call = Call(lambda _: GROCERIES, lambda _: VOICE * 20)
        self.addCleanup(call.close)
        for _ in range(START_FRAMES):
            self.run_frame(call, VOICE)
        self.end_utterance(call).result(timeout=2)
        self.assertEqual(self.run_frame(call), (VOICE, 1))
        for _ in range(START_FRAMES - 1):
            self.assertEqual(self.run_frame(call, VOICE), (VOICE, 1))
        self.assertEqual(self.run_frame(call), (VOICE, 1))
        for _ in range(START_FRAMES - 1):
            self.assertEqual(self.run_frame(call, VOICE), (VOICE, 1))
        self.assertEqual(self.run_frame(call, VOICE), (SILENCE, None))
        for _ in range(10):
            self.assertEqual(self.run_frame(call), (SILENCE, None))
        cuts = [event for event in call.drain_events() if event["event"] == "barge_in"]
        self.assertEqual([(event["turn"], event["played_ms"]) for event in cuts], [(1, 120)])

    def test_barge_in_while_recognizing_discards_old_reply(self):
        recognizing, release = Event(), Event()
        prompts, outputs = iter((GROCERIES, CHECKING)), []

        def recognize(_):
            text = next(prompts)
            if text == GROCERIES:
                recognizing.set()
                if not release.wait(timeout=3):
                    raise RuntimeError("Test did not release recognition")
            return text

        def synthesize(text):
            outputs.append(text)
            return VOICE

        call = Call(recognize, synthesize)
        self.addCleanup(call.close)
        self.addCleanup(release.set)
        for _ in range(START_FRAMES):
            self.run_frame(call, VOICE)
        stale = self.end_utterance(call)
        self.assertTrue(recognizing.wait(timeout=2))
        for _ in range(START_FRAMES):
            self.assertEqual(self.run_frame(call, VOICE), (SILENCE, None))
        replacement = self.end_utterance(call)
        release.set()
        self.assertIsNone(stale.result(timeout=2))
        replacement.result(timeout=2)
        self.assertEqual(self.run_frame(call), (VOICE, 2))
        self.assertEqual(outputs, [finance_answer(CHECKING)["speech"]])
        events = call.drain_events()
        self.assertEqual([event["turn"] for event in events if event["event"] == "reply"], [2])

    def test_overlong_input_is_discarded_until_quiet(self):
        call = Call(lambda _: self.fail("Overlong turn was dispatched"), lambda _: VOICE)
        self.addCleanup(call.close)
        for _ in range(MAX_FRAMES + START_FRAMES):
            self.assertEqual(self.run_frame(call, VOICE), (SILENCE, None))
        for _ in range(END_FRAMES):
            self.run_frame(call)
        self.assertIsNone(call.pending)
        self.assertEqual([e["event"] for e in call.drain_events()], ["speech_start", "utterance_too_long"])

    def test_stream_makes_progress_before_endpoint_and_matches_batch_pcm(self):
        batch, streamed = [], []
        first_chunk = Event()

        def stream(chunks, _):
            for chunk in chunks:
                streamed.append(chunk)
                first_chunk.set()
            return GROCERIES, 0

        def recognize(pcm):
            batch.append(pcm)
            return GROCERIES

        streaming = Call(None, lambda _: VOICE, stream_recognize=stream)
        incumbent = Call(recognize, lambda _: VOICE)
        self.addCleanup(streaming.close)
        self.addCleanup(incumbent.close)
        frames = [SILENCE] * 5 + [VOICE] * 8 + [SILENCE] * 10 + [VOICE] * 8
        for frame in frames:
            self.run_frame(streaming, frame)
            self.run_frame(incumbent, frame)
        self.assertTrue(first_chunk.wait(timeout=2))
        self.assertEqual(len(streamed[0]), STREAM_FRAMES * len(SILENCE))
        self.end_utterance(streaming).result(timeout=2)
        self.end_utterance(incumbent).result(timeout=2)
        self.assertEqual(b"".join(streamed), batch[0])

    def test_overlong_and_closed_streams_cancel_without_a_reply(self):
        ended = []
        started = Event()

        def stream(chunks, cancelled):
            started.set()
            list(chunks)
            ended.append(cancelled.is_set())
            return GROCERIES, 0

        def synthesize(_):
            self.fail("Discarded stream synthesized a reply")

        call = Call(None, synthesize, stream_recognize=stream)
        try:
            for _ in range(START_FRAMES):
                self.run_frame(call, VOICE)
            self.assertTrue(started.wait(timeout=2))
            overlong = call.stream_job[1]
            for _ in range(MAX_FRAMES):
                self.run_frame(call, VOICE)
            self.assertIsNone(overlong.result(timeout=2))
            for _ in range(END_FRAMES):
                self.run_frame(call)
            started.clear()
            for _ in range(START_FRAMES):
                self.run_frame(call, VOICE)
            self.assertTrue(started.wait(timeout=2))
        finally:
            call.close()
        self.assertEqual(ended, [True, True])


class CaptureTests(unittest.TestCase):
    def test_matches_capture_across_blocks_with_callback_timestamps(self):
        rng = np.random.default_rng(31)
        samples = rng.integers(-2000, 2000, FRAME * 15, dtype="<i2")
        frames = [(1.0 + i * 0.02, row.tobytes()) for i, row in enumerate(samples.reshape(-1, FRAME))]
        reference = samples[FRAME * 3 + 10 : FRAME * 12 + 10].tobytes()
        start, end, score = match_capture(reference, frames, near=1.06, min_score=0.8)
        self.assertAlmostEqual(start, 1.06)
        self.assertAlmostEqual(end, 1.24)
        self.assertEqual(score, 1.0)
        self.assertIsNone(match_capture(reference, [(at, SILENCE) for at, _ in frames], 1.06, 0.8))

    def test_audit_accepts_complete_totals_and_preserves_wrong_values_for_scoring(self):
        self.assertEqual(
            read_total("In November, your sample grocery spending was 52 euros and 40 cents."),
            ("groceries", 5_240),
        )
        self.assertEqual(
            read_total("In November, your sample transport spending was €18.20."),
            ("transport", 1_820),
        )
        self.assertEqual(
            read_total("In November, your sample transport spending was €18.02."),
            ("transport", 1_802),
        )
        self.assertIsNone(read_total("In November, your sample transport spending was 18 euros and 20"))
        self.assertIsNone(read_total("In November, your sample transport spending was €18.2"))
        self.assertIsNone(read_total("The individual transaction amounts were 18 euros and 20 cents."))

    def test_audit_reads_label_first_totals(self):
        self.assertEqual(read_total("Groceries in November: 52 euros and 40 cents."), ("groceries", 5_240))
        self.assertEqual(read_total("Transport in November, €18.20."), ("transport", 1_820))
        self.assertIsNone(read_total("Groceries in November: 52 euros and"))
        self.assertEqual(finance_answer(GROCERIES, "label-first")["speech"], "Groceries in November: 52 euros and 40 cents. "
                         "The individual transaction amounts were 23 euros and 10 cents, 17 euros and 80 cents, 11 euros and 50 cents.")

    def test_audit_timestamps_the_last_active_block_independently_of_the_pause(self):
        chunks = [SILENCE, VOICE, VOICE, *([SILENCE] * GAP_FRAMES), VOICE, SILENCE]
        frames = [(block / 50, pcm) for block, pcm in enumerate(chunks)]
        text = iter(("In November.", "In November, your sample transport spending was €18.20."))
        first, second = speech_windows(frames, lambda _: next(text))
        self.assertEqual((first.at, first.total), (0.04, None))
        self.assertEqual((second.at, second.total), (frames[-2][0], ("transport", 1_820)))


    def test_audit_credits_a_leading_figure_only_after_its_context(self):
        chunks = [VOICE, *([SILENCE] * (GAP_FRAMES + 1)), VOICE, *([SILENCE] * (GAP_FRAMES + 1)), VOICE]
        frames = [(block / 50, pcm) for block, pcm in enumerate(chunks)]
        texts = ("52 euros and 40 cents.", "That is your sample groceries spending in November.", "52 euros.")
        figure, context, cut = speech_windows(frames, lambda _, text=iter(texts): next(text))
        self.assertEqual(figure.total, ("groceries", 5_240))
        self.assertEqual((figure.at, figure.confirmed_at), (0.0, context.at))
        self.assertIsNone(cut.total)

    def test_figure_first_phrasing_leads_with_the_amount(self):
        answer = finance_answer(GROCERIES, "figure-first")
        self.assertTrue(answer["speech"].startswith("52 euros and 40 cents. That is your sample groceries"))
        self.assertEqual(answer["amount_cents"], 5_240)

class ResamplerTests(unittest.TestCase):
    def chain(self, frequency, blocks=50):
        from audio import Resampler
        up, down = Resampler(3, up=True), Resampler(3, up=False)
        t = np.arange(FRAME * blocks) / 16_000
        x = (8_000 * np.sin(2 * np.pi * frequency * t)).astype("<i2")
        y = b"".join(down(np.frombuffer(up(x[i : i + FRAME]), dtype="<i2")) for i in range(0, len(x), FRAME))
        y = np.frombuffer(y, dtype="<i2").astype(float)
        return np.std(y[2_000:-2_000]) / np.std(x[2_000:-2_000].astype(float)), len(y) == len(x)

    def test_fir_chain_is_flat_through_speech_band_and_keeps_block_lengths(self):
        for frequency in (300, 3_000, 6_000, 7_000):
            gain, same_length = self.chain(frequency)
            self.assertTrue(same_length)
            self.assertGreater(gain, 0.95, frequency)
        self.assertLess(self.chain(7_950)[0], 0.8)


if __name__ == "__main__":
    unittest.main()
