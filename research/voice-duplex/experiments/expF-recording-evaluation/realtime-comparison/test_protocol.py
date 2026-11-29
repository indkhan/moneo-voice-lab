"""Offline regressions for the Realtime proposal comparator."""

import base64
import json
import unittest
from unittest.mock import Mock

import numpy as np

import compare


def function_call(name="abstain", arguments="{}", **fields):
    return {"type": "function_call", "name": name, "arguments": arguments, **fields}


class ProtocolTests(unittest.TestCase):
    def test_manual_commit_before_response_and_only_generated_audio_sent(self):
        call = function_call("draft_expense", '{"merchant":"Lidl","amount_minor":50,"currency":"EUR"}')
        response = {"status": "completed", "output": [{"type": "message"}, call]}
        sock = Mock()
        sock.recv.side_effect = map(json.dumps, [
            {"type": "session.created"},
            {"type": "session.updated", "session": {"model": compare.MODEL}},
            {"type": "input_audio_buffer.committed"},
            {"type": "response.function_call_arguments.done", "arguments": "{}"},
            {"type": "response.done", "response": response},
        ])
        pcm = b"\x05\x00" * 4800
        result = compare.classify(sock, pcm)
        self.assertEqual(result["prediction"], {"op": "draft_expense", "merchant": "Lidl",
                                                "amount_minor": 50, "currency": "EUR"})
        sent = [json.loads(c.args[0]) for c in sock.send.call_args_list]
        self.assertEqual([s["type"] for s in sent], ["session.update", "input_audio_buffer.append",
                                                     "input_audio_buffer.commit", "response.create"])
        self.assertEqual(sent[0]["session"]["audio"]["input"], {
            "format": {"type": "audio/pcm", "rate": 24000}, "turn_detection": None, "noise_reduction": None,
        })
        self.assertEqual(set(sent[1]), {"type", "audio"})
        self.assertEqual(base64.b64decode(sent[1]["audio"]), pcm)

    def test_incomplete_and_extra_actions_do_not_earn_abstention_credit(self):
        invalid = [
            {"status": "incomplete", "output": [function_call()]},
            {"status": "completed", "output": [function_call(status="in_progress")]},
            {"status": "completed", "output": [function_call(), function_call()]},
            {"status": "completed", "output": [{"type": "message"}]},
            {"status": "completed", "output": [function_call(arguments="{")]},
            {"status": "completed", "output": [function_call(arguments='{"op":"abstain"}')]},
            {"status": "completed", "output": [function_call("unlisted_tool")]},
        ]
        for response in invalid:
            with self.subTest(response=response):
                self.assertIsNone(compare.prediction(response))
        self.assertEqual(compare.prediction({"status": "completed", "output": [function_call()]}),
                         {"op": "abstain"})
        scored = compare.evaluate(compare.slots.read_cases(), [{"id": "coffee", "prediction": None}])
        self.assertEqual(scored["outcomes"]["invalid"], 1)
        self.assertEqual(scored["outcomes"]["missing"], 17)

    def test_rejected_configuration_stops_before_audio(self):
        sock = Mock()
        sock.recv.side_effect = map(json.dumps, [
            {"type": "session.created"}, {"type": "error", "error": {"code": "invalid_request_error"}},
        ])
        with self.assertRaisesRegex(RuntimeError, "invalid_request_error"):
            compare.classify(sock, b"")
        self.assertEqual(sock.send.call_count, 1)

    def test_resample_keeps_duration_and_flushes_the_tail(self):
        before = np.full(16000, 1000, dtype="<i2")
        after = np.frombuffer(compare.wire_pcm(before.tobytes()), dtype="<i2")
        self.assertEqual(len(after), 24000)
        self.assertLessEqual(abs(int(after[-1]) - 1000), 1)


if __name__ == "__main__":
    unittest.main()
