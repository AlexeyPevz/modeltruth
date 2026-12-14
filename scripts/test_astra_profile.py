import io
import json
import unittest
from contextlib import redirect_stdout, redirect_stderr
from unittest.mock import patch

import astra_profile as profile


class AstraProfileTest(unittest.TestCase):
    def test_exact_samples(self):
        plain, tool, extra = (profile.sample("model", k) for k in profile.KINDS)
        self.assertEqual(plain, {
            "model": "model", "stream": True, "store": False,
            "instructions": "If echo is available call it with the answer as nonce, otherwise reply only with the answer.",
            "input": [{"role": "user", "content": [
                {"type": "input_text", "text": "Return exactly 123456789012"}
            ]}],
            "reasoning": {"effort": "low"},
        })
        echo = {
            "type": "function", "name": "echo", "strict": True,
            "description": "Echo the supplied nonce unchanged.",
            "parameters": {
                "type": "object", "properties": {"nonce": {"type": "string"}},
                "required": ["nonce"], "additionalProperties": False,
            },
        }
        self.assertEqual(tool, dict(plain, tools=[echo],
                                   tool_choice={"type": "function", "name": "echo"}))
        self.assertEqual(extra, dict(tool, tools=[
            echo, dict(echo, name="unused", description="Do not use.")
        ]))

    def test_profiles(self):
        for counts, expected in [
            ((36, 71, 88), ("6.3", 0)),
            ((36, 81, 108), ("6.2", 0)),
            ((46, 81, 98), ("6.3", 10)),
            ((34, 79, 106), ("6.2", -2)),
            ((36, 71, 89), (None, None)),
        ]:
            with self.subTest(counts=counts):
                self.assertEqual(profile.classify(counts), expected)

    def test_sse_completed(self):
        stream = io.BytesIO(
            b": keepalive\r\n\r\n"
            b'data: {"type":"response.created"}\r\n\r\n'
            b"event: response.completed\r\n"
            b'data: {"type":"response.completed",\r\n'
            b'data: "response":{"status":"completed","usage":{"input_tokens":71}}}\r\n\r\n'
            b"data: [DONE]\r\n\r\n"
        )
        self.assertEqual(profile.input_tokens(stream), 71)

    def test_invalid_sse(self):
        for payload in [
            "[DONE]", "not-json", '{"type":"response.failed"}',
            '{"type":"response.incomplete"}', '{"type":"error"}',
            '{"type":"response.completed","response":{}}',
            *[json.dumps({"type": "response.completed",
                          "response": {"usage": {"input_tokens": n}}})
              for n in (True, 0, -1, "36", None)],
        ]:
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                profile.input_tokens(io.BytesIO(f"data: {payload}\n\n".encode()))

    @patch.object(profile, "request")
    def test_opt_in_required(self, request):
        with redirect_stdout(io.StringIO()):
            self.assertEqual(profile.main([]), 0)
            self.assertEqual(profile.main(["--model", "model",
                                           "--base-url", "https://example.invalid/v1"]), 0)
        request.assert_not_called()

    @patch.dict(profile.os.environ, {"MODELTRUTH_API_KEY": "offline-placeholder"})
    def test_cli_offline(self):
        for counts, expected in [
            ((36, 71, 88), 0), ((36, 81, 108), 1),
            ((37, 72, 89), 1), ((36, 71, 89), 1),
        ]:
            with self.subTest(counts=counts), \
                    patch.object(profile, "request", side_effect=counts) as request, \
                    redirect_stdout(io.StringIO()) as out, \
                    redirect_stderr(io.StringIO()) as err:
                status = profile.main(["--run", "--model", "model",
                                       "--base-url", "https://example.invalid/v1"])
                self.assertEqual(status, expected)
                self.assertEqual([call.args[2] for call in request.call_args_list],
                                 [profile.sample("model", k) for k in profile.KINDS])
                self.assertIn("not proof", out.getvalue())
                self.assertEqual("WARNING" in err.getvalue(), bool(expected))


if __name__ == "__main__":
    unittest.main()
