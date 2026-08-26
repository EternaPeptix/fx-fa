import importlib.util
import pathlib
import unittest


REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
BENCH_PATH = REPO_ROOT / "deploy/cluster/bench-spec-tool.py"
SPEC = importlib.util.spec_from_file_location("bench_spec_tool", BENCH_PATH)
assert SPEC and SPEC.loader
BENCH = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BENCH)


class SpecToolBenchTest(unittest.TestCase):
    def test_requests_disable_target_reasoning(self) -> None:
        call_payload = BENCH.tool_payload("model", BENCH.shadow_messages("value"), 7)
        self.assertEqual(
            {"enable_thinking": False}, call_payload["chat_template_kwargs"]
        )
        call = {
            "id": "call-1",
            "message": {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call-1",
                        "type": "function",
                        "function": {
                            "name": BENCH.TOOL_NAME,
                            "arguments": "{\"payload\":\"value\"}",
                        },
                    }
                ],
            },
        }
        final_payload = BENCH.final_payload(
            "model", BENCH.shadow_messages("value"), call, {"sha256": "0" * 64}, 7
        )
        self.assertEqual(
            {"enable_thinking": False}, final_payload["chat_template_kwargs"]
        )

    def test_pure_tool_is_deterministic(self) -> None:
        first = BENCH.execute_tool("payload", 0)
        second = BENCH.execute_tool("payload", 0)
        self.assertEqual(first, second)
        self.assertEqual(64, len(first["sha256"]))

    def test_parsed_call_binds_exact_payload(self) -> None:
        response = {
            "choices": [
                {
                    "message": {
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call-1",
                                "type": "function",
                                "function": {
                                    "name": BENCH.TOOL_NAME,
                                    "arguments": '{"payload":"payload"}',
                                },
                            }
                        ],
                    }
                }
            ]
        }
        parsed = BENCH.parsed_call(response, "payload")
        self.assertEqual("call-1", parsed["id"])
        self.assertEqual({"payload": "payload"}, parsed["arguments"])


if __name__ == "__main__":
    unittest.main()
