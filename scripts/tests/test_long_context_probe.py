import importlib.util
import pathlib
import unittest


REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
PROBE_PATH = REPO_ROOT / "deploy/mac/probe-long-context.py"
SPEC = importlib.util.spec_from_file_location("probe_long_context", PROBE_PATH)
assert SPEC and SPEC.loader
PROBE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PROBE)


class LongContextProbeTest(unittest.TestCase):
    def test_repetition_split_is_exact_and_places_three_needles(self) -> None:
        self.assertEqual((10, 40, 40, 10), PROBE.split_repetitions(100))
        self.assertEqual(101, sum(PROBE.split_repetitions(101)))
        content = PROBE.build_content(101, " x")
        offsets = [content.index(value) for _, value in PROBE.NEEDLES]
        self.assertEqual(offsets, sorted(offsets))
        for _, value in PROBE.NEEDLES:
            self.assertEqual(1, content.count(value))

    def test_tool_schema_and_expected_arguments_share_keys(self) -> None:
        schema = PROBE.tool_definition()["function"]["parameters"]
        self.assertEqual(list(PROBE.expected_arguments()), schema["required"])
        self.assertFalse(schema["additionalProperties"])


if __name__ == "__main__":
    unittest.main()
