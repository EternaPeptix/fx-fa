import json
import pathlib
import subprocess
import sys
import tempfile
import unittest


REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
RUNNER = REPO_ROOT / "deploy/mac/detached_process.py"


class DetachedProcessTest(unittest.TestCase):
    def test_start_status_stop_tracks_exact_process_identity(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = pathlib.Path(temporary)
            pid_file = root / "service.json"
            log_file = root / "service.log"
            sleeper = "import time; print('ready', flush=True); time.sleep(30)"
            start = subprocess.run(
                [
                    sys.executable,
                    str(RUNNER),
                    "start",
                    "--name",
                    "test-service",
                    "--pid-file",
                    str(pid_file),
                    "--log-file",
                    str(log_file),
                    "--working-directory",
                    str(root),
                    "--env",
                    "APODEX_TEST_VALUE=present",
                    "--",
                    sys.executable,
                    "-c",
                    sleeper,
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            started = json.loads(start.stdout)
            self.assertEqual("running", started["status"])
            self.assertEqual(["APODEX_TEST_VALUE"], started["environment_keys"])

            status = subprocess.run(
                [sys.executable, str(RUNNER), "status", "--pid-file", str(pid_file)],
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertEqual(started["pid"], json.loads(status.stdout)["pid"])

            stopped = subprocess.run(
                [sys.executable, str(RUNNER), "stop", "--pid-file", str(pid_file)],
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertEqual("stopped", json.loads(stopped.stdout)["status"])
            self.assertIn("ready", log_file.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
