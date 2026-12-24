"""Check the aggregate exercise archive in CI without study dependencies or credentials."""

import subprocess
import sys
import unittest
from pathlib import Path


class RecoveryArchive(unittest.TestCase):
    def test_offline_replay(self):
        study = Path(__file__).resolve().parents[1] / "studies" / "exercise"
        for cmd in (["replay.py", "--check"], ["checks.py", "Offline"]):
            subprocess.run(
                [sys.executable, "-B", "-S", *cmd],
                cwd=study,
                check=True,
                timeout=30,
            )
