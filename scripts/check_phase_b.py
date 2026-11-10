"""Run the Phase A regression and Phase B verification suites with tiny fixtures."""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromNames(
        ["test_phase_a", "test_phase_b", "test_phase_b_panels"]
    )
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    raise SystemExit(0 if result.wasSuccessful() else 1)
