"""Run dependency-light foundation checks; never load research datasets."""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromName("test_phase_a")
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    raise SystemExit(0 if result.wasSuccessful() else 1)
