"""Run the local src package without requiring an editable installation."""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from edgefl.cli import main  # noqa: E402

if __name__ == "__main__":
    if os.environ.get("EDGEFL_WORKER_OWNER") or os.environ.get("EDGEFL_WORKER_TOKEN"):
        from edgefl.experiments.ownership import register_worker

        register_worker()
    raise SystemExit(main())
