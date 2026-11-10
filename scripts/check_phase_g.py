"""Run supervised A-G regressions and publish complete software evidence."""

import sys

from check_software import main

if __name__ == "__main__":
    sys.argv[1:1] = ["--phase", "g"]
    raise SystemExit(main())
