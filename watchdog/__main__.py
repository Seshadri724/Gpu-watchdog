"""Module entrypoint for `python -m watchdog`."""

import sys

from watchdog.cli import main

if __name__ == "__main__":
    sys.exit(main())
