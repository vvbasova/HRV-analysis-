"""Provide the original script entry point for HRV analysis."""

import sys
from pathlib import Path

if __package__:
    from hrv.pipeline import main
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from hrv.pipeline import main


if __name__ == "__main__":
    main()
