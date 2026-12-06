"""Parse command-line options for HRV analysis."""

import argparse
from pathlib import Path


def parse_args(project_root: Path, argv: list[str] | None = None) -> argparse.Namespace:
    """Parse paths and logging level.

    Args:
        project_root: Base directory for default input and output paths.
        argv: Explicit arguments, or None to read the command line.

    Returns:
        Parsed command-line arguments.
    """
    parser = argparse.ArgumentParser(description="Analyze RR intervals from subject CSV files.")
    parser.add_argument(
        "-i",
        "--input-dir",
        type=Path,
        default=project_root / "data",
        help="Input directory containing subject_*.csv (default: project data/).",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=project_root / "output",
        help="Destination for reports, plots and logs (default: project output/).",
    )
    parser.add_argument(
        "--log-level",
        type=str.upper,
        choices=("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"),
        default="INFO",
        help="Minimum diagnostic logging level (default: INFO).",
    )
    return parser.parse_args(argv)
