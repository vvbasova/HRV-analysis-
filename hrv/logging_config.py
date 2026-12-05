"""Configure diagnostic logging for an individual analysis run."""

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def analysis_logging(
    logger: logging.Logger, log_path: Path, level: int | str = logging.INFO
) -> Iterator[None]:
    """Write diagnostics to stderr and an append-only UTF-8 log.

    Args:
        logger: Logger used by the analysis pipeline.
        log_path: Destination log file in an existing directory.
        level: Minimum diagnostic severity.

    Yields:
        Control to the analysis with temporary logging handlers installed.
    """
    previous_level = logger.level
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    file_handler = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    console_handler = logging.StreamHandler()
    for handler in (file_handler, console_handler):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(level)
    try:
        yield
    finally:
        for handler in (file_handler, console_handler):
            logger.removeHandler(handler)
        console_handler.close()
        file_handler.close()
        logger.setLevel(previous_level)
