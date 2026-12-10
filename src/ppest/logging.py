import logging
import os
import pathlib
import sys


def create_logger(path: str | os.PathLike | None = None) -> logging.Logger:
    """Creates and configures a logger for tracking experiment progress.

    The logger is configured to output to standard out (`sys.stdout`) at the
    INFO level. If a file path is provided, it will also append the log messages
    to that file. Existing handlers are cleared to prevent duplicate logging.

    Args:
        path: Optional file path to save the log output. The parent directory
            must exist.

    Returns:
        A configured `logging.Logger` instance.

    Raises:
        IOError: If a `path` is provided but its parent directory does not
            exist.
    """

    level = logging.INFO
    formatter = logging.Formatter("%(message)s")

    logger = logging.getLogger(__name__)
    logger.setLevel(level)
    logger.handlers.clear()

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setLevel(level)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    if path is not None:
        if not pathlib.Path(path).parent.exists():
            raise IOError(f"The parent of '{path}' does not exist.")

        file_handler = logging.FileHandler(path, mode="a")
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    logger.propagate = False

    return logger
