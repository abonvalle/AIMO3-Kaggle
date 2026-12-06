"""
Logging configuration for AIMO Competition Solution.
"""

import logging
import os
from contextlib import contextmanager
from datetime import datetime
from typing import Any, Iterator

_CONFIGURED = False


def _env_bool(name: str, default: bool) -> bool:
    val = os.getenv(name)
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "y", "on"}


def configure_logging() -> None:
    """Configure root logging once.

    - Always logs to stdout.
    - Optionally logs to a file under LOG_DIR (default: logs/app.log).
    """
    global _CONFIGURED
    if _CONFIGURED:
        return

    log_level_name = os.getenv("LOG_LEVEL", "INFO").upper()
    log_level = getattr(logging, log_level_name, logging.INFO)
    log_dir = os.getenv("LOG_DIR", "logs")
    log_file = os.getenv("LOG_FILE", "app.log")
    log_to_file = _env_bool("LOG_TO_FILE", True)

    root = logging.getLogger()
    root.setLevel(log_level)

    fmt = logging.Formatter("%(asctime)s - %(levelname)s - %(name)s - %(message)s")

    # Avoid duplicating handlers if something else configured logging.
    existing = root.handlers[:] if root.handlers else []

    def _has_stream_handler() -> bool:
        return any(
            isinstance(h, logging.StreamHandler)
            and not isinstance(h, logging.FileHandler)
            for h in existing
        )

    def _has_file_handler(target_path: str) -> bool:
        for h in existing:
            if isinstance(h, logging.FileHandler):
                try:
                    if os.path.abspath(
                        getattr(h, "baseFilename", "")
                    ) == os.path.abspath(target_path):
                        return True
                except Exception:
                    continue
        return False

    if not _has_stream_handler():
        sh = logging.StreamHandler()
        sh.setLevel(log_level)
        sh.setFormatter(fmt)
        root.addHandler(sh)

    if log_to_file:
        os.makedirs(log_dir, exist_ok=True)
        file_path = os.path.join(log_dir, log_file)
        if not _has_file_handler(file_path):
            fh = logging.FileHandler(file_path, encoding="utf-8")
            fh.setLevel(log_level)
            fh.setFormatter(fmt)
            root.addHandler(fh)

    _CONFIGURED = True


class _InMemoryLogHandler(logging.Handler):
    def __init__(self, min_level: int = logging.INFO):
        super().__init__(level=min_level)
        self.records: list[dict[str, Any]] = []

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = record.getMessage()
        except Exception:
            msg = str(getattr(record, "msg", ""))

        self.records.append(
            {
                "ts": datetime.fromtimestamp(record.created).isoformat(
                    timespec="seconds"
                ),
                "level": record.levelname,
                "logger": record.name,
                "message": msg,
            }
        )


@contextmanager
def capture_log_records(
    min_level: int = logging.INFO,
) -> Iterator[list[dict[str, Any]]]:
    """Capture log records (INFO+ by default) across all modules during a block."""
    configure_logging()
    root = logging.getLogger()
    handler = _InMemoryLogHandler(min_level=min_level)
    root.addHandler(handler)
    try:
        yield handler.records
    finally:
        try:
            root.removeHandler(handler)
        except Exception:
            pass


def get_logger(name: str = __name__) -> logging.Logger:
    """Get a logger instance with the specified name."""
    configure_logging()
    return logging.getLogger(name)


# Configure on import for scripts that don't call get_logger early.
configure_logging()
