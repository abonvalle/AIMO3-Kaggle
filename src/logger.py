"""
Logging configuration for AIMO Competition Solution.
"""

import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)


def get_logger(name: str = __name__) -> logging.Logger:
    """Get a logger instance with the specified name."""
    return logging.getLogger(name)
