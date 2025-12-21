"""Helpers for loading learned voting weights.

This is optional: if you never run calibration, the solver uses fixed heuristics.
"""

from __future__ import annotations

import json
from typing import Optional

from src.logger import get_logger

logger = get_logger(__name__)


def load_learned_weights(path: str) -> Optional[dict[str, float]]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        weights = payload.get("weights")
        if not isinstance(weights, dict):
            return None
        # Ensure float
        out: dict[str, float] = {}
        for k, v in weights.items():
            try:
                out[str(k)] = float(v)
            except Exception:
                continue
        return out
    except FileNotFoundError:
        return None
    except Exception as e:
        logger.warning(f"Failed to load learned weights from {path}: {e}")
        return None
