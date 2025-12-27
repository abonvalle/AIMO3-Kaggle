"""Offline calibration utilities.

Learns weights for voting features from saved traces (see src.evaluation.save_thinking_trace).

Usage:
  python -m src.calibration --logs_dir logs --out src/learned_weights.json

This does NOT run during Kaggle inference; it produces a JSON you can paste
into config or load at runtime if desired.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

from src.logger import get_logger

logger = get_logger(__name__)


FEATURE_ORDER = [
    "bias",
    "code_success",
    "code_text_agree",
    "is_greedy",
    "has_boxed",
    "is_refinement",
    "is_verification",
    "low_temp",
    "temperature",
    "code_turns",
]


@dataclass(frozen=True)
class AttemptRow:
    is_correct: bool
    features: dict[str, float]


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None:
            return default
        return float(value)
    except Exception:
        return default


def _extract_attempt_features(attempt: dict[str, Any]) -> dict[str, float]:
    temp = _safe_float(attempt.get("temperature"), 1.0)
    return {
        "bias": 1.0,
        "code_success": 1.0 if attempt.get("code_success") else 0.0,
        "code_text_agree": 1.0 if attempt.get("code_text_agree") else 0.0,
        "is_greedy": 1.0 if attempt.get("is_greedy") else 0.0,
        "has_boxed": 1.0 if attempt.get("has_boxed") else 0.0,
        "is_refinement": 1.0 if attempt.get("is_refinement") else 0.0,
        "is_verification": 1.0 if attempt.get("is_verification") else 0.0,
        "low_temp": 1.0 if temp <= 0.3 else 0.0,
        "temperature": temp,
        "code_turns": _safe_float(attempt.get("code_turns"), 1.0),
    }


def load_attempt_rows_from_logs(logs_dir: str) -> list[AttemptRow]:
    rows: list[AttemptRow] = []

    if not os.path.isdir(logs_dir):
        raise ValueError(f"logs_dir not found: {logs_dir}")

    for name in os.listdir(logs_dir):
        if not name.endswith(".json"):
            continue
        path = os.path.join(logs_dir, name)
        try:
            with open(path, "r", encoding="utf-8") as f:
                trace = json.load(f)
        except Exception as e:
            logger.warning(f"Skipping unreadable trace {path}: {e}")
            continue

        is_correct_problem = bool(trace.get("is_correct"))
        for attempt in trace.get("attempts", []):
            feats = _extract_attempt_features(attempt)
            # Supervision signal: all attempts from a correct problem are treated as positive
            # only if they actually produced the expected answer.
            expected = trace.get("expected_answer")
            text_answer = attempt.get("text_answer")
            code_answer = attempt.get("code_answer")
            produced = None
            if code_answer is not None:
                produced = code_answer
            elif text_answer is not None:
                produced = text_answer

            is_correct_attempt = False
            if expected is not None and produced is not None:
                try:
                    is_correct_attempt = int(produced) == int(expected)
                except Exception:
                    is_correct_attempt = False
            else:
                # fall back: if the problem is marked correct and we can't tell which attempt,
                # treat attempts as weakly positive.
                is_correct_attempt = is_correct_problem

            rows.append(AttemptRow(is_correct=is_correct_attempt, features=feats))

    logger.info(f"Loaded {len(rows)} attempt rows from {logs_dir}")
    return rows


def fit_logistic_regression(
    rows: list[AttemptRow], l2: float = 1.0, iters: int = 400
) -> dict[str, float]:
    """Fit a tiny logistic regression (batch GD) to predict attempt correctness.

    This is intentionally dependency-light (no sklearn) and stable enough for offline calibration.
    """
    if not rows:
        raise ValueError("No rows to fit")

    X = np.array(
        [[r.features.get(f, 0.0) for f in FEATURE_ORDER] for r in rows],
        dtype=np.float64,
    )
    y = np.array([1.0 if r.is_correct else 0.0 for r in rows], dtype=np.float64)

    # Standardize continuous-ish features a bit (temperature, code_turns)
    # Keep binary features untouched.
    cont_idx = [FEATURE_ORDER.index("temperature"), FEATURE_ORDER.index("code_turns")]
    for j in cont_idx:
        mean = X[:, j].mean()
        std = X[:, j].std() + 1e-6
        X[:, j] = (X[:, j] - mean) / std

    w = np.zeros(X.shape[1], dtype=np.float64)

    def sigmoid(z: np.ndarray) -> np.ndarray:
        z = np.clip(z, -30, 30)
        return 1.0 / (1.0 + np.exp(-z))

    lr = 0.1
    for t in range(iters):
        p = sigmoid(X @ w)
        grad = (X.T @ (p - y)) / len(y)
        # L2 regularization except bias
        reg = l2 * w
        reg[0] = 0.0
        grad += reg
        w -= lr * grad
        if (t + 1) % 100 == 0:
            loss = -np.mean(y * np.log(p + 1e-9) + (1 - y) * np.log(1 - p + 1e-9))
            logger.info(f"iter {t + 1}/{iters} loss={loss:.4f}")

    weights = {f: float(wi) for f, wi in zip(FEATURE_ORDER, w)}
    return weights


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--logs_dir", default="logs", help="Directory with saved traces JSON"
    )
    ap.add_argument("--out", default="learned_weights.json", help="Output JSON path")
    ap.add_argument("--l2", type=float, default=1.0, help="L2 regularization")
    ap.add_argument("--iters", type=int, default=400, help="Training iterations")
    args = ap.parse_args(argv)

    rows = load_attempt_rows_from_logs(args.logs_dir)
    if not rows:
        logger.error(
            "No training rows found; run local evaluation with save_traces=True"
        )
        return 2

    weights = fit_logistic_regression(rows, l2=args.l2, iters=args.iters)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"feature_order": FEATURE_ORDER, "weights": weights}, f, indent=2)

    logger.info(f"Wrote learned weights to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
