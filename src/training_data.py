"""Utilities for exporting successful solves as fine-tuning/training data."""

from __future__ import annotations

import json
import os
from datetime import datetime
from typing import Any, Optional

from src.logger import get_logger

logger = get_logger(__name__)


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _jsonl_append(path: str, record: dict[str, Any]) -> None:
    _ensure_dir(os.path.dirname(path) or ".")
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def export_correct_attempts_jsonl(
    *,
    problem_id: str,
    problem: str,
    expected_answer: int,
    predicted_answer: int,
    attempts: list[dict],
    output_dir: str = "training_data",
    filename: str = "correct_attempts.jsonl",
    include_only_successful_attempts: bool = True,
) -> Optional[str]:
    """Append a record for correct problems, suitable for later fine-tuning.

    The record stores the problem and one or more model outputs (attempts).

    Notes:
    - We keep this format simple and stable: one JSON object per line.
    - If include_only_successful_attempts is True, we only keep attempts that
      produced the final predicted answer and look "confident" (boxed or code_success).
    """

    if predicted_answer != expected_answer:
        return None

    keep: list[dict[str, Any]] = []
    for md in attempts:
        generated = md.get("generated_text") or ""
        text_answer = md.get("text_answer")
        code_answer = md.get("code_answer")
        final = code_answer if md.get("code_success") and code_answer is not None else text_answer

        if final is None:
            continue

        if int(final) != int(predicted_answer):
            continue

        if include_only_successful_attempts:
            if not (md.get("code_success") or md.get("has_boxed")):
                continue

        keep.append(
            {
                "attempt_num": md.get("attempt_num"),
                "backend": md.get("backend"),
                "temperature": md.get("temperature"),
                "code_success": bool(md.get("code_success")),
                "has_boxed": bool(md.get("has_boxed")),
                "code_answer": md.get("code_answer"),
                "text_answer": md.get("text_answer"),
                "generated_text": generated,
            }
        )

    if not keep:
        # Still record the problem as correct, but without attempts, if you want.
        # For now, skip to avoid exporting low-signal data.
        return None

    record = {
        "ts": datetime.now().isoformat(timespec="seconds"),
        "problem_id": str(problem_id),
        "problem": problem,
        "expected_answer": int(expected_answer),
        "predicted_answer": int(predicted_answer),
        "attempts": keep,
    }

    out_path = os.path.join(output_dir, filename)
    _jsonl_append(out_path, record)
    logger.info(f"Exported training record for {problem_id} to {out_path}")
    return out_path
