"""Utilities for exporting successful solves as fine-tuning/training data."""

from __future__ import annotations

import json
import os
from datetime import datetime
from typing import Any, Optional

from src.logger import get_logger

logger = get_logger(__name__)


DEFAULT_SFT_SYSTEM_PROMPT = (
    "You are a careful mathematical problem solver. "
    "Solve the problem step by step and give the final answer as a single LaTeX boxed integer: \\\\boxed{n}."
)


def _final_answer_from_attempt(md: dict[str, Any]) -> Optional[int]:
    """Return the attempt's best available final integer, or None."""
    code_answer = md.get("code_answer")
    text_answer = md.get("text_answer")
    if md.get("code_success") and code_answer is not None:
        try:
            return int(code_answer)
        except Exception:
            return None
    if text_answer is None:
        return None
    try:
        return int(text_answer)
    except Exception:
        return None


def _attempt_quality_key(md: dict[str, Any]) -> tuple[int, int, int]:
    """Sort key where lower is better."""
    # Prefer code_success > boxed > other (shouldn't normally reach 'other').
    tier = 2
    if md.get("code_success"):
        tier = 0
    elif md.get("has_boxed"):
        tier = 1

    generated = (md.get("generated_text") or "").strip()
    length = len(generated)
    # Prefer having a boxed final in the text, even if code_success.
    has_boxed_text = 0 if "\\boxed" in generated else 1
    return (tier, has_boxed_text, length)


def _ensure_boxed_final(generated_text: str, answer: int) -> str:
    text = (generated_text or "").strip()
    if not text:
        return f"\\boxed{{{int(answer)}}}"

    # If the model already included a boxed answer anywhere, keep as-is.
    if "\\boxed" in text:
        return text

    # Otherwise append a clean boxed final line.
    if not text.endswith("\n"):
        text += "\n"
    return text + f"\\boxed{{{int(answer)}}}"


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
    output_format: str = "chat_best",
    system_prompt: str = DEFAULT_SFT_SYSTEM_PROMPT,
) -> Optional[str]:
    """Append a record for correct problems, suitable for later fine-tuning.

    output_format:
    - "chat_best" (default): emits a single best attempt in OpenAI-style chat JSONL:
        {"messages": [...], "meta": {...}}
    - "attempts": emits the previous multi-attempt format.

    If include_only_successful_attempts is True, we only keep attempts that
    produced the final predicted answer and look "confident" (boxed or code_success).
    """

    if predicted_answer != expected_answer:
        return None

    matching: list[dict[str, Any]] = []
    for md in attempts:
        final = _final_answer_from_attempt(md)
        if final is None or int(final) != int(predicted_answer):
            continue
        if include_only_successful_attempts and not (
            md.get("code_success") or md.get("has_boxed")
        ):
            continue
        matching.append(md)

    if not matching:
        return None

    # Default: pick the single best attempt for SFT.
    best = sorted(matching, key=_attempt_quality_key)[0]
    best_generated = (best.get("generated_text") or "").strip()
    best_generated = _ensure_boxed_final(best_generated, int(predicted_answer))

    if output_format == "attempts":
        keep: list[dict[str, Any]] = []
        for md in matching:
            generated = (md.get("generated_text") or "").strip()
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

        record: dict[str, Any] = {
            "ts": datetime.now().isoformat(timespec="seconds"),
            "problem_id": str(problem_id),
            "problem": problem,
            "expected_answer": int(expected_answer),
            "predicted_answer": int(predicted_answer),
            "attempts": keep,
        }
    else:
        record = {
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": problem},
                {"role": "assistant", "content": best_generated},
            ],
            "meta": {
                "ts": datetime.now().isoformat(timespec="seconds"),
                "problem_id": str(problem_id),
                "expected_answer": int(expected_answer),
                "predicted_answer": int(predicted_answer),
                "attempt_num": best.get("attempt_num"),
                "backend": best.get("backend"),
                "temperature": best.get("temperature"),
                "code_success": bool(best.get("code_success")),
                "has_boxed": bool(best.get("has_boxed")),
            },
        }

    out_path = os.path.join(output_dir, filename)
    _jsonl_append(out_path, record)
    logger.info(f"Exported training record for {problem_id} to {out_path}")
    return out_path
