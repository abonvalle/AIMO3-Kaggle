"""
Testing and evaluation utilities for AIMO Competition Solution.
"""

import json
import os
from datetime import datetime

from src.data import split_train_validation
from src.solver import solve_math_problem, solve_math_problem_with_traces
from src.logger import get_logger, capture_log_records
from src.training_data import export_correct_attempts_jsonl

logger = get_logger(__name__)


def save_thinking_trace(
    output_dir: str,
    problem_id: str,
    problem_text: str,
    expected_answer: int,
    predicted_answer: int,
    all_metadata: list[dict],
    is_correct: bool,
    info_logs: list[dict] | None = None,
    run_metadata: dict | None = None,
) -> str:
    """
    Save the thinking trace for a problem to a JSON file.

    Args:
        output_dir: Directory to save traces
        problem_id: Problem identifier
        problem_text: The problem statement
        expected_answer: The correct answer
        predicted_answer: The model's predicted answer
        all_metadata: List of metadata dicts from each attempt (includes generated_text)
        is_correct: Whether the prediction was correct

    Returns:
        Path to the saved file
    """
    os.makedirs(output_dir, exist_ok=True)

    # Create trace data structure
    trace_data = {
        "problem_id": problem_id,
        "problem": problem_text,
        "expected_answer": expected_answer,
        "predicted_answer": predicted_answer,
        "is_correct": is_correct,
        "num_attempts": len(all_metadata),
        "attempts": [],
        "info_logs": info_logs or [],
        "run_metadata": run_metadata or {},
    }

    # Add each attempt's trace
    for i, metadata in enumerate(all_metadata):
        attempt_data = {
            "attempt_num": metadata.get("attempt_num", i + 1),
            "temperature": metadata.get("temperature", 0.0),
            "is_greedy": metadata.get("is_greedy", False),
            "is_refinement": metadata.get("is_refinement", False),
            "is_verification": metadata.get("is_verification", False),
            "code_success": metadata.get("code_success", False),
            "has_boxed": metadata.get("has_boxed", False),
            "code_answer": metadata.get("code_answer"),
            "text_answer": metadata.get("text_answer"),
            "code_text_agree": metadata.get("code_text_agree", False),
            "generated_text": metadata.get("generated_text", ""),
        }
        trace_data["attempts"].append(attempt_data)

    # Save to file
    status = "correct" if is_correct else "wrong"
    filename = f"{problem_id}_{status}.json"
    filepath = os.path.join(output_dir, filename)

    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(trace_data, f, indent=2, ensure_ascii=False)

    logger.debug(f"Saved trace to {filepath}")
    return filepath


def test_locally(
    num_samples: int = 5,
    val_size: float = 0.2,
    save_traces: bool = False,
    traces_dir: str | None = None,
    export_training_data: bool = True,
) -> None:
    """
    Test solution locally without sending to Kaggle.

    Args:
        num_samples: Number of validation problems to test
        val_size: Validation split size (default: 0.2)
        save_traces: Whether to save thinking traces to disk
        traces_dir: Directory to save traces (default: traces/<timestamp>)
    """
    logger.info("Starting local test mode")

    # Set up traces directory if saving
    if save_traces:
        if traces_dir is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            traces_dir = os.path.join("traces", timestamp)
        os.makedirs(traces_dir, exist_ok=True)
        logger.info(f"Saving thinking traces to: {traces_dir}")

    # Load and split data
    train_df, val_df = split_train_validation("reference.csv", val_size=val_size)

    # Test on sample of validation set
    test_set = val_df.head(num_samples)

    correct = 0
    exported = 0
    exported_problem_ids: set[str] = set()
    total = len(test_set)

    logger.info(f"Testing on {total} problems...")

    for idx, (_, row) in enumerate(test_set.iterrows()):
        problem_id = row["id"]
        problem_text = row["problem"]
        expected_answer = int(row["answer"])

        logger.info(f"Test {idx + 1}/{total}: Problem {problem_id}")

        info_logs = None
        all_metadata = None

        # If we need attempt texts (for traces or training export), run the trace-enabled solver.
        if save_traces or export_training_data:
            if save_traces:
                # Capture INFO logs from all modules for inclusion in the per-problem trace.
                with capture_log_records() as captured:
                    predicted_answer, all_metadata = solve_math_problem_with_traces(
                        problem_text
                    )
                info_logs = captured
            else:
                predicted_answer, all_metadata = solve_math_problem_with_traces(
                    problem_text
                )
        else:
            predicted_answer = solve_math_problem(problem_text)

        is_correct = predicted_answer == expected_answer
        correct += is_correct

        status = "✓ CORRECT" if is_correct else "✗ WRONG"
        logger.info(
            f"  {status} | Expected: {expected_answer}, Got: {predicted_answer}"
        )

        # Save trace if enabled
        if save_traces and all_metadata:
            assert traces_dir is not None
            save_thinking_trace(
                output_dir=traces_dir,
                problem_id=str(problem_id),
                problem_text=problem_text,
                expected_answer=expected_answer,
                predicted_answer=predicted_answer,
                all_metadata=all_metadata,
                is_correct=is_correct,
                info_logs=info_logs,
                run_metadata={
                    "mode": "local_test",
                    "idx": idx,
                    "total": total,
                },
            )

        # Save correct problems/attempts for later fine-tuning.
        if export_training_data and all_metadata is not None:
            pid = str(problem_id)
            if pid not in exported_problem_ids:
                out_path = export_correct_attempts_jsonl(
                    problem_id=pid,
                    problem=problem_text,
                    expected_answer=expected_answer,
                    predicted_answer=predicted_answer,
                    attempts=all_metadata,
                )
                if out_path:
                    exported += 1
                    exported_problem_ids.add(pid)

    accuracy = (correct / total) * 100
    logger.info(f"\n{'=' * 60}")
    logger.info(f"Local Test Results: {correct}/{total} correct ({accuracy:.1f}%)")
    if export_training_data:
        logger.info(f"Training examples exported: {exported}")
    if save_traces:
        logger.info(f"Traces saved to: {traces_dir}")
    logger.info(f"{'=' * 60}\n")
