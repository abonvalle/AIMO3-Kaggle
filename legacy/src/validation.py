"""
Answer validation utilities for AIMO Competition Solution.
Validates answers against problem constraints and sanity checks.
Includes answer reasonableness checking.
"""

import re
from collections.abc import Sequence
from typing import Optional, Tuple

from src.config import (
    ENABLE_ANSWER_BOUNDS_CHECK,
    DEFAULT_ANSWER_LOWER_BOUND,
    DEFAULT_ANSWER_UPPER_BOUND,
)
from src.logger import get_logger

logger = get_logger(__name__)


# AIMO competition answers are guaranteed to lie in [0, 99999].
# Enforcing this at the very end prevents invalid Kaggle submissions
# when a model emits an out-of-range integer.
AIMO_ANSWER_MIN = 0
AIMO_ANSWER_MAX = 99999
AIMO_ANSWER_MOD = 100000


def extract_constraints(problem: str) -> dict[str, int | bool]:
    """
    Extract numerical constraints from problem text.

    Args:
        problem: Problem text

    Returns:
        Dictionary of constraints
    """
    constraints = {}
    problem_lower = problem.lower()

    # Look for modulo constraints: "mod 1000", "modulo 1000000007", "mod 10^5", "mod 10^{5}"
    mod_patterns = [
        r"(?:find|compute|what is).*?(?:mod|modulo)\s*(\d+)",
        r"remainder.*?(?:divided by|when dividing by)\s*(\d+)",
        r"mod\s*(\d+)\s*$",
        r"modulo\s*(\d+)",
        r"mod\s*10\s*\^\s*\{?(\d+)\}?",
        r"modulo\s*10\s*\^\s*\{?(\d+)\}?",
        r"\(\s*mod\s*10\s*\^\s*\{?(\d+)\}?\s*\)",
    ]

    for pattern in mod_patterns:
        match = re.search(pattern, problem_lower)
        if match:
            if "10" in pattern and "^" in pattern:
                constraints["modulo"] = 10 ** int(match.group(1))
            else:
                constraints["modulo"] = int(match.group(1))
            break

    # Check if answer should be strictly positive
    if any(
        phrase in problem_lower
        for phrase in [
            "positive integer",
            "positive integers",
            "natural number",
            "natural numbers",
        ]
    ):
        constraints["positive"] = True

    # Check if answer should be non-negative
    if "non-negative" in problem_lower or "nonnegative" in problem_lower:
        constraints["non_negative"] = True

    # Counting-style questions typically allow 0 unless explicitly stated otherwise
    if any(
        phrase in problem_lower for phrase in ["how many", "number of ways", "count"]
    ):
        constraints["non_negative"] = True

    # Look for explicit bounds
    bound_match = re.search(r"(\d+)\s*[<≤]\s*n\s*[<≤]\s*(\d+)", problem_lower)
    if bound_match:
        constraints["lower_bound"] = int(bound_match.group(1))
        constraints["upper_bound"] = int(bound_match.group(2))

    # Look for "less than" constraints
    less_than_match = re.search(r"less than\s*(\d+)", problem_lower)
    if less_than_match:
        constraints["upper_bound"] = int(less_than_match.group(1)) - 1

    # Look for answer range hints (common in AIMO)
    if "between 0 and 999" in problem_lower:
        constraints["lower_bound"] = 0
        constraints["upper_bound"] = 999

    return constraints


# Problem type to expected answer range mapping
PROBLEM_TYPE_BOUNDS = {
    "counting": (0, 10**12),  # Counting problems: non-negative
    "combinatorics": (0, 10**15),  # Large combinatorial numbers
    "number_theory": (0, 10**9),  # Usually bounded by problem constraints
    "geometry": (0, 10**6),  # Often areas, lengths - usually smaller
    "algebra": (-(10**9), 10**9),  # Can be negative
    "probability": (0, 10**6),  # Often expressed as fractions -> integers
    "general": (DEFAULT_ANSWER_LOWER_BOUND, DEFAULT_ANSWER_UPPER_BOUND),
}


def check_answer_reasonableness(
    answer: int,
    problem: str,
    problem_type: str = "general",
    all_attempts: Sequence[int | None] | None = None,
) -> Tuple[bool, float, str]:
    """
    Check if an answer is reasonable based on multiple heuristics.

    Args:
        answer: The proposed answer
        problem: Problem text
        problem_type: Classified problem type
        all_attempts: List of all answer attempts (for outlier detection)

    Returns:
        Tuple of (is_reasonable, confidence, reason)
    """
    if not ENABLE_ANSWER_BOUNDS_CHECK:
        return True, 1.0, "Bounds checking disabled"

    confidence = 1.0
    issues = []

    # 1. Check against problem type bounds
    lower, upper = PROBLEM_TYPE_BOUNDS.get(problem_type, PROBLEM_TYPE_BOUNDS["general"])
    if answer < lower:
        issues.append(f"Below expected range for {problem_type}")
        confidence *= 0.7
    elif answer > upper:
        issues.append(f"Above expected range for {problem_type}")
        confidence *= 0.7

    # 2. Check for "magic" suspicious values
    suspicious_values = [
        (0, "Zero is often a default, not computed"),
        (-1, "Negative one often indicates error"),
        (999999999, "Looks like a placeholder/overflow"),
        (1000000007, "Common modulo value, might be error"),
    ]
    for suspicious, reason in suspicious_values:
        if answer == suspicious:
            issues.append(reason)
            confidence *= 0.8

    # 3. Outlier detection if we have multiple attempts
    if all_attempts and len(all_attempts) >= 2:
        valid_attempts = [a for a in all_attempts if a is not None]
        if valid_attempts:
            # Check if answer is a significant outlier
            sorted_attempts = sorted(valid_attempts)
            median = sorted_attempts[len(sorted_attempts) // 2]

            if median != 0 and answer != 0:
                ratio = max(answer, median) / min(abs(answer), abs(median))
                if ratio > 100:  # More than 100x different from median
                    issues.append(
                        f"Significant outlier (ratio={ratio:.0f}x from median)"
                    )
                    confidence *= 0.5

    # 4. Check problem text for clues about expected answer magnitude
    problem_lower = problem.lower()

    # If problem mentions "small" or limited range
    if any(phrase in problem_lower for phrase in ["smallest", "minimum", "least"]):
        if answer > 10**6:
            issues.append("Answer seems large for a 'smallest/minimum' problem")
            confidence *= 0.8

    # If problem mentions specific bounds
    if "between 0 and" in problem_lower:
        bound_match = re.search(r"between 0 and (\d+)", problem_lower)
        if bound_match:
            upper_bound = int(bound_match.group(1))
            if answer < 0 or answer > upper_bound:
                issues.append(f"Outside stated range [0, {upper_bound}]")
                confidence *= 0.5

    # 5. Check for digit patterns that suggest bugs
    answer_str = str(abs(answer))
    if len(answer_str) > 3:
        # Repeated digits might indicate overflow or bug
        if len(set(answer_str)) == 1:  # All same digit
            issues.append("Repeated digit pattern (possible overflow)")
            confidence *= 0.6

    is_reasonable = len(issues) == 0 or confidence >= 0.5
    reason = "; ".join(issues) if issues else "Reasonable"

    if issues:
        logger.debug(
            f"Answer {answer} reasonableness issues: {reason} (confidence={confidence:.2f})"
        )

    return is_reasonable, confidence, reason


def rank_answers_by_reasonableness(
    answers: Sequence[int | None], problem: str, problem_type: str = "general"
) -> list[Tuple[int, float]]:
    """
    Rank a list of answers by their reasonableness scores.

    Args:
        answers: List of candidate answers
        problem: Problem text
        problem_type: Classified problem type

    Returns:
        List of (answer, confidence) sorted by confidence descending
    """
    scored_answers = []

    for answer in answers:
        if answer is None:
            continue
        is_reasonable, confidence, _ = check_answer_reasonableness(
            answer, problem, problem_type, answers
        )
        scored_answers.append((answer, confidence))

    # Sort by confidence descending
    scored_answers.sort(key=lambda x: x[1], reverse=True)

    return scored_answers


def validate_answer_basic(answer: Optional[int], problem: str) -> Tuple[bool, str]:
    """
    Perform basic sanity checks on the answer.

    Args:
        answer: The proposed answer
        problem: Problem text for context

    Returns:
        Tuple of (is_valid, reason)
    """
    if answer is None:
        return False, "Answer is None"

    # Check for unreasonably large answers (likely calculation overflow)
    if abs(answer) > 10**15:
        return False, f"Answer {answer} is unreasonably large (>10^15)"

    # Extract and check constraints
    constraints = extract_constraints(problem)

    # Check positivity constraint
    if constraints.get("positive") and answer <= 0:
        return False, f"Answer {answer} should be positive"

    # Check non-negativity constraint
    if constraints.get("non_negative") and answer < 0:
        return False, f"Answer {answer} should be non-negative"

    # Check bounds
    if "lower_bound" in constraints and answer < constraints["lower_bound"]:
        return (
            False,
            f"Answer {answer} is below lower bound {constraints['lower_bound']}",
        )

    if "upper_bound" in constraints and answer > constraints["upper_bound"]:
        return (
            False,
            f"Answer {answer} is above upper bound {constraints['upper_bound']}",
        )

    return True, "Valid"


def apply_modulo_constraint(answer: int, problem: str) -> int:
    """
    Apply modulo constraint if specified in problem.

    Args:
        answer: The computed answer
        problem: Problem text

    Returns:
        Answer with modulo applied if needed
    """
    constraints = extract_constraints(problem)

    if "modulo" in constraints:
        mod_value = constraints["modulo"]
        if answer < 0 or answer >= mod_value:
            new_answer = answer % mod_value
            logger.info(f"Applied mod {mod_value}: {answer} -> {new_answer}")
            return new_answer

    return answer


def validate_and_fix_answer(
    answer: int | None,
    problem: str,
    fallback: int = 0,
    problem_type: str = "general",
    all_attempts: Sequence[int | None] | None = None,
) -> int:
    """
    Validate answer and attempt to fix common issues.

    Args:
        answer: The proposed answer
        problem: Problem text for context
        fallback: Fallback answer if validation fails completely
        problem_type: Classified problem type for bounds checking
        all_attempts: All answer attempts for outlier detection

    Returns:
        Validated (and possibly corrected) answer
    """
    # Ensure we only operate on an actual integer.
    # (Pylance can infer `Unknown` from upstream model outputs; this narrows it.)
    if answer is None:
        logger.warning("Answer is None, using fallback")
        return fallback
    if isinstance(answer, bool) or not isinstance(answer, int):
        logger.warning(
            f"Answer has non-int type ({type(answer).__name__}), using fallback"
        )
        return fallback

    answer_int: int = answer

    # First apply modulo if needed
    answer_int = apply_modulo_constraint(answer_int, problem)

    # Run basic validation
    is_valid, reason = validate_answer_basic(answer_int, problem)

    if not is_valid:
        logger.warning(f"Basic validation failed: {reason}")

        # Try to fix common issues
        constraints = extract_constraints(problem)

        # If should be positive but negative, try absolute value
        if constraints.get("positive") and answer_int < 0:
            fixed = abs(answer_int)
            is_valid_fixed, _ = validate_answer_basic(fixed, problem)
            if is_valid_fixed:
                logger.info(f"Fixed negative answer: {answer_int} -> {fixed}")
                answer_int = fixed

        # If too large and has modulo, reapply
        if abs(answer_int) > 10**12 and "modulo" in constraints:
            fixed = answer_int % int(constraints["modulo"])
            logger.info(f"Re-applied modulo for large answer: {answer_int} -> {fixed}")
            answer_int = fixed

    # Run reasonableness check
    is_reasonable, confidence, reason = check_answer_reasonableness(
        answer_int, problem, problem_type, all_attempts
    )

    if not is_reasonable:
        logger.warning(
            f"Answer {answer_int} flagged as potentially unreasonable: {reason}"
        )
        # We still return the answer but log the concern
        # In weighted voting, this could reduce its weight
    elif confidence < 0.7:
        logger.info(
            f"Answer {answer_int} has reduced confidence ({confidence:.2f}): {reason}"
        )
    else:
        logger.debug(f"Answer {answer_int} passed all validation checks")

    # Final safety: AIMO answers must be within [0, 99999].
    # If the model produced an out-of-range integer, wrap it into the allowed range.
    # This is consistent with the dataset guarantee that the *true* answer is in-range.
    if answer_int < AIMO_ANSWER_MIN or answer_int > AIMO_ANSWER_MAX:
        wrapped = answer_int % AIMO_ANSWER_MOD
        logger.warning(f"Answer {answer_int} out of AIMO range; wrapped to {wrapped}")
        answer_int = wrapped

    return answer_int


def check_answer_agreement(answers: list[Optional[int]]) -> dict:
    """
    Analyze agreement between multiple answer attempts.

    Args:
        answers: List of answers from multiple attempts

    Returns:
        Dictionary with agreement statistics
    """
    valid_answers = [a for a in answers if a is not None]

    if not valid_answers:
        return {
            "agreement": 0.0,
            "unique_answers": 0,
            "most_common": None,
            "confidence": "none",
        }

    from collections import Counter

    counter = Counter(valid_answers)
    most_common, count = counter.most_common(1)[0]

    agreement = count / len(valid_answers)
    unique = len(counter)

    # Determine confidence level
    if agreement == 1.0:
        confidence = "high"
    elif agreement >= 0.66:
        confidence = "medium"
    else:
        confidence = "low"

    return {
        "agreement": agreement,
        "unique_answers": unique,
        "most_common": most_common,
        "most_common_count": count,
        "total_valid": len(valid_answers),
        "confidence": confidence,
        "distribution": dict(counter),
    }
