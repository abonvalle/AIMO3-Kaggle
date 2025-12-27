"""
Voting utilities for AIMO Competition Solution.
Implements majority voting and weighted voting for self-consistency.
"""

from collections import Counter, defaultdict
from typing import Optional

from src.config import DEFAULT_ANSWER
from src.logger import get_logger
from src.config import LEARNED_VOTING_WEIGHTS_PATH
from src.learned_weights import load_learned_weights

logger = get_logger(__name__)

_cached_learned_weights: dict[str, float] | None = None


def _get_learned_weights() -> dict[str, float] | None:
    global _cached_learned_weights
    if _cached_learned_weights is not None:
        return _cached_learned_weights
    if not LEARNED_VOTING_WEIGHTS_PATH:
        return None
    weights = load_learned_weights(LEARNED_VOTING_WEIGHTS_PATH)
    _cached_learned_weights = weights
    if weights:
        logger.info(f"Loaded learned voting weights from {LEARNED_VOTING_WEIGHTS_PATH}")
    return weights


def _score_with_learned_weights(metadata: dict, weights: dict[str, float]) -> float:
    """Compute a learned score contribution for an attempt.

    This is a linear model over attempt metadata. We use it as an additive
    delta to the base vote weight, preserving the existing heuristic behavior.
    """
    temp = metadata.get("temperature", 1.0)
    try:
        temp_val = float(temp) if temp is not None else 1.0
    except Exception:
        temp_val = 1.0

    code_turns_raw = metadata.get("code_turns", 1.0)
    try:
        code_turns_val = float(code_turns_raw) if code_turns_raw is not None else 1.0
    except Exception:
        code_turns_val = 1.0
    if code_turns_val <= 0.0:
        code_turns_val = 1.0

    features = {
        "bias": 1.0,
        "code_success": 1.0 if metadata.get("code_success") else 0.0,
        "code_text_agree": 1.0 if metadata.get("code_text_agree") else 0.0,
        "is_greedy": 1.0
        if (metadata.get("is_greedy") or metadata.get("attempt_num") == 1)
        else 0.0,
        "has_boxed": 1.0 if metadata.get("has_boxed") else 0.0,
        "is_refinement": 1.0 if metadata.get("is_refinement") else 0.0,
        "is_verification": 1.0 if metadata.get("is_verification") else 0.0,
        "low_temp": 1.0 if temp_val <= 0.3 else 0.0,
        "temperature": temp_val,
        "code_turns": code_turns_val,
    }

    score = 0.0
    for k, v in features.items():
        w = weights.get(k)
        if w is None:
            continue
        score += float(w) * float(v)

    return float(score)


def majority_vote(answers: list[Optional[int]], default: int = DEFAULT_ANSWER) -> int:
    """
    Return the most common answer from multiple attempts.

    Args:
        answers: List of integer answers (may contain None)
        default: Default answer if no valid votes

    Returns:
        The most common answer, or default if no valid answers
    """
    valid = [a for a in answers if a is not None]

    if not valid:
        logger.warning("No valid answers for majority vote, using default")
        return default

    counter = Counter(valid)
    winner, count = counter.most_common(1)[0]

    total = len(valid)
    logger.info(f"Majority vote: {winner} ({count}/{total} votes)")

    # Log vote distribution if there's disagreement
    if len(counter) > 1:
        logger.info(f"Vote distribution: {dict(counter)}")

    return winner


def weighted_majority_vote(
    answers: list[Optional[int]],
    metadata_list: list[dict],
    default: int = DEFAULT_ANSWER,
) -> int:
    """
    Weighted voting based on solution confidence indicators.

    Weights are assigned based on:
    - Code execution success (+2.0)
    - Code and text answer agreement (+0.3)
    - Greedy decoding (first attempt) (+0.2)
    - Boxed answer found (+0.2)
    - Verification pass confirmed (+0.4)
    - Refinement attempt (+0.1)
    - Low temperature (<= 0.3) (+0.1)

    Args:
        answers: List of integer answers (may contain None)
        metadata_list: List of metadata dictionaries with keys:
            - code_answer: Answer from code execution (if any)
            - text_answer: Answer from text extraction
            - code_success: Whether code executed successfully
            - has_boxed: Whether answer was in \\boxed{}
            - attempt_num: Attempt number (1 = greedy)
            - code_text_agree: Whether code and text answers matched
            - is_verification: Whether this was a verification pass
            - is_refinement: Whether this was a refinement attempt
            - temperature: Temperature used for generation
        default: Default answer if no valid votes

    Returns:
        The answer with highest weighted score
    """
    scores = defaultdict(float)
    vote_details = defaultdict(list)

    learned_weights = _get_learned_weights()

    # If we have any code-backed answers, only vote among them.
    # This tends to be more reliable than pure text extraction.
    pairs = list(zip(answers, metadata_list))
    code_pairs = [(a, m) for (a, m) in pairs if a is not None and m.get("code_success")]
    if code_pairs:
        logger.info(
            f"Weighted vote: restricting to {len(code_pairs)} code-backed attempt(s)"
        )
        pairs = code_pairs

    for answer, metadata in pairs:
        if answer is None:
            continue

        # Base weight
        weight = 1.0
        reasons = ["base"]

        # Boost if code executed successfully
        if metadata.get("code_success"):
            weight += 2.0
            reasons.append("code_success")

        # Boost if code and text answers agree
        if metadata.get("code_text_agree"):
            weight += 0.3
            reasons.append("code_text_agree")

        # Boost for greedy decoding (more deterministic)
        if metadata.get("is_greedy") or metadata.get("attempt_num") == 1:
            weight += 0.2
            reasons.append("greedy")

        # Boost if answer was in boxed format (explicit answer)
        if metadata.get("has_boxed"):
            weight += 0.2
            reasons.append("boxed")

        # Boost for verification pass (most trusted)
        if metadata.get("is_verification"):
            weight += 0.4
            reasons.append("verification")

        # Small boost for refinement (considered previous attempts)
        if metadata.get("is_refinement"):
            weight += 0.1
            reasons.append("refinement")

        # Boost for low temperature (more deterministic)
        temp = metadata.get("temperature", 1.0)
        try:
            temp_val = float(temp) if temp is not None else 1.0
        except Exception:
            temp_val = 1.0
        if temp_val <= 0.3:
            weight += 0.1
            reasons.append("low_temp")

        # Optional learned adjustment (offline calibrated)
        if learned_weights:
            learned_delta = _score_with_learned_weights(metadata, learned_weights)
            # Keep the learned effect bounded so it doesn't dominate catastrophically.
            learned_delta = max(-1.5, min(1.5, learned_delta))
            weight += learned_delta
            reasons.append(f"learned({learned_delta:+.2f})")

        scores[answer] += weight
        vote_details[answer].append(
            {
                "weight": weight,
                "reasons": reasons,
                "attempt": metadata.get("attempt_num"),
            }
        )

    if not scores:
        logger.warning("No valid answers for weighted vote, using default")
        return default

    # Get winner
    winner = max(scores, key=scores.get)
    winner_score = scores[winner]

    # Log results
    logger.info(f"Weighted vote: {winner} (score: {winner_score:.2f})")

    if len(scores) > 1:
        sorted_scores = sorted(scores.items(), key=lambda x: -x[1])
        logger.info(f"Weighted scores: {dict(sorted_scores)}")

        # Log confidence based on score margin
        if len(sorted_scores) >= 2:
            margin = sorted_scores[0][1] - sorted_scores[1][1]
            if margin >= 1.0:
                logger.info("High confidence (large margin)")
            elif margin >= 0.5:
                logger.info("Medium confidence")
            else:
                logger.info("Low confidence (close scores)")

    return winner


def compute_attempt_metadata(
    answer: Optional[int],
    code_answer: Optional[int],
    text_answer: Optional[int],
    code_success: bool,
    has_boxed: bool,
    attempt_num: int,
) -> dict:
    """
    Compute metadata for a single attempt for use in weighted voting.

    Args:
        answer: Final answer for this attempt
        code_answer: Answer from code execution
        text_answer: Answer from text extraction
        code_success: Whether code executed successfully
        has_boxed: Whether answer was in \\boxed{}
        attempt_num: Attempt number

    Returns:
        Dictionary with attempt metadata
    """
    return {
        "answer": answer,
        "code_answer": code_answer,
        "text_answer": text_answer,
        "code_success": code_success,
        "has_boxed": has_boxed,
        "attempt_num": attempt_num,
    }
