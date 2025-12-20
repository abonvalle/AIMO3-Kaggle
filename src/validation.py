"""
Answer validation utilities for AIMO Competition Solution.
Validates answers against problem constraints and sanity checks.
"""

import re
from typing import Optional, Tuple

from src.logger import get_logger

logger = get_logger(__name__)


def extract_constraints(problem: str) -> dict:
    """
    Extract numerical constraints from problem text.
    
    Args:
        problem: Problem text
        
    Returns:
        Dictionary of constraints
    """
    constraints = {}
    problem_lower = problem.lower()
    
    # Look for modulo constraints: "mod 1000", "modulo 1000000007"
    mod_patterns = [
        r'(?:find|compute|what is).*?(?:mod|modulo)\s*(\d+)',
        r'remainder.*?(?:divided by|when dividing by)\s*(\d+)',
        r'mod\s*(\d+)\s*$',
        r'modulo\s*(\d+)',
    ]
    
    for pattern in mod_patterns:
        match = re.search(pattern, problem_lower)
        if match:
            constraints['modulo'] = int(match.group(1))
            break
    
    # Check if answer should be positive
    if any(phrase in problem_lower for phrase in [
        'positive integer', 'positive integers',
        'natural number', 'natural numbers',
        'how many', 'number of ways', 'count'
    ]):
        constraints['positive'] = True
    
    # Check if answer should be non-negative
    if 'non-negative' in problem_lower or 'nonnegative' in problem_lower:
        constraints['non_negative'] = True
    
    # Look for explicit bounds
    bound_match = re.search(r'(\d+)\s*[<≤]\s*n\s*[<≤]\s*(\d+)', problem_lower)
    if bound_match:
        constraints['lower_bound'] = int(bound_match.group(1))
        constraints['upper_bound'] = int(bound_match.group(2))
    
    # Look for "less than" constraints
    less_than_match = re.search(r'less than\s*(\d+)', problem_lower)
    if less_than_match:
        constraints['upper_bound'] = int(less_than_match.group(1)) - 1
    
    # Look for answer range hints (common in AIMO)
    if 'between 0 and 999' in problem_lower:
        constraints['lower_bound'] = 0
        constraints['upper_bound'] = 999
    
    return constraints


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
    if constraints.get('positive') and answer <= 0:
        return False, f"Answer {answer} should be positive"
    
    # Check non-negativity constraint
    if constraints.get('non_negative') and answer < 0:
        return False, f"Answer {answer} should be non-negative"
    
    # Check bounds
    if 'lower_bound' in constraints and answer < constraints['lower_bound']:
        return False, f"Answer {answer} is below lower bound {constraints['lower_bound']}"
    
    if 'upper_bound' in constraints and answer > constraints['upper_bound']:
        return False, f"Answer {answer} is above upper bound {constraints['upper_bound']}"
    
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
    
    if 'modulo' in constraints:
        mod_value = constraints['modulo']
        if answer < 0 or answer >= mod_value:
            new_answer = answer % mod_value
            logger.info(f"Applied mod {mod_value}: {answer} -> {new_answer}")
            return new_answer
    
    return answer


def validate_and_fix_answer(
    answer: Optional[int],
    problem: str,
    fallback: int = 0
) -> int:
    """
    Validate answer and attempt to fix common issues.
    
    Args:
        answer: The proposed answer
        problem: Problem text for context
        fallback: Fallback answer if validation fails completely
        
    Returns:
        Validated (and possibly corrected) answer
    """
    if answer is None:
        logger.warning("Answer is None, using fallback")
        return fallback
    
    # First apply modulo if needed
    answer = apply_modulo_constraint(answer, problem)
    
    # Run validation
    is_valid, reason = validate_answer_basic(answer, problem)
    
    if is_valid:
        logger.debug(f"Answer {answer} passed validation")
        return answer
    
    logger.warning(f"Validation failed: {reason}")
    
    # Try to fix common issues
    constraints = extract_constraints(problem)
    
    # If should be positive but negative, try absolute value
    if constraints.get('positive') and answer < 0:
        fixed = abs(answer)
        is_valid, _ = validate_answer_basic(fixed, problem)
        if is_valid:
            logger.info(f"Fixed negative answer: {answer} -> {fixed}")
            return fixed
    
    # If too large and has modulo, reapply
    if abs(answer) > 10**12 and 'modulo' in constraints:
        fixed = answer % constraints['modulo']
        logger.info(f"Re-applied modulo for large answer: {answer} -> {fixed}")
        return fixed
    
    # If still invalid, return as-is (might still be correct)
    logger.warning(f"Could not fix answer {answer}, returning as-is")
    return answer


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
            'agreement': 0.0,
            'unique_answers': 0,
            'most_common': None,
            'confidence': 'none'
        }
    
    from collections import Counter
    counter = Counter(valid_answers)
    most_common, count = counter.most_common(1)[0]
    
    agreement = count / len(valid_answers)
    unique = len(counter)
    
    # Determine confidence level
    if agreement == 1.0:
        confidence = 'high'
    elif agreement >= 0.66:
        confidence = 'medium'
    else:
        confidence = 'low'
    
    return {
        'agreement': agreement,
        'unique_answers': unique,
        'most_common': most_common,
        'most_common_count': count,
        'total_valid': len(valid_answers),
        'confidence': confidence,
        'distribution': dict(counter)
    }
