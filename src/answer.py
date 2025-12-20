"""
Answer extraction utilities for AIMO Competition Solution.
Enhanced with modular arithmetic support.
"""

import re
from typing import Optional, Tuple

from src.config import DEFAULT_ANSWER


def extract_boxed_answer(text: str) -> Optional[int]:
    """
    Extract answer from \\boxed{} notation.
    
    Args:
        text: Model output text
        
    Returns:
        Integer answer if found, None otherwise
    """
    # Match \boxed{number} - handles various formats
    patterns = [
        r"\\boxed\{(-?\d+)\}",  # \boxed{123}
        r"\\boxed\s*\{(-?\d+)\}",  # \boxed {123}
        r"\\fbox\{(-?\d+)\}",  # \fbox{123}
        r"\$\\boxed\{(-?\d+)\}\$",  # $\boxed{123}$
    ]
    
    for pattern in patterns:
        matches = re.findall(pattern, text)
        if matches:
            # Return the last boxed answer (final answer is usually last)
            return int(matches[-1])
    
    return None


def extract_modular_answer(text: str, modulo: Optional[int] = None) -> Optional[int]:
    """
    Extract answer from modular arithmetic expressions.
    Handles various formats like "≡ 123 (mod 1000)" or "remainder is 456".
    
    Args:
        text: Model output text
        modulo: Optional specific modulo value to look for
        
    Returns:
        Integer answer if found, None otherwise
    """
    # If specific modulo provided, look for it explicitly
    if modulo is not None:
        specific_patterns = [
            rf'≡\s*(-?\d+)\s*\(?\s*mod\s*{modulo}\s*\)?',  # ≡ 123 (mod 1000)
            rf'remainder\s+(?:is\s+)?(-?\d+)\s+when\s+divided\s+by\s+{modulo}',
            rf'(-?\d+)\s*\(?\s*mod\s*{modulo}\s*\)?',  # 123 (mod 1000)
            rf'remainder\s+(?:is\s+)?(-?\d+).*?(?:modulo|mod)\s*{modulo}',
        ]
        for pattern in specific_patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            if matches:
                result = int(matches[-1])
                # Ensure result is in valid range for modulo
                return result % modulo
    
    # General modular arithmetic patterns
    general_patterns = [
        # ≡ 123 (mod n) or ≡ 123 mod n
        r'≡\s*(-?\d+)\s*\(?\s*mod(?:ulo)?\s*\d+\s*\)?',
        # "remainder is 123" or "the remainder is 123"
        r'(?:the\s+)?remainder\s+(?:is\s+|=\s*)?(-?\d+)',
        # "leaves remainder 123"
        r'leaves\s+(?:a\s+)?remainder\s+(?:of\s+)?(-?\d+)',
        # "r = 123" or "r ≡ 123"
        r'\br\s*[=≡]\s*(-?\d+)',
        # "congruent to 123"
        r'congruent\s+to\s+(-?\d+)',
        # Common AIMO format: "answer is 123 mod 10^5"
        r'answer\s+(?:is\s+)?(-?\d+)\s*(?:\(?\s*mod|\s+mod)',
    ]
    
    for pattern in general_patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        if matches:
            return int(matches[-1])
    
    return None


def extract_fraction_answer(text: str) -> Optional[Tuple[int, int]]:
    """
    Extract answer from fraction notation (p/q or \\frac{p}{q}).
    
    Args:
        text: Model output text
        
    Returns:
        Tuple of (numerator, denominator) if found, None otherwise
    """
    # Match \frac{p}{q} in boxed
    frac_patterns = [
        r'\\boxed\{\\frac\{(-?\d+)\}\{(-?\d+)\}\}',  # \boxed{\frac{p}{q}}
        r'\\frac\{(-?\d+)\}\{(-?\d+)\}',  # \frac{p}{q}
        r'(-?\d+)\s*/\s*(-?\d+)',  # p/q
    ]
    
    for pattern in frac_patterns:
        matches = re.findall(pattern, text)
        if matches:
            p, q = matches[-1]
            return (int(p), int(q))
    
    return None


def extract_final_answer_statement(text: str) -> Optional[int]:
    """
    Extract answer from common final answer patterns.
    
    Args:
        text: Model output text
        
    Returns:
        Integer answer if found, None otherwise
    """
    # Common patterns for stating final answers
    patterns = [
        r"[Ff]inal [Aa]nswer[:\s]+(-?\d+)",
        r"[Aa]nswer[:\s]+(-?\d+)",
        r"[Aa]nswer is[:\s]+(-?\d+)",
        r"[Tt]he answer is[:\s]+(-?\d+)",
        r"[Tt]herefore[,\s]+(?:the answer is[:\s]+)?(-?\d+)",
        r"[Hh]ence[,\s]+(?:the answer is[:\s]+)?(-?\d+)",
        r"= (-?\d+)\s*$",  # Ends with = number
    ]
    
    for pattern in patterns:
        matches = re.findall(pattern, text)
        if matches:
            return int(matches[-1])
    
    return None


def extract_last_number(text: str) -> Optional[int]:
    """
    Extract the last integer from text.
    
    Args:
        text: Model output text
        
    Returns:
        Last integer if found, None otherwise
    """
    # Find all integers (not part of larger numbers like dates)
    numbers = re.findall(r'(?<![.\d])(-?\d+)(?![.\d])', text)
    
    if numbers:
        return int(numbers[-1])
    
    return None


def detect_modulo_in_problem(problem: str) -> Optional[int]:
    """
    Detect if the problem asks for a modular answer and extract the modulo.
    
    Args:
        problem: Problem text
        
    Returns:
        Modulo value if found, None otherwise
    """
    # Common patterns in AIMO problems asking for modular answers
    patterns = [
        r'remainder\s+when.*?divided\s+by\s+(\d+)',
        r'(?:find|compute|what is).*?(?:mod|modulo)\s*(\d+)',
        r'divided\s+by\s+(\d+).*?remainder',
        r'mod(?:ulo)?\s*(\d+)\s*\??$',  # Ends with "mod 1000?"
        r'\(mod\s*(\d+)\)',  # (mod 1000)
        r'modulo\s+(\d+)',
        r'mod\s+10\^(\d+)',  # mod 10^5 -> extract exponent, compute later
    ]
    
    for pattern in patterns:
        match = re.search(pattern, problem, re.IGNORECASE)
        if match:
            val = match.group(1)
            # Handle 10^n case
            if '10^' in pattern:
                return 10 ** int(val)
            return int(val)
    
    # Also check for common modulo values explicitly mentioned
    common_modulos = [1000000007, 100000, 10000, 1000, 100, 99991]
    problem_lower = problem.lower()
    for mod in common_modulos:
        if str(mod) in problem_lower:
            return mod
    
    return None


def extract_answer(text: str, problem: str = "") -> Optional[int]:
    """
    Extract the final integer answer from model output using multiple strategies.
    Enhanced with modular arithmetic support.
    
    Priority:
    1. \\boxed{} notation (most reliable)
    2. Modular arithmetic expressions (if problem asks for remainder)
    3. Explicit "final answer" statements
    4. Last integer in text (fallback)
    
    Args:
        text: Model output text
        problem: Original problem text (for detecting modulo requirements)
        
    Returns:
        Extracted integer answer or DEFAULT_ANSWER if not found
    """
    # Strategy 1: Look for boxed answers (most reliable)
    answer = extract_boxed_answer(text)
    if answer is not None:
        return answer
    
    # Strategy 2: Check for modular arithmetic if problem requires it
    modulo = detect_modulo_in_problem(problem) if problem else None
    if modulo:
        mod_answer = extract_modular_answer(text, modulo)
        if mod_answer is not None:
            return mod_answer
    
    # Also try general modular extraction
    mod_answer = extract_modular_answer(text)
    if mod_answer is not None:
        return mod_answer
    
    # Strategy 3: Look for final answer statements
    answer = extract_final_answer_statement(text)
    if answer is not None:
        return answer
    
    # Strategy 4: Fall back to last number in text
    answer = extract_last_number(text)
    if answer is not None:
        return answer
    
    return DEFAULT_ANSWER


def normalize_answer(answer: int, problem: str) -> int:
    """
    Normalize answer based on problem constraints (e.g., apply modulo).
    
    Args:
        answer: The extracted answer
        problem: Original problem text
        
    Returns:
        Normalized answer
    """
    modulo = detect_modulo_in_problem(problem)
    if modulo and (answer < 0 or answer >= modulo):
        return answer % modulo
    return answer
