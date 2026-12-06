"""
Answer extraction utilities for AIMO Competition Solution.
Enhanced with modular arithmetic support.
"""

import re
from typing import Optional, Tuple


def _strip_code_blocks(text: str) -> str:
    """Remove fenced code blocks from text to avoid extracting numbers from code."""
    if not text:
        return text
    # Remove ```...``` blocks (any language)
    return re.sub(r"```.*?```", "", text, flags=re.DOTALL)


def _strip_retrieval_and_examples(text: str) -> str:
    """Remove common retrieval/example sections that often contain unrelated numbers."""
    if not text:
        return text

    # Cut off any appended retrieval / example dumps.
    # These markers show up in the logs and frequently pollute extraction.
    markers = [
        "Similar problem",
        "Example Problem",
        "---\n\nSimilar problem",
    ]
    lower = text.lower()
    cut_idx = None
    for m in markers:
        i = lower.find(m.lower())
        if i != -1:
            cut_idx = i if cut_idx is None else min(cut_idx, i)
    if cut_idx is not None:
        return text[:cut_idx]
    return text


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

    def _power_of_10_exponent(m: int) -> Optional[int]:
        if m <= 0:
            return None
        exp = 0
        while m % 10 == 0:
            m //= 10
            exp += 1
        return exp if m == 1 else None

    # If specific modulo provided, look for it explicitly
    if modulo is not None:
        pow10_exp = _power_of_10_exponent(modulo)
        specific_patterns = [
            rf"≡\s*(-?\d+)\s*\(?\s*mod\s*{modulo}\s*\)?",  # ≡ 123 (mod 1000)
            rf"remainder\s+(?:is\s+)?(-?\d+)\s+when\s+divided\s+by\s+{modulo}",
            rf"(-?\d+)\s*\(?\s*mod\s*{modulo}\s*\)?",  # 123 (mod 1000)
            rf"remainder\s+(?:is\s+)?(-?\d+).*?(?:modulo|mod)\s*{modulo}",
        ]

        # Also support mod 10^k / mod 10^{k} when modulo is a power of 10.
        if pow10_exp is not None:
            specific_patterns.extend(
                [
                    rf"≡\s*(-?\d+)\s*\(?\s*mod\s*10\s*\^\s*\{{?{pow10_exp}\}}?\s*\)?",
                    rf"(-?\d+)\s*\(?\s*mod\s*10\s*\^\s*\{{?{pow10_exp}\}}?\s*\)?",
                    rf"answer\s+(?:is\s+)?(-?\d+)\s*(?:\(?\s*mod|\s+mod)\s*10\s*\^\s*\{{?{pow10_exp}\}}?",
                ]
            )

        for pattern in specific_patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            if matches:
                result = int(matches[-1])
                # Ensure result is in valid range for modulo
                return result % modulo

    # General modular arithmetic patterns.
    # Split patterns by capture group shape so typing for `last` is precise.
    one_group_patterns_pre: list[str] = [
        # ≡ 123 (mod n) or ≡ 123 mod n
        r"≡\s*(-?\d+)\s*\(?\s*mod(?:ulo)?\s*\d+\s*\)?",
    ]

    two_group_patterns: list[str] = [
        # ≡ 123 (mod 10^k) / ≡ 123 (mod 10^{k})
        r"≡\s*(-?\d+)\s*\(?\s*mod(?:ulo)?\s*10\s*\^\s*\{?(\d+)\}?\s*\)?",
    ]

    one_group_patterns_post: list[str] = [
        # "remainder is 123" or "the remainder is 123"
        r"(?:the\s+)?remainder\s+(?:is\s+|=\s*)?(-?\d+)",
        # "leaves remainder 123"
        r"leaves\s+(?:a\s+)?remainder\s+(?:of\s+)?(-?\d+)",
        # "r = 123" or "r ≡ 123"
        r"\br\s*[=≡]\s*(-?\d+)",
        # "congruent to 123"
        r"congruent\s+to\s+(-?\d+)",
        # Common AIMO format: "answer is 123 mod 10^5"
        r"answer\s+(?:is\s+)?(-?\d+)\s*(?:\(?\s*mod|\s+mod)",
    ]

    for pattern in one_group_patterns_pre:
        one_matches_pre: list[str] = re.findall(pattern, text, re.IGNORECASE)
        if one_matches_pre:
            last: str = one_matches_pre[-1]
            return int(last)

    for pattern in two_group_patterns:
        two_matches: list[tuple[str, str]] = re.findall(pattern, text, re.IGNORECASE)
        if two_matches:
            val, exp = two_matches[-1]
            return int(val) % (10 ** int(exp))

    for pattern in one_group_patterns_post:
        one_matches_post: list[str] = re.findall(pattern, text, re.IGNORECASE)
        if one_matches_post:
            last: str = one_matches_post[-1]
            return int(last)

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
        r"\\boxed\{\\frac\{(-?\d+)\}\{(-?\d+)\}\}",  # \boxed{\frac{p}{q}}
        r"\\frac\{(-?\d+)\}\{(-?\d+)\}",  # \frac{p}{q}
        r"(-?\d+)\s*/\s*(-?\d+)",  # p/q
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
        r"[Ff]inal [Aa]nswer[:\s]+(-?\d+)\s*[\.)\]]?\s*$",
        r"[Aa]nswer[:\s]+(-?\d+)\s*[\.)\]]?\s*$",
        r"[Aa]nswer is[:\s]+(-?\d+)\s*[\.)\]]?\s*$",
        r"[Tt]he answer is[:\s]+(-?\d+)\s*[\.)\]]?\s*$",
        r"[Tt]herefore[,\s]+(?:the answer is[:\s]+)?(-?\d+)\s*[\.)\]]?\s*$",
        r"[Hh]ence[,\s]+(?:the answer is[:\s]+)?(-?\d+)\s*[\.)\]]?\s*$",
        r"=\s*(-?\d+)\s*[\.)\]]?\s*$",  # Ends with = number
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
    if not text:
        return None

    # Prefer numbers appearing at the end of the response (where final answers live).
    # This avoids grabbing constants from the problem statement (e.g., 10^5).
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    tail = "\n".join(lines[-8:]) if lines else text

    # Find all integer tokens with spans so we can filter exponent artifacts.
    candidates: list[tuple[int, int, str]] = []
    for m in re.finditer(r"-?\d+", tail):
        s, e = m.start(), m.end()
        tok = m.group(0)
        before1 = tail[s - 1] if s - 1 >= 0 else ""
        before2 = tail[s - 2 : s] if s - 2 >= 0 else ""

        # Skip exponent pieces like 10^5, 2^20, 10**5, 10^{5}
        if before1 == "^" or before2 == "**":
            continue
        # Skip LaTeX exponent body: ...^{5}
        if before1 == "{" and "^" in tail[max(0, s - 4) : s]:
            continue

        candidates.append((s, e, tok))

    if candidates:
        return int(candidates[-1][2])

    return None


def extract_final_line_integer(text: str) -> Optional[int]:
    """Extract an integer only if it appears as the entire last non-empty line.

    This is intentionally strict to avoid treating unfinished reasoning (e.g.
    "... when 3") as a final answer.
    """
    if not text:
        return None

    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    if not lines:
        return None

    last = lines[-1]

    # Allow benign trailing punctuation.
    last = re.sub(r"[\s\.)\]]+$", "", last)
    last = re.sub(r"^[\s\[(]+", "", last)

    if re.fullmatch(r"-?\d+", last):
        return int(last)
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
        r"remainder\s+when.*?divided\s+by\s+(\d+)",
        r"(?:find|compute|what is).*?(?:mod|modulo)\s*(\d+)",
        r"divided\s+by\s+(\d+).*?remainder",
        r"mod(?:ulo)?\s*(\d+)\s*\??$",  # Ends with "mod 1000?"
        r"\(mod\s*(\d+)\)",  # (mod 1000)
        r"modulo\s+(\d+)",
        r"mod\s+10\s*\^\s*\{?(\d+)\}?",  # mod 10^5 / mod 10^{5}
        r"\(\s*mod\s*10\s*\^\s*\{?(\d+)\}?\s*\)",  # (mod 10^5) / (mod 10^{5})
    ]

    for pattern in patterns:
        match = re.search(pattern, problem, re.IGNORECASE)
        if match:
            val = match.group(1)
            # Handle 10^n case
            if "10^" in pattern:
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
    4. Integer-only last line (strict fallback)

    Args:
        text: Model output text
        problem: Original problem text (for detecting modulo requirements)

    Returns:
        Extracted integer answer, or None if the input is empty or no confident answer is found
    """
    if not text or not str(text).strip():
        return None

    # Pre-clean text to reduce false positives from code/retrieval artifacts.
    cleaned = _strip_retrieval_and_examples(text)
    cleaned = _strip_code_blocks(cleaned)

    # Strategy 1: Look for boxed answers (most reliable)
    answer = extract_boxed_answer(cleaned)
    if answer is not None:
        return answer

    # Strategy 2: Only do modular extraction if the problem explicitly asks for it.
    modulo = detect_modulo_in_problem(problem) if problem else None
    if modulo:
        mod_answer = extract_modular_answer(cleaned, modulo)
        if mod_answer is not None:
            return mod_answer

    # Strategy 3: Look for final answer statements
    answer = extract_final_answer_statement(cleaned)
    if answer is not None:
        return answer

    # Strategy 4: Strict fallback — only accept if the last non-empty line is a bare integer.
    # This prevents unfinished generations from contributing incidental digits to voting.
    answer = extract_final_line_integer(cleaned)
    if answer is not None:
        return answer

    return None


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
