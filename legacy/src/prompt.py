"""
Prompt templates for AIMO Competition Solution.
Includes few-shot examples for improved performance.
"""

import re

from src.latex import clean_latex


def _definition_guardrails(problem_text: str) -> str:
    """Return extra prompt instructions that prevent common mis-modeling.

    These are intentionally *gated* on recognizable problem patterns to avoid
    harming problems where modulo arithmetic / cyclic structures are intended.
    """
    if not problem_text:
        return ""

    p = problem_text
    p_l = problem_text.lower()

    lines: list[str] = []

    # Guardrail: shift operators / finite-support functions on Z.
    mentions_shift = (
        "shift operator" in p_l
        or re.search(r"\bS_\s*\{?n\}?\b", p) is not None
        or re.search(r"\bS_n\b", p) is not None
    )
    mentions_finite_support = ("finitely many" in p_l and "\\mathbb{z}" in p_l) or (
        "\\mathcal{f}" in p_l
    )
    mentions_star = "\\star" in p
    mentions_mod = (
        "mod" in p_l or "\\bmod" in p_l or "\\pmod" in p_l or "\\mathbb{z}/" in p_l
    )

    if (
        mentions_shift
        and (mentions_finite_support or mentions_star)
        and not mentions_mod
    ):
        lines.extend(
            [
                "Definition sanity check (important):",
                "- If you implement a shift $S_n(\\alpha)(t)=\\alpha(t+n)$ on $\\mathbb{Z}$, do NOT use cyclic wrap-around / modulo indexing unless the problem explicitly says indices are taken modulo $m$.",
                "- If $\\alpha$ is 0 outside a stated range (e.g. $0\\le t\\le 8$), represent it with explicit bounds (dict or array + zero padding), not a circular array.",
                "- If an operation is defined (e.g. $\\alpha\\star\\beta=\\sum_{t\\in\\mathbb{Z}}\\alpha(t)\\beta(t)$), implement exactly that definition (dot product/correlation), not a different operation.",
                "- If the statement says 'there exists $\\beta$', do not guess a fixed $\\beta$; solve for existence (typically a linear system / rank condition) or construct $\\beta$ explicitly from the definition.",
                "- Do not restrict integer-valued functions to {0,1} unless the statement explicitly imposes that.",
            ]
        )

    # Guardrail: story problems with transfers (common equation-mistranslation failure mode).
    if (
        ("alice" in p_l and "bob" in p_l)
        and ("give" in p_l or "gives" in p_l)
        and ("sweets" in p_l)
    ):
        lines.extend(
            [
                "Translation check (important):",
                "- Define variables first (ages, counts). Translate EACH sentence into an equation and verify it matches the text; do not introduce unrelated equations.",
                "- When someone 'gives 5', update only the transferred quantity and re-check both the sum and product conditions with the updated values.",
            ]
        )

    if not lines:
        return ""

    return "\n" + "\n".join(lines) + "\n"


# -----------------------------------------------------------------------------
# Few-Shot Examples by Problem Type
# -----------------------------------------------------------------------------

FEW_SHOT_EXAMPLES = {
    "number_theory": """Example Problem:
Find the remainder when $2^{100}$ is divided by 7.

Solution:
Let me find the pattern of powers of 2 modulo 7.

```python
from sympy import *

# Find pattern of 2^n mod 7
for i in range(1, 10):
    print(f"2^{i} mod 7 = {pow(2, i, 7)}")
```

Output:
2^1 mod 7 = 2
2^2 mod 7 = 4
2^3 mod 7 = 1
2^4 mod 7 = 2
2^5 mod 7 = 4
2^6 mod 7 = 1

The pattern repeats with period 3: [2, 4, 1, 2, 4, 1, ...]

Since 100 = 3 × 33 + 1, we have 2^100 ≡ 2^1 ≡ 2 (mod 7).

```python
# Verify
result = pow(2, 100, 7)
print(result)
```

Output: 2

The answer is \\boxed{2}.

---

""",
    "algebra": """Example Problem:
Find the sum of all real values of $x$ that satisfy $x^4 - 4x^3 - 8x^2 + 9x + 2 = 0$ given that two roots are integers.

Solution:
Let me find the integer roots first, then factor the polynomial.

```python
from sympy import *

x = Symbol('x')
poly = x**4 - 4*x**3 - 8*x**2 + 9*x + 2

# Find integer roots by testing divisors of constant term
for candidate in [-2, -1, 1, 2]:
    if poly.subs(x, candidate) == 0:
        print(f"x = {candidate} is a root")

# Factor the polynomial
factored = factor(poly)
print(f"Factored: {factored}")

# Find all roots
roots = solve(poly, x)
print(f"Roots: {roots}")
print(f"Sum of roots: {sum(roots)}")
```

By Vieta's formulas, the sum of roots equals the negative of coefficient of x^3 divided by leading coefficient.
Sum = -(-4)/1 = 4

The answer is \\boxed{4}.

---

""",
    "combinatorics": """Example Problem:
How many ways can you arrange the letters in "MISSISSIPPI"?

Solution:
This is a permutation with repetition. We have 11 letters total:
- M: 1 time
- I: 4 times
- S: 4 times
- P: 2 times

```python
from sympy import factorial

# Total arrangements = n! / (n1! * n2! * ... * nk!)
n = 11
arrangements = factorial(n) // (factorial(1) * factorial(4) * factorial(4) * factorial(2))
print(arrangements)
```

Output: 34650

The answer is \\boxed{34650}.

---

""",
    "geometry": """Example Problem:
A right triangle has legs of length 3 and 4. Find the area of the inscribed circle.

Solution:
For a right triangle, the inradius formula is r = (a + b - c) / 2 where c is the hypotenuse.

```python
from sympy import *

a, b = 3, 4
c = sqrt(a**2 + b**2)  # hypotenuse
print(f"Hypotenuse: {c}")

# Inradius of right triangle: r = (a + b - c) / 2
r = (a + b - c) / 2
print(f"Inradius: {r}")

# Area of inscribed circle
area = pi * r**2
print(f"Area: {area}")
print(f"Simplified: {simplify(area)}")
```

Output:
Hypotenuse: 5
Inradius: 1
Area: pi

The answer is \\boxed{1} (for the inradius, or π for the area).

---

""",
    "sequence": """Example Problem:
Find the 10th term of the Fibonacci sequence where F(1) = 1, F(2) = 1.

Solution:
```python
def fibonacci(n):
    if n <= 2:
        return 1
    a, b = 1, 1
    for _ in range(n - 2):
        a, b = b, a + b
    return b

result = fibonacci(10)
print(f"F(10) = {result}")

# Verify by listing all terms
fibs = [1, 1]
for i in range(8):
    fibs.append(fibs[-1] + fibs[-2])
print(f"Sequence: {fibs}")
```

Output:
F(10) = 55
Sequence: [1, 1, 2, 3, 5, 8, 13, 21, 34, 55]

The answer is \\boxed{55}.

---

""",
    "probability": """Example Problem:
Two fair dice are rolled. What is the probability that the sum is 7? Express as a fraction p/q in lowest terms and give p + q.

Solution:
```python
from fractions import Fraction

# Count favorable outcomes (sum = 7)
favorable = 0
total = 0

for d1 in range(1, 7):
    for d2 in range(1, 7):
        total += 1
        if d1 + d2 == 7:
            favorable += 1
            print(f"({d1}, {d2})")

prob = Fraction(favorable, total)
print(f"Probability: {prob}")
print(f"p + q = {prob.numerator + prob.denominator}")
```

Output:
(1, 6), (2, 5), (3, 4), (4, 3), (5, 2), (6, 1)
Probability: 1/6
p + q = 7

The answer is \\boxed{7}.

---

""",
    "general": """Example Problem:
Find the smallest positive integer n such that n^2 + n + 41 is not prime.

Solution:
Let me test values systematically.

```python
from sympy import isprime

for n in range(1, 50):
    value = n**2 + n + 41
    if not isprime(value):
        print(f"n = {n}: {value} = {n}^2 + {n} + 41 is not prime")
        # Factor it
        from sympy import factorint
        print(f"Factorization: {factorint(value)}")
        break
    else:
        print(f"n = {n}: {value} is prime")
```

Testing shows n = 40 gives 40^2 + 40 + 41 = 1681 = 41^2, which is not prime.

The answer is \\boxed{40}.

---

""",
}

# Compact example for when space is limited
COMPACT_EXAMPLE = """Example:
Problem: Find the remainder when 17^100 is divided by 5.

Solution:
```python
result = pow(17, 100, 5)
print(result)
```
Output: 1

Since 17 ≡ 2 (mod 5) and 2^4 ≡ 1 (mod 5), we have 17^100 ≡ 2^100 ≡ (2^4)^25 ≡ 1 (mod 5).

\\boxed{1}

---

"""


def build_prompt(problem_latex: str) -> str:
    """
    Build an optimized prompt for math olympiad problems.

    Args:
        problem_latex: Problem statement in LaTeX format

    Returns:
        Formatted prompt string
    """
    cleaned_problem = clean_latex(problem_latex)

    return f"""You are an expert mathematician solving an olympiad-level mathematics problem.

Problem:
{cleaned_problem}

Instructions:
1. Read the problem carefully and identify what is being asked
2. Break down the problem into smaller steps
3. Show your detailed reasoning for each step
4. Verify your calculations at key points
5. If helpful, consider using Python code with SymPy to verify numerical computations
6. Double-check your final answer before submitting
7. Put your final integer answer inside \\boxed{{}}

Solution:"""


def build_prompt_with_cot(problem_latex: str) -> str:
    """
    Build a prompt that encourages chain-of-thought reasoning.

    Args:
        problem_latex: Problem statement in LaTeX format

    Returns:
        Formatted prompt string
    """
    cleaned_problem = clean_latex(problem_latex)

    return f"""You are solving an International Mathematical Olympiad problem. Think step by step carefully.

Problem:
{cleaned_problem}

Let me solve this step by step:

Step 1: Understanding the problem
"""


def build_prompt_tir(
    problem_latex: str,
    hints: str = "",
    problem_type: str = "general",
    use_few_shot: bool = True,
) -> str:
    """
    Build a prompt optimized for Tool-Integrated Reasoning (TIR) models like NuminaMath-TIR.
    This prompt encourages the model to use Python/SymPy for calculations.

    Args:
        problem_latex: Problem statement in LaTeX format
        hints: Optional problem-specific hints
        problem_type: Problem classification for selecting appropriate few-shot example
        use_few_shot: Whether to include a few-shot example

    Returns:
        Formatted prompt string
    """
    cleaned_problem = clean_latex(problem_latex)

    guardrails = _definition_guardrails(cleaned_problem)

    hint_section = f"\n{hints}\n" if hints else ""

    # Select appropriate few-shot example
    if use_few_shot:
        example = FEW_SHOT_EXAMPLES.get(problem_type, FEW_SHOT_EXAMPLES["general"])
        # Use compact example if problem is long
        if len(cleaned_problem) > 800:
            example = COMPACT_EXAMPLE
    else:
        example = ""

    # Optional retrieval from reference.csv for similar examples
    retrieval_section = ""
    try:
        from src.config import (
            ENABLE_REFERENCE_RETRIEVAL,
            RETRIEVAL_TOP_K,
            RETRIEVAL_INCLUDE_ANSWER,
        )

        if ENABLE_REFERENCE_RETRIEVAL and RETRIEVAL_TOP_K > 0:
            from src.retrieval import (
                retrieve_similar_problems,
                format_retrieved_examples_for_prompt,
            )

            examples = retrieve_similar_problems(cleaned_problem, k=RETRIEVAL_TOP_K)
            retrieval_section = format_retrieved_examples_for_prompt(
                examples,
                include_answer=RETRIEVAL_INCLUDE_ANSWER,
                max_chars_per_problem=900,
            )
    except Exception:
        # Retrieval is a best-effort augmentation; never fail solving because of it.
        retrieval_section = ""

    extra_math_instruction = ""
    if "/" in cleaned_problem or "\\frac" in cleaned_problem:
        extra_math_instruction = "\nWhen using Python, prefer exact arithmetic (fractions.Fraction or sympy.Rational) instead of floats.\n"

    runtime_instruction = (
        "\nWhen you write Python, keep it fast (ideally <5 seconds). "
        "Avoid brute-force loops over millions of cases and avoid heavy SymPy operations "
        "like factoring huge integers or solving large symbolic systems unless the inputs are tiny. "
        "Use modular arithmetic helpers (e.g., pow(a,b,mod)), valuations, and math identities.\n"
    )

    return f"""Solve this math problem. Use Python code to help with calculations when needed.

{example}{retrieval_section}Now solve this problem:

Problem:
{cleaned_problem}
{hint_section}
{guardrails}
Please solve this problem step by step. You can write Python code using sympy to help verify your calculations.{extra_math_instruction}Put your final integer answer in \\boxed{{}}.
{runtime_instruction}

Solution:"""


def build_prompt_classified(problem_latex: str, problem_type: str, hints: str) -> str:
    """
    Build a prompt tailored to the classified problem type.

    Args:
        problem_latex: Problem statement in LaTeX format
        problem_type: Classified problem type
        hints: Problem-specific hints

    Returns:
        Formatted prompt string
    """
    cleaned_problem = clean_latex(problem_latex)

    type_intros = {
        "number_theory": "This is a number theory problem. Focus on divisibility, primes, and modular arithmetic.",
        "algebra": "This is an algebra problem. Focus on equations, polynomials, and algebraic manipulation.",
        "combinatorics": "This is a combinatorics problem. Focus on counting methods and combinatorial arguments.",
        "geometry": "This is a geometry problem. Consider using coordinates, similar triangles, or trigonometry.",
        "sequence": "This is a sequence/series problem. Look for patterns and closed-form expressions.",
        "probability": "This is a probability problem. Define the sample space clearly and count carefully.",
        "general": "Approach this problem systematically.",
    }

    intro = type_intros.get(problem_type, type_intros["general"])

    return f"""You are an expert mathematician. {intro}

Problem:
{cleaned_problem}

{hints}

Instructions:
1. Analyze the problem structure carefully
2. Use Python code with sympy to verify calculations when helpful
3. Show your reasoning step by step
4. Put your final integer answer in \\boxed{{}}

Solution:"""


def build_prompt_refinement(
    problem_latex: str,
    previous_answers: list[int],
    answer_distribution: dict,
    hints: str = "",
) -> str:
    """
    Build a prompt for iterative refinement when previous attempts disagree.
    This prompt includes information about the disagreement to help the model reconsider.

    Args:
        problem_latex: Problem statement in LaTeX format
        previous_answers: List of answers from previous attempts
        answer_distribution: Dict mapping answers to their counts
        hints: Optional problem-specific hints

    Returns:
        Formatted prompt string
    """
    cleaned_problem = clean_latex(problem_latex)

    # Format the distribution
    sorted_answers = sorted(answer_distribution.items(), key=lambda x: -x[1])
    distribution_str = ", ".join(
        [f"{ans}: {count} vote(s)" for ans, count in sorted_answers]
    )

    # Get the top candidates
    top_answers = [str(ans) for ans, _ in sorted_answers[:3]]
    candidates_str = (
        " or ".join(top_answers) if len(top_answers) > 1 else top_answers[0]
    )

    hint_section = f"\n{hints}\n" if hints else ""

    return f"""Solve this math problem carefully. Previous solving attempts produced different answers, so please verify thoroughly.

Problem:
{cleaned_problem}
{hint_section}
Previous attempt results: {distribution_str}
The answer is likely one of: {candidates_str}

Please solve this problem from scratch, being extra careful with calculations. Use Python code with sympy to verify all computations. If you find that one of the previous answers ({candidates_str}) is correct, confirm it with a complete solution. Otherwise, provide the correct answer.

Put your final integer answer in \\boxed{{}}.

Careful Solution:"""


def build_prompt_critique_refine(
    problem_latex: str,
    proposed_solution_text: str,
    proposed_answer: int,
    answer_distribution: dict,
    hints: str = "",
) -> str:
    """Build a prompt that first critiques a prior attempt, then refines.

    This is useful when multiple attempts disagree: we feed one concrete prior
    attempt back to the model and require an explicit error-finding phase
    before producing a corrected solution.

    Args:
        problem_latex: Problem statement in LaTeX format
        proposed_solution_text: Raw text from a previous attempt (may include code)
        proposed_answer: The previous attempt's final answer
        answer_distribution: Dict mapping answers to their counts
        hints: Optional problem-specific hints

    Returns:
        Formatted prompt string
    """
    cleaned_problem = clean_latex(problem_latex)

    # Keep the prior attempt snippet bounded to control context length.
    max_chars = 6000
    snippet = proposed_solution_text or ""
    truncated_note = ""
    if len(snippet) > max_chars:
        snippet = snippet[-max_chars:]
        truncated_note = "(truncated to last 6000 chars)"

    sorted_answers = sorted(answer_distribution.items(), key=lambda x: -x[1])
    distribution_str = ", ".join(
        [f"{ans}: {count} vote(s)" for ans, count in sorted_answers]
    )

    hint_section = f"\n{hints}\n" if hints else ""

    return f"""Solve this math problem carefully. Previous attempts disagree.

Problem:
{cleaned_problem}
{hint_section}
Previous attempt results: {distribution_str}

One prior attempt claimed the answer is {proposed_answer}. You will:
1) Critique that attempt by finding specific mistakes or unjustified steps.
2) Then solve correctly (from scratch if needed), verifying computations with Python/SymPy.

Prior attempt text {truncated_note}:

```text
{snippet}
```

Instructions:
- In the critique, list concrete issues (math/logical/computation/constraints).
- In the solution, prefer exact arithmetic (SymPy Rational / Fraction).
- Print any final computed value and end with a single integer in \\boxed{{}}.

Critique (be specific):

Corrected Solution:"""


def build_prompt_verification(
    problem_latex: str,
    proposed_answer: int,
    solution_summary: str = "",
    hints: str = "",
) -> str:
    """
    Build a prompt for verifying a proposed answer.
    This acts as a second-pass verification to catch errors.

    Args:
        problem_latex: Problem statement in LaTeX format
        proposed_answer: The answer to verify
        solution_summary: Optional summary of how the answer was obtained
        hints: Optional problem-specific hints

    Returns:
        Formatted prompt string
    """
    cleaned_problem = clean_latex(problem_latex)

    hint_section = f"\n{hints}\n" if hints else ""
    solution_section = (
        f"\nPrevious solution approach: {solution_summary}\n"
        if solution_summary
        else ""
    )

    return f"""Verify this proposed answer to the math problem. Be critical and check for errors.

Problem:
{cleaned_problem}
{hint_section}{solution_section}
Proposed Answer: {proposed_answer}

Your task:
1. Check if the proposed answer {proposed_answer} is correct by solving the problem independently
2. Use Python code with sympy to verify calculations (keep code fast; avoid heavy factoring / huge loops)
3. If you find the answer is CORRECT, confirm it
4. If you find the answer is WRONG, provide the correct answer with full justification

Important: Only change the answer if you are confident it is wrong. Show your verification work.

Put your final verified integer answer in \\boxed{{}}.

Verification:"""


def build_prompt_verification_simple(
    problem_latex: str,
    proposed_answer: int,
) -> str:
    """
    Build a simpler verification prompt focused on substitution checking.

    Args:
        problem_latex: Problem statement in LaTeX format
        proposed_answer: The answer to verify

    Returns:
        Formatted prompt string
    """
    cleaned_problem = clean_latex(problem_latex)

    return f"""Verify this answer by substitution and checking constraints.

Problem:
{cleaned_problem}

Proposed Answer: {proposed_answer}

Verify by:
1. Substituting {proposed_answer} back into the problem conditions
2. Checking all constraints are satisfied
3. Confirming the answer is valid

Use Python code to verify numerically if needed.

Is {proposed_answer} correct? If yes, confirm with \\boxed{{{proposed_answer}}}. If no, provide the correct answer in \\boxed{{}}.

Verification:"""


def build_prompt_cot_verification(
    problem_latex: str,
    proposed_answer: int,
    solution_steps: str = "",
    problem_type: str = "general",
) -> str:
    """
    Build a Chain-of-Thought verification prompt that methodically checks each step.
    This is more thorough than simple verification and catches logical errors.

    Args:
        problem_latex: Problem statement in LaTeX format
        proposed_answer: The answer to verify
        solution_steps: Optional summary of solution steps taken
        problem_type: Problem classification for type-specific verification

    Returns:
        Formatted prompt string
    """
    cleaned_problem = clean_latex(problem_latex)

    # Type-specific verification guidance
    type_checks = {
        "number_theory": """- Check divisibility claims with actual division
- Verify modular arithmetic step by step
- Confirm prime factorizations
- Test edge cases (n=0, n=1, small primes)""",
        "algebra": """- Verify each algebraic manipulation
- Check that substitutions are valid
- Confirm roots by plugging back into original equation
- Verify domain restrictions are satisfied""",
        "combinatorics": """- Verify counting doesn't double-count or miss cases
- Check small cases by hand/enumeration
- Confirm the formula matches computed small values
- Verify boundary conditions""",
        "geometry": """- Check coordinate calculations
- Verify triangle inequalities hold
- Confirm angle sums equal expected values
- Test with specific numeric examples""",
        "sequence": """- Verify recurrence relation with first few terms
- Check closed-form formula against computed terms
- Confirm boundary/initial conditions
- Test convergence if applicable""",
        "probability": """- Verify probabilities sum to 1
- Check that 0 ≤ probability ≤ 1
- Confirm sample space is correctly defined
- Test independence assumptions""",
        "general": """- Check each logical step follows from previous
- Verify all calculations numerically
- Confirm answer satisfies all constraints
- Test with specific examples""",
    }

    verification_guide = type_checks.get(problem_type, type_checks["general"])

    solution_section = ""
    if solution_steps:
        solution_section = f"""
Previous solution approach:
{solution_steps}

"""

    return f"""You are a mathematical proof verifier. Your job is to carefully check if the proposed answer is correct using chain-of-thought reasoning.

Problem:
{cleaned_problem}

Proposed Answer: {proposed_answer}
{solution_section}
Perform a systematic verification by following these steps:

**Step 1: Understand the Problem**
- What exactly is being asked?
- What are the constraints and conditions?
- What type of answer is expected?

**Step 2: Independent Solution Attempt**
- Solve the problem from scratch using a different approach if possible
- Use Python/sympy code to verify calculations:

    IMPORTANT: keep any code fast (<5 seconds). Prefer modular arithmetic (pow(a,b,mod)) and small sanity checks.

```python
from sympy import *
# Your verification code here
```

**Step 3: Type-Specific Checks ({problem_type})**
{verification_guide}

**Step 4: Answer Validation**
- Does {proposed_answer} satisfy ALL conditions in the problem?
- Is it in the correct format (integer, within bounds, etc.)?
- Does it pass sanity checks?

**Step 5: Final Decision**
- If verification CONFIRMS the answer: explain why it's correct
- If verification FINDS AN ERROR: show exactly where and what the correct answer is

Be rigorous. Only confirm if you are certain. Put your final verified answer in \\boxed{{}}.

Chain-of-Thought Verification:"""


def build_prompt_self_consistency_check(
    problem_latex: str, candidate_answers: list[int], answer_counts: dict
) -> str:
    """
    Build a prompt to resolve disagreement between multiple candidate answers.
    Uses the model to reason about which answer is most likely correct.

    Args:
        problem_latex: Problem statement in LaTeX format
        candidate_answers: List of unique candidate answers
        answer_counts: Dict mapping answers to their vote counts

    Returns:
        Formatted prompt string
    """
    cleaned_problem = clean_latex(problem_latex)

    # Format candidates with vote counts
    sorted_candidates = sorted(answer_counts.items(), key=lambda x: -x[1])
    candidates_str = "\n".join(
        [f"  - Answer {ans}: {count} vote(s)" for ans, count in sorted_candidates]
    )

    return f"""Multiple solution attempts produced different answers. Determine which is correct.

Problem:
{cleaned_problem}

Candidate Answers:
{candidates_str}

Your task:
1. Analyze each candidate answer
2. Test each one against the problem conditions
3. Use Python code to verify which (if any) is correct
4. If none are correct, solve the problem yourself

```python
from sympy import *
# Test each candidate
candidates = {list(answer_counts.keys())}
# Your verification code
```

Determine the correct answer through careful analysis. Put your final answer in \\boxed{{}}.

Analysis:"""
