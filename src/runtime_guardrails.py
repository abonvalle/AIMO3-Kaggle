"""Runtime guardrails to reduce false-confidence answers.

Design goals:
- Be conservative: only block/reject answers when we have strong evidence the
  model did not actually solve the stated problem.
- Minimize side effects by gating on recognizable problem patterns.
- Prefer *downranking* or rejecting only code-derived answers; do not suppress
  text proofs unless they are clearly placeholder/guesses.

These guardrails are meant to catch recurring failure modes observed in traces:
- Cyclic wrap-around indexing for shift operators on Z (should be zero-padded).
- Trivial "print(constant)" programs masquerading as verification.
- Hallucinated assignments of parameters (e.g., choosing p,q) when the problem
  defines them implicitly.

The solver uses these signals to ignore suspicious code answers unless the same
answer is corroborated by a boxed answer or a consistent text answer.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from typing import Iterable, TypeGuard


@dataclass(frozen=True)
class GuardrailResult:
    flags: list[str]
    reasons: list[str]


# Match common modulo markers in LaTeX/text without relying on regex escapes
# that can fail at import time (e.g., "\m" is not a valid regex escape).
_PMOD_RE = re.compile(r"\\bmod|\\pmod|\bmodulo\b|\\mathbb\{Z\}/", re.IGNORECASE)


_GEOM_HEAVY_TERMS = {
    "triangle",
    "circle",
    "tangent",
    "perpendicular",
    "radius",
    "diameter",
    "angle",
    "chord",
    "arc",
    "polygon",
    "convex",
    "coordinate",
    "points",
    "segment",
    "line",
    "ray",
    "midpoint",
    "parallel",
}


def _is_long_geometry_defined_quantity_problem(problem_text: str) -> bool:
    """Heuristic gate for 641659-style problems.

    We only want to flag "literal-math-only" code when the problem is long,
    geometry/definition heavy, and the final computation depends on quantities
    defined earlier (sequence/alpha/etc), not a direct remainder of a simple
    constant expression.
    """
    if not problem_text:
        return False
    p = problem_text
    p_l = p.lower()

    if len(p) < 900:
        return False

    # Geometry-heavy signal.
    if not any(term in p_l for term in _GEOM_HEAVY_TERMS):
        return False

    # Definition-heavy signal.
    if (p_l.count("define") + p_l.count("let ")) < 2:
        return False

    # The "remainder" is asked, but appears to depend on defined quantities.
    # (e.g., alpha, a_n, p_n, sequences, limits)
    depends_on_defined = any(
        s in p_l
        for s in [
            "alpha",
            "a_n",
            "p_n",
            "sequence",
            "limit",
            "conver",
            "asympt",
        ]
    )

    # If the problem is a short/direct remainder statement, do not gate.
    # (This avoids side effects on typical number theory remainder problems.)
    looks_direct_remainder = (
        "remainder when" in p_l or "find the remainder" in p_l or "divided by" in p_l
    ) and not depends_on_defined

    if looks_direct_remainder:
        return False

    return ("remainder" in p_l or _mentions_modulo(p)) and depends_on_defined


def _mentions_modulo(problem_text: str) -> bool:
    if not problem_text:
        return False
    return _PMOD_RE.search(problem_text) is not None or ("mod" in problem_text.lower())


def _shift_on_integers_pattern(problem_text: str) -> bool:
    if not problem_text:
        return False
    p = problem_text
    p_l = problem_text.lower()
    mentions_shift = (
        "shift operator" in p_l
        or ("S_n" in p)
        or ("S_{n" in p)
        or re.search(r"\bS_\s*\{?n\}?\b", p) is not None
    )
    mentions_z = "\\mathbb{z}" in p_l
    mentions_finite_support = ("finitely many" in p_l) or ("\\mathcal{f}" in p_l)
    return mentions_shift and (mentions_z or mentions_finite_support)


def analyze_text(problem_text: str, generated_text: str) -> GuardrailResult:
    flags: list[str] = []
    reasons: list[str] = []

    if not generated_text:
        return GuardrailResult(flags, reasons)

    p = problem_text or ""
    p_l = p.lower()
    t = generated_text
    t_l = generated_text.lower()

    # Pattern: hallucinated assignment of (p,q) in problems that define alpha = p + sqrt(q).
    if (
        ("p" in p_l and "q" in p_l)
        and ("\\sqrt" in p or "sqrt" in p_l)
        and ("alpha" in p_l)
    ):
        # Only flag if BOTH p and q are set to small concrete integers via "assume/let".
        if re.search(r"\b(assume|let)\s+p\s*=\s*\d+", t_l) and re.search(
            r"\b(assume|let)\s+q\s*=\s*\d+", t_l
        ):
            flags.append("assumed_pq_constants")
            reasons.append(
                "Detected 'assume/let p=... and q=...' in a problem where p,q should be derived"
            )

    # Pattern: unjustified restriction to {0,1} for integer-valued functions.
    # Gate on function problems over Z with integer codomain.
    if ("function" in p_l and "\\mathbb{z" in p_l and "to" in p_l) and (
        "{0,1}" in t or "0,1" in t_l
    ):
        flags.append("restricted_to_binary")
        reasons.append(
            "Detected restricting integer-valued function to {0,1} without statement support"
        )

    return GuardrailResult(flags, reasons)


def _ast_is_int_constant(node: ast.AST) -> TypeGuard[ast.Constant]:
    """Return True iff node is an ast.Constant holding an int.

    TypeGuard helps Pylance/mypy narrow the type of the input expression.
    """

    return isinstance(node, ast.Constant) and isinstance(node.value, int)


def _ast_all_int_constants(nodes: Iterable[ast.AST]) -> bool:
    return all(_ast_is_int_constant(n) for n in nodes)


def _extract_assigned_int_constants(tree: ast.AST) -> dict[str, int]:
    assigned: dict[str, int] = {}
    for node in getattr(tree, "body", []):
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
        ):
            value = node.value
            if _ast_is_int_constant(value):
                const_val = value.value
                if isinstance(const_val, int):
                    assigned[node.targets[0].id] = const_val
    return assigned


def analyze_code(problem_text: str, code: str) -> GuardrailResult:
    flags: list[str] = []
    reasons: list[str] = []

    if not code:
        return GuardrailResult(flags, reasons)

    p = problem_text or ""

    # Guard: cyclic wrap-around in shift-on-Z problems, unless the problem explicitly mentions modulo.
    if _shift_on_integers_pattern(p) and not _mentions_modulo(p):
        if re.search(r"%\s*\d+", code) and re.search(
            r"\[.*%\s*\d+.*\]", code, flags=re.DOTALL
        ):
            flags.append("cyclic_wraparound")
            reasons.append(
                "Detected modulo-indexing in array access in a shift-on-Z problem"
            )

    # Guard: trivial constant-print programs (often used as fake "verification").
    try:
        tree = ast.parse(code)

        # Strip imports and constant assignments; look for the only effect being a print(...) call.
        nontrivial: list[ast.stmt] = []
        for stmt in tree.body:
            if isinstance(stmt, (ast.Import, ast.ImportFrom)):
                continue
            if isinstance(stmt, ast.Assign) and _ast_is_int_constant(stmt.value):
                continue
            nontrivial.append(stmt)

        def _is_print_of_int(expr: ast.AST) -> bool:
            if not isinstance(expr, ast.Call):
                return False
            if (
                isinstance(expr.func, ast.Name)
                and expr.func.id == "print"
                and expr.args
            ):
                arg = expr.args[0]
                # print(123)
                if _ast_is_int_constant(arg):
                    return True
                # print(pow(2,3,5)) where all args are ints
                if (
                    isinstance(arg, ast.Call)
                    and isinstance(arg.func, ast.Name)
                    and arg.func.id in {"pow"}
                ):
                    if arg.args and _ast_all_int_constants(arg.args):
                        return True
                return False
            return False

        is_trivial = False
        if len(nontrivial) == 1 and isinstance(nontrivial[0], ast.Expr):
            is_trivial = _is_print_of_int(nontrivial[0].value)
        elif len(nontrivial) == 1 and isinstance(nontrivial[0], ast.Assign):
            # allow: x = 123; print(x)  (rare, but still trivial)
            is_trivial = False
        elif len(nontrivial) == 2:
            if isinstance(nontrivial[0], ast.Assign) and isinstance(
                nontrivial[0].targets[0], ast.Name
            ):
                if _ast_is_int_constant(nontrivial[0].value):
                    if isinstance(nontrivial[1], ast.Expr) and isinstance(
                        nontrivial[1].value, ast.Call
                    ):
                        call = nontrivial[1].value
                        if (
                            isinstance(call.func, ast.Name)
                            and call.func.id == "print"
                            and call.args
                        ):
                            if (
                                isinstance(call.args[0], ast.Name)
                                and call.args[0].id == nontrivial[0].targets[0].id
                            ):
                                is_trivial = True

        if is_trivial:
            flags.append("trivial_constant_print")
            reasons.append(
                "Code appears to only print a constant (no real computation/verification)"
            )

        # Guard: "literal math only" for long geometry/definition-heavy problems.
        # Example failure: a huge geometry + definition problem, but code does only
        # `print(1)` or `print(pow(17,100,99991))` without computing any defined
        # quantities. We *only* apply this gate to reduce side effects.
        if _is_long_geometry_defined_quantity_problem(problem_text):
            load_names: set[str] = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                    load_names.add(node.id)

            # Allow-list of names that can appear in literal computations.
            allow = {
                "print",
                "pow",
                "int",
                "abs",
                "min",
                "max",
                "sum",
                "range",
                "len",
                "Fraction",
                "Rational",
                "Integer",
            }

            # If the program contains no "real" variable references beyond this allow-list,
            # it's likely not computing the defined quantities from the problem.
            real_vars = {n for n in load_names if n not in allow}

            has_control_flow = any(
                isinstance(
                    node, (ast.For, ast.While, ast.If, ast.FunctionDef, ast.ClassDef)
                )
                for node in ast.walk(tree)
            )

            if (not real_vars) and (not has_control_flow):
                flags.append("literal_math_only")
                reasons.append(
                    "For a long geometry/definition-heavy problem, code appears to be only literal math (no variables linked to defined quantities)"
                )

        # Guard: assigning p,q to constants in alpha=p+sqrt(q)-type problems.
        p_l = p.lower()
        if (
            ("alpha" in p_l)
            and ("p" in p_l and "q" in p_l)
            and ("\\sqrt" in p or "sqrt" in p_l)
        ):
            assigned = _extract_assigned_int_constants(tree)
            if "p" in assigned and "q" in assigned:
                flags.append("hardcoded_pq")
                reasons.append(
                    "Detected p and q hardcoded to integer constants in code"
                )

    except Exception:
        # If parsing fails, don't add a guardrail (avoid side effects).
        pass

    return GuardrailResult(flags, reasons)


def should_reject_code_answer(
    *,
    problem_text: str,
    generated_text: str,
    code: str,
    code_answer: int | None,
    boxed_answer: int | None,
    text_answer: int | None,
) -> GuardrailResult:
    """Decide whether to reject a code-derived answer.

    Conservative policy:
    - Only reject when code is suspicious AND the answer is not corroborated by
      a boxed answer or a matching text answer.
    - This keeps side effects low: a correct text proof with a boxed final stays.
    """

    if code_answer is None:
        return GuardrailResult([], [])

    code_res = analyze_code(problem_text, code)
    text_res = analyze_text(problem_text, generated_text)

    flags = list(dict.fromkeys(code_res.flags + text_res.flags))
    reasons = code_res.reasons + text_res.reasons

    if not flags:
        return GuardrailResult([], [])

    corroborated = False
    if boxed_answer is not None and int(boxed_answer) == int(code_answer):
        corroborated = True
    if text_answer is not None and int(text_answer) == int(code_answer):
        corroborated = True

    # Only reject for strong code-level smells.
    strong_code_smells = {
        "trivial_constant_print",
        "cyclic_wraparound",
        "hardcoded_pq",
        "literal_math_only",
    }
    if any(f in strong_code_smells for f in flags) and not corroborated:
        return GuardrailResult(flags, reasons)

    return GuardrailResult([], [])
