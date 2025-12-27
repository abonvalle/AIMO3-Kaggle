"""Problem classification for AIMO Competition Solution.

Routes problems to specialized prompts and strategies.
Supports both keyword-based and embedding-based classification.
"""

from typing import Any, Dict, List, Literal, Optional, Tuple, cast
import numpy as np

from src.logger import get_logger

logger = get_logger(__name__)

# -----------------------------------------------------------------------------
# Embedding-based classification (lazy loaded)
# -----------------------------------------------------------------------------
NonGeneralProblemType = Literal[
    "number_theory",
    "algebra",
    "combinatorics",
    "geometry",
    "sequence",
    "probability",
]
ProblemType = Literal[NonGeneralProblemType, "general"]

ClassificationMethod = Literal["keyword", "embedding"]

_embedding_model: Optional[Any] = None
_type_embeddings: Optional[Dict[NonGeneralProblemType, np.ndarray]] = None


# Reference descriptions for each problem type (used for embedding classification)
PROBLEM_TYPE_DESCRIPTIONS: Dict[NonGeneralProblemType, str] = {
    "number_theory": """
    Number theory problems involving divisibility, prime numbers, greatest common divisor (GCD),
    least common multiple (LCM), modular arithmetic, remainders, factorization, digits,
    Euler's totient function, Fermat's little theorem, perfect squares, congruences,
    and properties of integers.
    """,
    "algebra": """
    Algebra problems involving equations, polynomials, solving for variables, quadratic equations,
    roots of polynomials, coefficients, factoring expressions, expanding expressions,
    inequalities, systems of equations, linear equations, cubic equations, Vieta's formulas,
    and algebraic manipulation.
    """,
    "combinatorics": """
    Combinatorics problems involving counting, arrangements, permutations, combinations,
    number of ways, distribution, partitions, subsets, bijections, pigeonhole principle,
    inclusion-exclusion, derangements, binomial coefficients, and counting arguments.
    """,
    "geometry": """
    Geometry problems involving triangles, circles, angles, area, perimeter, polygons,
    quadrilaterals, radius, diameter, tangent lines, perpendicular lines, parallel lines,
    congruent figures, similar triangles, inscribed shapes, circumscribed shapes,
    coordinate geometry, and trigonometry.
    """,
    "sequence": """
    Sequence and series problems involving arithmetic sequences, geometric sequences,
    recursive formulas, Fibonacci numbers, nth term, partial sums, telescoping series,
    infinite series, convergence, limits, patterns in sequences, and recurrence relations.
    """,
    "probability": """
    Probability problems involving random events, expected value, chance, dice, coins,
    fair games, biased events, independent events, conditional probability, Bayes' theorem,
    sample spaces, and probability distributions.
    """,
}


def _load_embedding_model():
    """Lazy load the sentence transformer model for embedding classification."""
    global _embedding_model

    if _embedding_model is not None:
        return _embedding_model

    try:
        from sentence_transformers import SentenceTransformer
        from src.config import EMBEDDING_MODEL

        logger.info(f"Loading embedding model: {EMBEDDING_MODEL}")
        _embedding_model = SentenceTransformer(EMBEDDING_MODEL)
        logger.info("Embedding model loaded successfully")
        return _embedding_model
    except ImportError:
        logger.warning(
            "sentence-transformers not installed, falling back to keyword classification"
        )
        return None
    except Exception as e:
        logger.warning(
            f"Failed to load embedding model: {e}, falling back to keyword classification"
        )
        return None


def _get_type_embeddings() -> Optional[Dict[NonGeneralProblemType, np.ndarray]]:
    """Get or compute embeddings for problem type descriptions."""
    global _type_embeddings

    if _type_embeddings is not None:
        return _type_embeddings

    model = _load_embedding_model()
    if model is None:
        return None

    logger.info("Computing problem type embeddings...")
    _type_embeddings = {}
    for ptype, description in PROBLEM_TYPE_DESCRIPTIONS.items():
        _type_embeddings[ptype] = model.encode(description, normalize_embeddings=True)

    logger.info(f"Computed embeddings for {len(_type_embeddings)} problem types")
    return _type_embeddings


def classify_problem_embedding(problem: str) -> Tuple[ProblemType, float]:
    """
    Classify a problem using sentence embeddings.

    Args:
        problem: The problem text

    Returns:
        Tuple of (problem_type, confidence_score)
    """
    from src.config import EMBEDDING_CLASSIFICATION_THRESHOLD

    model = _load_embedding_model()
    type_embeddings = _get_type_embeddings()

    if model is None or type_embeddings is None:
        return "general", 0.0

    # Encode the problem
    problem_embedding = model.encode(problem, normalize_embeddings=True)

    # Compute cosine similarity with each type
    similarities: Dict[NonGeneralProblemType, float] = {}
    for ptype, type_emb in type_embeddings.items():
        similarity = np.dot(problem_embedding, type_emb)
        similarities[ptype] = similarity

    # Get best match
    best_type = max(similarities, key=lambda k: similarities[k])
    best_score = similarities[best_type]

    # Log all similarities for debugging
    sorted_sims = sorted(similarities.items(), key=lambda x: -x[1])
    logger.debug(
        f"Embedding similarities: {[(t, f'{s:.3f}') for t, s in sorted_sims[:3]]}"
    )

    if best_score < EMBEDDING_CLASSIFICATION_THRESHOLD:
        logger.debug(
            f"Best similarity {best_score:.3f} below threshold, using 'general'"
        )
        return "general", best_score

    return best_type, best_score


def classify_problem_hybrid(
    problem: str,
) -> Tuple[ProblemType, ClassificationMethod, float]:
    """
    Hybrid classification using both keywords and embeddings.
    Returns the result with higher confidence.

    Args:
        problem: The problem text

    Returns:
        Tuple of (problem_type, method_used, confidence)
    """
    from src.config import ENABLE_EMBEDDING_CLASSIFICATION

    # Keyword-based classification
    keyword_type = classify_problem_keywords(problem)
    keyword_score = _get_keyword_confidence(problem, keyword_type)

    # Embedding-based classification (if enabled)
    if ENABLE_EMBEDDING_CLASSIFICATION:
        try:
            embed_type, embed_score = classify_problem_embedding(problem)

            # Choose the more confident classification
            # Embedding scores are typically 0.3-0.8, keyword scores are 0-1
            # Normalize keyword score for comparison
            normalized_keyword_score = min(
                keyword_score / 5, 1.0
            )  # 5+ keywords = max confidence

            logger.debug(
                f"Keyword: {keyword_type} ({normalized_keyword_score:.2f}), Embedding: {embed_type} ({embed_score:.2f})"
            )

            if embed_score > normalized_keyword_score and embed_score > 0.4:
                return embed_type, "embedding", embed_score
            else:
                return keyword_type, "keyword", normalized_keyword_score
        except Exception as e:
            logger.debug(f"Embedding classification failed: {e}, using keywords")
            return keyword_type, "keyword", keyword_score

    return keyword_type, "keyword", keyword_score


def _get_keyword_confidence(problem: str, problem_type: ProblemType) -> float:
    """Get confidence score for keyword-based classification."""
    if problem_type == "general":
        return 0.0

    problem_lower = problem.lower()
    keywords = PROBLEM_TYPES.get(problem_type, [])
    matches = sum(1 for kw in keywords if kw in problem_lower)
    return float(matches)


# Keywords for each problem type
PROBLEM_TYPES: Dict[NonGeneralProblemType, List[str]] = {
    "number_theory": [
        "divisible",
        "divisibility",
        "prime",
        "primes",
        "gcd",
        "lcm",
        "modulo",
        "mod ",
        "remainder",
        "factor",
        "factors",
        "divides",
        "coprime",
        "relatively prime",
        "congruent",
        "congruence",
        "euler",
        "fermat",
        "totient",
        "phi function",
        "digit",
        "digits",
        "perfect square",
        "perfect cube",
        "square-free",
        "divisor",
    ],
    "algebra": [
        "equation",
        "equations",
        "polynomial",
        "polynomials",
        "solve for",
        "find x",
        "find y",
        "quadratic",
        "root",
        "roots",
        "coefficient",
        "variable",
        "expression",
        "simplify",
        "factor",
        "expand",
        "inequality",
        "inequalities",
        "system of",
        "linear",
        "cubic",
        "degree",
        "leading coefficient",
        "rational",
        "irrational",
    ],
    "combinatorics": [
        "ways",
        "arrange",
        "arrangement",
        "choose",
        "selection",
        "permutation",
        "permutations",
        "combination",
        "combinations",
        "count",
        "counting",
        "how many",
        "number of ways",
        "distribute",
        "partition",
        "partitions",
        "subset",
        "subsets",
        "bijection",
        "pigeonhole",
        "inclusion-exclusion",
        "derangement",
        "binomial",
    ],
    "geometry": [
        "triangle",
        "triangles",
        "circle",
        "circles",
        "angle",
        "angles",
        "area",
        "perimeter",
        "polygon",
        "quadrilateral",
        "rectangle",
        "square",
        "radius",
        "diameter",
        "circumference",
        "tangent",
        "perpendicular",
        "parallel",
        "congruent",
        "similar",
        "vertex",
        "vertices",
        "side",
        "sides",
        "diagonal",
        "inscribed",
        "circumscribed",
    ],
    "sequence": [
        "sequence",
        "sequences",
        "series",
        "sum of",
        "nth term",
        "recursive",
        "recursion",
        "fibonacci",
        "arithmetic",
        "geometric",
        "telescoping",
        "partial sum",
        "infinite series",
        "converge",
        "limit",
        "pattern",
        "term",
        "terms",
        "recurrence",
    ],
    "probability": [
        "probability",
        "expected",
        "expectation",
        "random",
        "chance",
        "likely",
        "unlikely",
        "dice",
        "coin",
        "fair",
        "biased",
        "independent",
        "dependent",
        "conditional",
        "bayes",
    ],
}

# Specialized hints for each problem type
PROBLEM_HINTS: Dict[ProblemType, str] = {
    "number_theory": """Hints for Number Theory:
- Consider using modular arithmetic and properties of divisibility
- Check if prime factorization helps
- Look for patterns in remainders
- Consider using Euler's totient or Fermat's little theorem if relevant
- For digit problems, think about place values""",
    "algebra": """Hints for Algebra:
- Try substitution or factoring
- Look for symmetric expressions
- Consider completing the square for quadratics
- Check if Vieta's formulas apply
- For systems, consider elimination or substitution""",
    "combinatorics": """Hints for Combinatorics:
- Identify if order matters (permutation vs combination)
- Consider using complementary counting
- Look for bijections to simpler problems
- Check if stars and bars or PIE applies
- Think about generating functions for complex counts""",
    "geometry": """Hints for Geometry:
- Draw a clear diagram
- Look for similar triangles or congruent figures
- Consider using coordinates if traditional methods are complex
- Check for cyclic quadrilaterals or power of a point
- Use trigonometry when angles are involved""",
    "sequence": """Hints for Sequences:
- Look for a pattern in the first few terms
- Try to find a closed-form formula
- Consider telescoping for sums
- Check if it's arithmetic, geometric, or recursive
- Use generating functions for complex recurrences""",
    "probability": """Hints for Probability:
- Clearly define the sample space
- Use complementary probability when easier
- Check for independence
- Consider using expected value linearity
- For conditional probability, use Bayes' theorem""",
    "general": """General approach:
- Read the problem carefully and identify what's being asked
- Break down into smaller steps
- Look for patterns or simplifications
- Verify your answer makes sense""",
}


def classify_problem_keywords(problem: str) -> ProblemType:
    """
    Classify a math problem using keyword matching.

    Args:
        problem: The problem text

    Returns:
        Problem type string
    """
    problem_lower = problem.lower()

    scores: Dict[NonGeneralProblemType, int] = {}
    matched_keywords: Dict[NonGeneralProblemType, List[str]] = {}

    for ptype, keywords in PROBLEM_TYPES.items():
        matches = [kw for kw in keywords if kw in problem_lower]
        scores[ptype] = len(matches)
        matched_keywords[ptype] = matches

    # Get the best matching type
    best_type = max(scores, key=lambda k: scores[k])
    best_score = scores[best_type]

    if best_score == 0:
        logger.debug("No specific problem type detected via keywords, using 'general'")
        return "general"

    logger.debug(f"Keyword classification: {best_type} (score: {best_score})")
    logger.debug(f"Matched keywords: {matched_keywords[best_type][:5]}")

    return best_type


def classify_problem(problem: str) -> ProblemType:
    """
    Classify a math problem into a category using hybrid approach.
    Uses embeddings if available, falls back to keywords.

    Args:
        problem: The problem text

    Returns:
        Problem type string
    """
    problem_type, method, confidence = classify_problem_hybrid(problem)
    logger.info(
        f"Problem classified as: {problem_type} (method: {method}, confidence: {confidence:.2f})"
    )
    return problem_type


def get_problem_hint(problem_type: ProblemType | str) -> str:
    """
    Get specialized hints for a problem type.

    Args:
        problem_type: The classified problem type

    Returns:
        Hint string for the problem type
    """
    if problem_type in PROBLEM_HINTS:
        return PROBLEM_HINTS[cast(ProblemType, problem_type)]
    return PROBLEM_HINTS["general"]


def get_difficulty_estimate(problem: str) -> str:
    """
    Estimate problem difficulty based on text analysis.

    Args:
        problem: The problem text

    Returns:
        Difficulty level: 'easy', 'medium', 'hard'
    """
    problem_lower = problem.lower()

    # Hard indicators
    hard_indicators = [
        "prove that",
        "show that",
        "for all",
        "there exist",
        "if and only if",
        "iff",
        "olympiad",
        "imo",
        "usamo",
        "minimize",
        "maximize",
        "optimal",
        "unique",
    ]

    # Easy indicators
    easy_indicators = [
        "compute",
        "calculate",
        "find the value",
        "what is",
        "evaluate",
        "simplify",
    ]

    hard_count = sum(1 for ind in hard_indicators if ind in problem_lower)
    easy_count = sum(1 for ind in easy_indicators if ind in problem_lower)

    # Also consider problem length (longer often = harder)
    word_count = len(problem.split())

    if hard_count >= 2 or word_count > 150:
        return "hard"
    elif easy_count >= 2 and word_count < 50:
        return "easy"
    else:
        return "medium"


def get_classification_info(problem: str) -> dict:
    """
    Get complete classification information for a problem.
    Uses hybrid classification (embeddings + keywords).

    Args:
        problem: The problem text

    Returns:
        Dictionary with type, difficulty, hints, method, confidence
    """
    problem_type, method, confidence = classify_problem_hybrid(problem)
    difficulty = get_difficulty_estimate(problem)
    hints = get_problem_hint(problem_type)

    return {
        "type": problem_type,
        "difficulty": difficulty,
        "hints": hints,
        "classification_method": method,
        "classification_confidence": confidence,
    }
