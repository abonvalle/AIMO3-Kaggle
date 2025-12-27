"""AIMO Competition Solution Package."""

from src.config import (
    MODEL_NAME,
    MODEL_BACKEND,
    MAX_NEW_TOKENS,
    DEFAULT_ANSWER,
    NUM_ATTEMPTS,
    TEMPERATURE,
    CODE_TIMEOUT,
    ENABLE_CODE_EXECUTION,
    ENABLE_ITERATIVE_REFINEMENT,
    REFINEMENT_THRESHOLD,
    MAX_REFINEMENT_ATTEMPTS,
    CODE_MAX_RETRIES,
    ENABLE_CODE_RETRY,
)
from src.model import (
    get_model_and_tokenizer,
    is_gguf_backend,
    is_remote_backend,
    generate_gguf,
    generate_remote,
)
from src.solver import (
    solve_math_problem,
    solve_single_attempt,
    get_cached_model_and_tokenizer,
    clear_model_cache,
)
from src.data import load_reference_data, split_train_validation
from src.latex import clean_latex
from src.answer import extract_answer, extract_boxed_answer
from src.voting import majority_vote, weighted_majority_vote, compute_attempt_metadata
from src.prompt import (
    build_prompt,
    build_prompt_tir,
    build_prompt_with_cot,
    build_prompt_classified,
    build_prompt_refinement,
)
from src.code_executor import (
    extract_code_blocks,
    execute_code,
    execute_code_with_retry,
    execute_and_extract,
    try_fix_code,
)
from src.validation import (
    validate_and_fix_answer,
    validate_answer_basic,
    extract_constraints,
    apply_modulo_constraint,
    check_answer_agreement,
)
from src.classification import (
    classify_problem,
    get_problem_hint,
    get_difficulty_estimate,
    get_classification_info,
    PROBLEM_TYPES,
)

__all__ = [
    # Config
    "MODEL_NAME",
    "MODEL_BACKEND",
    "MAX_NEW_TOKENS",
    "DEFAULT_ANSWER",
    "NUM_ATTEMPTS",
    "TEMPERATURE",
    "CODE_TIMEOUT",
    "ENABLE_CODE_EXECUTION",
    "ENABLE_ITERATIVE_REFINEMENT",
    "REFINEMENT_THRESHOLD",
    "MAX_REFINEMENT_ATTEMPTS",
    "CODE_MAX_RETRIES",
    "ENABLE_CODE_RETRY",
    # Model
    "get_model_and_tokenizer",
    "is_gguf_backend",
    "is_remote_backend",
    "generate_gguf",
    "generate_remote",
    # Solver
    "solve_math_problem",
    "solve_single_attempt",
    "get_cached_model_and_tokenizer",
    "clear_model_cache",
    # Data
    "load_reference_data",
    "split_train_validation",
    # Processing
    "clean_latex",
    "extract_answer",
    "extract_boxed_answer",
    "majority_vote",
    "weighted_majority_vote",
    "compute_attempt_metadata",
    # Prompts
    "build_prompt",
    "build_prompt_tir",
    "build_prompt_with_cot",
    "build_prompt_classified",
    "build_prompt_refinement",
    # Code execution
    "extract_code_blocks",
    "execute_code",
    "execute_code_with_retry",
    "execute_and_extract",
    "try_fix_code",
    # Validation
    "validate_and_fix_answer",
    "validate_answer_basic",
    "extract_constraints",
    "apply_modulo_constraint",
    "check_answer_agreement",
    # Classification
    "classify_problem",
    "get_problem_hint",
    "get_difficulty_estimate",
    "get_classification_info",
    "PROBLEM_TYPES",
]
