"""
Core problem solver for AIMO Competition Solution.
Supports both GGUF (llama-cpp-python) and Transformers backends.
Includes problem classification, weighted voting, iterative refinement, and caching.
"""

from threading import Thread
from typing import Optional, Tuple

from src.config import (
    MAX_NEW_TOKENS,
    DEFAULT_ANSWER,
    NUM_ATTEMPTS,
    TEMPERATURE,
    ENABLE_CODE_EXECUTION,
    ENABLE_ITERATIVE_REFINEMENT,
    REFINEMENT_THRESHOLD,
    MAX_REFINEMENT_ATTEMPTS,
    ENABLE_TEMPERATURE_SCHEDULING,
    TEMPERATURE_SCHEDULE,
    ENABLE_VERIFICATION,
    VERIFICATION_CONFIDENCE_THRESHOLD,
    VERIFICATION_AGREEMENT_THRESHOLD,
    ENABLE_COT_VERIFICATION,
    COT_VERIFICATION_TEMPERATURE,
    ENABLE_ADAPTIVE_ATTEMPTS,
    EASY_PROBLEM_ATTEMPTS,
    MEDIUM_PROBLEM_ATTEMPTS,
    HARD_PROBLEM_ATTEMPTS,
    ENABLE_EARLY_STOPPING,
    EARLY_STOPPING_THRESHOLD,
    EARLY_STOPPING_MIN_ATTEMPTS,
    ENABLE_MULTI_TURN_CODE,
)
from src.model import (
    get_model_and_tokenizer,
    is_gguf_backend,
    is_remote_backend,
    generate_gguf,
    generate_remote,
)
from src.answer import extract_answer, extract_boxed_answer
from src.voting import majority_vote, weighted_majority_vote
from src.prompt import (
    build_prompt_tir,
    build_prompt_verification,
    build_prompt_cot_verification,
    build_prompt_self_consistency_check,
)
from src.code_executor import (
    execute_and_extract,
    execute_and_extract_multi_turn,
    build_code_continuation_prompt,
    extract_code_blocks,
)
from src.runtime_guardrails import should_reject_code_answer
from src.validation import validate_and_fix_answer, check_answer_agreement
from src.classification import get_classification_info
from src.logger import get_logger

logger = get_logger(__name__)

# -----------------------------------------------------------------------------
# Model Caching
# -----------------------------------------------------------------------------
_cached_model = None
_cached_tokenizer = None
_model_loaded = False


def get_cached_model_and_tokenizer():
    """
    Get cached model and tokenizer, loading only once.
    This provides explicit caching control beyond model.py's lazy loading.

    Returns:
        Tuple of (model, tokenizer)
    """
    global _cached_model, _cached_tokenizer, _model_loaded

    if not _model_loaded:
        logger.info("Loading model and tokenizer (will be cached)...")
        _cached_model, _cached_tokenizer = get_model_and_tokenizer()
        _model_loaded = True
        logger.info("Model cached successfully")
    else:
        logger.debug("Using cached model and tokenizer")

    return _cached_model, _cached_tokenizer


def clear_model_cache():
    """
    Clear the cached model and tokenizer to free memory.
    """
    global _cached_model, _cached_tokenizer, _model_loaded
    _cached_model = None
    _cached_tokenizer = None
    _model_loaded = False
    logger.info("Model cache cleared")


def get_temperature_for_attempt(attempt_num: int) -> float:
    """
    Get the temperature to use for a given attempt number.
    Uses temperature scheduling if enabled, otherwise uses static temperature.

    Args:
        attempt_num: 1-indexed attempt number

    Returns:
        Temperature value for this attempt
    """
    if not ENABLE_TEMPERATURE_SCHEDULING:
        # Fall back to original behavior: greedy for first, TEMPERATURE for rest
        return 0.0 if attempt_num == 1 else TEMPERATURE

    # Use schedule (0-indexed)
    idx = attempt_num - 1
    if idx < len(TEMPERATURE_SCHEDULE):
        return TEMPERATURE_SCHEDULE[idx]
    else:
        # If we have more attempts than schedule entries, use the last value
        return TEMPERATURE_SCHEDULE[-1] if TEMPERATURE_SCHEDULE else TEMPERATURE


def get_num_attempts_for_difficulty(difficulty: str) -> int:
    """
    Get the number of attempts based on problem difficulty.

    Args:
        difficulty: Problem difficulty ('easy', 'medium', 'hard')

    Returns:
        Number of attempts to use
    """
    if not ENABLE_ADAPTIVE_ATTEMPTS:
        return NUM_ATTEMPTS

    if difficulty == "easy":
        return EASY_PROBLEM_ATTEMPTS
    elif difficulty == "hard":
        return HARD_PROBLEM_ATTEMPTS
    else:  # medium or unknown
        return MEDIUM_PROBLEM_ATTEMPTS


def check_early_stopping(
    answers: list,
    all_metadata: Optional[list[dict]] = None,
    min_attempts: int = EARLY_STOPPING_MIN_ATTEMPTS,
) -> tuple[bool, float]:
    """
    Check if we should stop early due to high agreement.

    Args:
        answers: List of answers so far
        min_attempts: Minimum attempts before early stopping

    Returns:
        Tuple of (should_stop, agreement_ratio)
    """
    if not ENABLE_EARLY_STOPPING:
        return False, 0.0

    if len(answers) < min_attempts:
        return False, 0.0

    valid_answers = [a for a in answers if a is not None]
    # Do not early-stop based on missing answers. Require enough non-None answers
    # to establish real agreement.
    if len(valid_answers) < min_attempts:
        return False, 0.0

    from collections import Counter

    counter = Counter(valid_answers)
    most_common_count = counter.most_common(1)[0][1]
    agreement = most_common_count / len(valid_answers)

    should_stop = agreement >= EARLY_STOPPING_THRESHOLD

    # Guardrail: don't early-stop on pure text agreement with no strong signal.
    # This avoids cases where all attempts converge to the same spurious number
    # (e.g., from a heuristic extractor) while code never succeeded.
    if should_stop and all_metadata:
        md_slice = all_metadata[: len(answers)]
        has_strong_signal = any(
            m.get("code_success") or m.get("has_boxed") for m in md_slice
        )
        if not has_strong_signal:
            return False, agreement

    if should_stop:
        logger.info(
            f"Early stopping triggered: {agreement:.0%} agreement among {len(valid_answers)}/{len(answers)} non-None answers"
        )

    return should_stop, agreement


def _solve_single_attempt_gguf(
    problem_latex: str,
    model,
    tokenizer,
    attempt_num: int = 1,
    use_sampling: bool = True,
    hints: str = "",
    custom_prompt: str | None = None,
    temperature_override: float | None = None,
    problem_type: str = "general",
) -> Tuple[Optional[int], dict]:
    """
    Single solution attempt using GGUF backend.

    Returns:
        Tuple of (answer, metadata_dict)
    """
    # Use custom prompt if provided (e.g., for refinement), otherwise build standard prompt
    prompt = (
        custom_prompt
        if custom_prompt
        else build_prompt_tir(problem_latex, hints=hints, problem_type=problem_type)
    )

    # Determine temperature: override > scheduling > default behavior
    if temperature_override is not None:
        temperature = temperature_override
    elif use_sampling:
        temperature = get_temperature_for_attempt(attempt_num)
    else:
        temperature = 0.0

    metadata = {
        "attempt_num": attempt_num,
        "code_answer": None,
        "text_answer": None,
        "code_success": False,
        "code_attempted": ENABLE_CODE_EXECUTION,
        "has_boxed": False,
        "is_greedy": temperature == 0.0,
        "code_text_agree": False,
        "is_refinement": custom_prompt is not None,
        "temperature": temperature,
        "generated_text": "",
        "guardrail_flags": [],
        "guardrail_reasons": [],
    }

    try:
        logger.debug(
            f"Attempt {attempt_num}: Generating with temperature={temperature}"
        )

        generated_text = generate_gguf(
            model,
            prompt,
            max_tokens=MAX_NEW_TOKENS,
            temperature=temperature,
        )

        logger.debug(
            f"Attempt {attempt_num}: Generation complete, {len(generated_text)} chars"
        )

        # Store generated text in metadata for trace saving
        metadata["generated_text"] = generated_text

        # Try code execution first if enabled
        code_answer = None
        code_used = ""
        code_turns = 1
        if ENABLE_CODE_EXECUTION:
            if ENABLE_MULTI_TURN_CODE:
                # Multi-turn code execution: allow model to see output and iterate
                def generate_continuation(prompt: str) -> str:
                    return generate_gguf(
                        model,
                        prompt,
                        max_tokens=MAX_NEW_TOKENS // 2,
                        temperature=temperature,
                    )

                code_answer, updated_text, code_turns = execute_and_extract_multi_turn(
                    generated_text,
                    generate_continuation,
                    build_code_continuation_prompt,
                    problem_latex,
                )
                # Prefer the updated text (includes tool feedback) for downstream extraction/logging
                if updated_text:
                    generated_text = updated_text
                    metadata["generated_text"] = generated_text
                if code_turns > 1:
                    logger.info(
                        f"Attempt {attempt_num}: Multi-turn code used {code_turns} turns"
                    )
            else:
                # Single-turn code execution
                code_answer = execute_and_extract(generated_text)

            # Keep the last code block as "code_used" for guardrails/debug.
            try:
                blocks = extract_code_blocks(generated_text)
                if blocks:
                    code_used = blocks[-1]
            except Exception:
                code_used = ""

        # Extract boxed answer first (more reliable)
        boxed_answer = extract_boxed_answer(generated_text)
        if boxed_answer is not None:
            metadata["has_boxed"] = True

        # Extract answer from text (boxed or last number). Pass problem for modulo-aware extraction.
        text_answer = extract_answer(generated_text, problem_latex)
        metadata["text_answer"] = text_answer

        # Runtime guardrails: reject suspicious code-derived answers unless corroborated.
        if code_answer is not None:
            rejection = should_reject_code_answer(
                problem_text=problem_latex,
                generated_text=generated_text,
                code=code_used,
                code_answer=code_answer,
                boxed_answer=boxed_answer,
                text_answer=text_answer,
            )
            if rejection.flags:
                metadata["guardrail_flags"] = rejection.flags
                metadata["guardrail_reasons"] = rejection.reasons
                logger.info(
                    f"Attempt {attempt_num}: Rejecting code answer {code_answer} due to guardrails: {', '.join(rejection.flags)}"
                )
                code_answer = None
            else:
                metadata["code_answer"] = code_answer
                metadata["code_success"] = True
                metadata["code_turns"] = code_turns
                logger.info(
                    f"Attempt {attempt_num}: Got answer from code execution: {code_answer}"
                )

        # Check if code and text answers agree
        if code_answer is not None and text_answer is not None:
            metadata["code_text_agree"] = code_answer == text_answer
            if metadata["code_text_agree"]:
                logger.debug(
                    f"Attempt {attempt_num}: Code and text answers match: {code_answer}"
                )
            else:
                logger.debug(
                    f"Attempt {attempt_num}: Code={code_answer}, Text={text_answer}, using code"
                )

        # Prefer code answer if available, otherwise use text answer
        final_answer = code_answer if code_answer is not None else text_answer
        return final_answer, metadata

    except Exception as e:
        logger.error(f"Attempt {attempt_num}: Error - {e}")
        return None, metadata


def _solve_single_attempt_remote(
    problem_latex: str,
    model,
    tokenizer,
    attempt_num: int = 1,
    use_sampling: bool = True,
    hints: str = "",
    custom_prompt: str | None = None,
    temperature_override: float | None = None,
    problem_type: str = "general",
) -> Tuple[Optional[int], dict]:
    """Single solution attempt using remote HTTP inference backend."""

    prompt = (
        custom_prompt
        if custom_prompt
        else build_prompt_tir(problem_latex, hints=hints, problem_type=problem_type)
    )

    if temperature_override is not None:
        temperature = temperature_override
    elif use_sampling:
        temperature = get_temperature_for_attempt(attempt_num)
    else:
        temperature = 0.0

    metadata = {
        "attempt_num": attempt_num,
        "code_answer": None,
        "text_answer": None,
        "code_success": False,
        "code_attempted": ENABLE_CODE_EXECUTION,
        "has_boxed": False,
        "is_greedy": temperature == 0.0,
        "code_text_agree": False,
        "is_refinement": custom_prompt is not None,
        "temperature": temperature,
        "generated_text": "",
        "backend": "remote",
        "guardrail_flags": [],
        "guardrail_reasons": [],
    }

    try:
        logger.debug(
            f"Attempt {attempt_num}: Remote generation with temperature={temperature}"
        )

        generated_text = generate_remote(
            model,
            prompt,
            max_tokens=MAX_NEW_TOKENS,
            temperature=temperature,
        )
        metadata["generated_text"] = generated_text

        code_answer = None
        code_used = ""
        code_turns = 1
        if ENABLE_CODE_EXECUTION:
            if ENABLE_MULTI_TURN_CODE:

                def generate_continuation(cont_prompt: str) -> str:
                    return generate_remote(
                        model,
                        cont_prompt,
                        max_tokens=MAX_NEW_TOKENS // 2,
                        temperature=temperature,
                    )

                code_answer, updated_text, code_turns = execute_and_extract_multi_turn(
                    generated_text,
                    generate_continuation,
                    build_code_continuation_prompt,
                    problem_latex,
                )

                if updated_text:
                    generated_text = updated_text
                    metadata["generated_text"] = generated_text
                if code_turns > 1:
                    logger.info(
                        f"Attempt {attempt_num}: Multi-turn code used {code_turns} turns"
                    )
            else:
                code_answer = execute_and_extract(generated_text)

            try:
                blocks = extract_code_blocks(generated_text)
                if blocks:
                    code_used = blocks[-1]
            except Exception:
                code_used = ""

        boxed_answer = extract_boxed_answer(generated_text)
        if boxed_answer is not None:
            metadata["has_boxed"] = True

        text_answer = extract_answer(generated_text, problem_latex)
        metadata["text_answer"] = text_answer

        if code_answer is not None:
            rejection = should_reject_code_answer(
                problem_text=problem_latex,
                generated_text=generated_text,
                code=code_used,
                code_answer=code_answer,
                boxed_answer=boxed_answer,
                text_answer=text_answer,
            )
            if rejection.flags:
                metadata["guardrail_flags"] = rejection.flags
                metadata["guardrail_reasons"] = rejection.reasons
                logger.info(
                    f"Attempt {attempt_num}: Rejecting code answer {code_answer} due to guardrails: {', '.join(rejection.flags)}"
                )
                code_answer = None
            else:
                metadata["code_answer"] = code_answer
                metadata["code_success"] = True
                metadata["code_turns"] = code_turns
                logger.info(
                    f"Attempt {attempt_num}: Got answer from code execution: {code_answer}"
                )

        if code_answer is not None and text_answer is not None:
            metadata["code_text_agree"] = code_answer == text_answer

        final_answer = code_answer if code_answer is not None else text_answer
        return final_answer, metadata

    except Exception as e:
        logger.error(f"Attempt {attempt_num}: Remote backend error - {e}")
        return None, metadata


def _solve_single_attempt_transformers(
    problem_latex: str,
    model,
    tokenizer,
    attempt_num: int = 1,
    use_sampling: bool = True,
    hints: str = "",
    custom_prompt: str | None = None,
    temperature_override: float | None = None,
    problem_type: str = "general",
) -> Tuple[Optional[int], dict]:
    """
    Single solution attempt using Transformers backend.

    Returns:
        Tuple of (answer, metadata_dict)
    """
    from transformers import TextIteratorStreamer

    # Use custom prompt if provided (e.g., for refinement), otherwise build standard prompt
    prompt = (
        custom_prompt
        if custom_prompt
        else build_prompt_tir(problem_latex, hints=hints, problem_type=problem_type)
    )

    # Determine temperature: override > scheduling > default behavior
    if temperature_override is not None:
        temperature = temperature_override
    elif use_sampling:
        temperature = get_temperature_for_attempt(attempt_num)
    else:
        temperature = 0.0

    metadata = {
        "attempt_num": attempt_num,
        "code_answer": None,
        "text_answer": None,
        "code_success": False,
        "code_attempted": ENABLE_CODE_EXECUTION,
        "has_boxed": False,
        "is_greedy": temperature == 0.0,
        "code_text_agree": False,
        "is_refinement": custom_prompt is not None,
        "temperature": temperature,
        "generated_text": "",
        "guardrail_flags": [],
        "guardrail_reasons": [],
    }

    try:
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        logger.debug(
            f"Attempt {attempt_num}: Input tokenized, {inputs['input_ids'].shape[1]} tokens"
        )

        streamer = TextIteratorStreamer(
            tokenizer, skip_prompt=True, skip_special_tokens=True
        )

        generation_kwargs = dict(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=temperature > 0,
            temperature=temperature if temperature > 0 else 1.0,
            pad_token_id=tokenizer.eos_token_id,
            streamer=streamer,
        )

        # Run generation in a separate thread so we can stream output
        thread = Thread(target=model.generate, kwargs=generation_kwargs)
        thread.start()

        generated_text = ""
        token_count = 0
        for new_text in streamer:
            generated_text += new_text
            token_count += 1
            if token_count % 100 == 0:
                logger.debug(
                    f"Attempt {attempt_num}: Generated {token_count} tokens..."
                )

        thread.join()
        logger.debug(
            f"Attempt {attempt_num}: Generation complete, {token_count} tokens"
        )

        # Store generated text in metadata for trace saving
        metadata["generated_text"] = generated_text

        # Try code execution first if enabled
        code_answer = None
        code_used = ""
        code_turns = 1
        if ENABLE_CODE_EXECUTION:
            if ENABLE_MULTI_TURN_CODE:
                # Multi-turn code execution for transformers backend
                def generate_continuation(cont_prompt: str) -> str:
                    cont_inputs = tokenizer(cont_prompt, return_tensors="pt").to(
                        model.device
                    )
                    cont_output = model.generate(
                        **cont_inputs,
                        max_new_tokens=MAX_NEW_TOKENS // 2,
                        do_sample=temperature > 0,
                        temperature=temperature if temperature > 0 else 1.0,
                        pad_token_id=tokenizer.eos_token_id,
                    )
                    return tokenizer.decode(cont_output[0], skip_special_tokens=True)[
                        len(cont_prompt) :
                    ]

                code_answer, updated_text, code_turns = execute_and_extract_multi_turn(
                    generated_text,
                    generate_continuation,
                    build_code_continuation_prompt,
                    problem_latex,
                )
                # Prefer the updated text (includes tool feedback) for downstream extraction/logging
                if updated_text:
                    generated_text = updated_text
                    metadata["generated_text"] = generated_text
                if code_turns > 1:
                    logger.info(
                        f"Attempt {attempt_num}: Multi-turn code used {code_turns} turns"
                    )
            else:
                # Single-turn code execution
                code_answer = execute_and_extract(generated_text)

            try:
                blocks = extract_code_blocks(generated_text)
                if blocks:
                    code_used = blocks[-1]
            except Exception:
                code_used = ""

        # Extract boxed answer first (more reliable)
        boxed_answer = extract_boxed_answer(generated_text)
        if boxed_answer is not None:
            metadata["has_boxed"] = True

        # Extract answer from text (boxed or last number). Pass problem for modulo-aware extraction.
        text_answer = extract_answer(generated_text, problem_latex)
        metadata["text_answer"] = text_answer

        # Runtime guardrails: reject suspicious code-derived answers unless corroborated.
        if code_answer is not None:
            rejection = should_reject_code_answer(
                problem_text=problem_latex,
                generated_text=generated_text,
                code=code_used,
                code_answer=code_answer,
                boxed_answer=boxed_answer,
                text_answer=text_answer,
            )
            if rejection.flags:
                metadata["guardrail_flags"] = rejection.flags
                metadata["guardrail_reasons"] = rejection.reasons
                logger.info(
                    f"Attempt {attempt_num}: Rejecting code answer {code_answer} due to guardrails: {', '.join(rejection.flags)}"
                )
                code_answer = None
            else:
                metadata["code_answer"] = code_answer
                metadata["code_success"] = True
                metadata["code_turns"] = code_turns
                logger.info(
                    f"Attempt {attempt_num}: Got answer from code execution: {code_answer}"
                )

        # Check if code and text answers agree
        if code_answer is not None and text_answer is not None:
            metadata["code_text_agree"] = code_answer == text_answer
            if metadata["code_text_agree"]:
                logger.debug(
                    f"Attempt {attempt_num}: Code and text answers match: {code_answer}"
                )
            else:
                logger.debug(
                    f"Attempt {attempt_num}: Code={code_answer}, Text={text_answer}, using code"
                )

        # Prefer code answer if available, otherwise use text answer
        final_answer = code_answer if code_answer is not None else text_answer
        return final_answer, metadata

    except Exception as e:
        logger.error(f"Attempt {attempt_num}: Error - {e}")
        return None, metadata


def solve_single_attempt(
    problem_latex: str,
    model,
    tokenizer,
    attempt_num: int = 1,
    use_sampling: bool = True,
    hints: str = "",
    custom_prompt: str | None = None,
    temperature_override: float | None = None,
    problem_type: str = "general",
) -> Tuple[Optional[int], dict]:
    """
    Single solution attempt with optional code execution.
    Automatically selects the right backend.

    Args:
        problem_latex: Problem statement in LaTeX format
        model: The loaded model
        tokenizer: The loaded tokenizer
        attempt_num: Current attempt number (for logging)
        use_sampling: Whether to use temperature sampling
        hints: Optional hints from problem classification
        custom_prompt: Optional custom prompt (e.g., for refinement)
        temperature_override: Optional explicit temperature (overrides scheduling)
        problem_type: Problem classification for few-shot example selection

    Returns:
        Tuple of (integer answer or None, metadata dict)
    """
    if is_remote_backend():
        return _solve_single_attempt_remote(
            problem_latex,
            model,
            tokenizer,
            attempt_num,
            use_sampling,
            hints,
            custom_prompt,
            temperature_override,
            problem_type,
        )
    if is_gguf_backend():
        return _solve_single_attempt_gguf(
            problem_latex,
            model,
            tokenizer,
            attempt_num,
            use_sampling,
            hints,
            custom_prompt,
            temperature_override,
            problem_type,
        )
    else:
        return _solve_single_attempt_transformers(
            problem_latex,
            model,
            tokenizer,
            attempt_num,
            use_sampling,
            hints,
            custom_prompt,
            temperature_override,
            problem_type,
        )


def solve_math_problem(problem_latex: str) -> int:
    """
    Solve a mathematical problem using the LLM with classification, weighted voting,
    iterative refinement, and model caching.

    Args:
        problem_latex: Problem statement in LaTeX format

    Returns:
        Integer answer to the problem
    """
    from src.prompt import build_prompt_refinement, build_prompt_critique_refine

    # Use cached model for efficiency
    model, tokenizer = get_cached_model_and_tokenizer()

    # Classify the problem to get specialized hints
    classification_info = get_classification_info(problem_latex)
    problem_type = classification_info["type"]
    hints = classification_info["hints"]
    difficulty = classification_info["difficulty"]

    logger.info(f"Problem classified as: {problem_type} (difficulty: {difficulty})")
    if hints:
        logger.debug(f"Using hints: {hints[:100]}...")

    # Determine number of attempts based on difficulty
    num_attempts = get_num_attempts_for_difficulty(difficulty)
    logger.info(f"Using {num_attempts} attempts for {difficulty} difficulty problem")

    answers = []
    all_metadata = []

    # Phase 1: Initial attempts with temperature scheduling and early stopping
    for i in range(num_attempts):
        temp = get_temperature_for_attempt(i + 1)
        logger.info(f"Attempt {i + 1}/{num_attempts} (temperature={temp})")

        # Temperature scheduling handles greedy vs sampling automatically
        use_sampling = temp > 0

        answer, metadata = solve_single_attempt(
            problem_latex,
            model,
            tokenizer,
            attempt_num=i + 1,
            use_sampling=use_sampling,
            hints=hints,
            problem_type=problem_type,
        )

        # Store metadata for weighted voting
        all_metadata.append(metadata)

        # Validate and fix each answer before adding to list
        if answer is not None:
            answer = validate_and_fix_answer(
                answer,
                problem_latex,
                fallback=DEFAULT_ANSWER,
                problem_type=problem_type,
                all_attempts=answers,  # Pass previous answers for outlier detection
            )

        answers.append(answer)
        logger.info(
            f"Attempt {i + 1} answer: {answer} (code_success={metadata['code_success']}, has_boxed={metadata['has_boxed']})"
        )

        # Check for early stopping
        should_stop, current_agreement = check_early_stopping(
            answers, all_metadata=all_metadata
        )
        if should_stop:
            logger.info(f"Early stopping: {current_agreement:.0%} agreement reached")
            break

    # Check agreement between attempts
    agreement_info = check_answer_agreement(answers)
    logger.info(
        f"Answer agreement: {agreement_info['agreement']:.0%} ({agreement_info['confidence']} confidence)"
    )
    if agreement_info["unique_answers"] > 1:
        logger.info(f"Answer distribution: {agreement_info['distribution']}")

    # Phase 1b: If agreement is still low, spend extra attempts (dynamic budgeting)
    # before moving into refinement/verification. This helps when the base
    # difficulty estimate is wrong or the problem is unusually tricky.
    try:
        max_total_attempts = (
            max(num_attempts, HARD_PROBLEM_ATTEMPTS)
            if ENABLE_ADAPTIVE_ATTEMPTS
            else num_attempts
        )
        if (
            agreement_info.get("unique_answers", 0) > 1
            and agreement_info.get("agreement", 0.0) < REFINEMENT_THRESHOLD
        ):
            remaining = max(0, max_total_attempts - len(answers))
            extra = min(2, remaining)
            if extra > 0:
                logger.info(
                    f"Low agreement after initial attempts; adding {extra} extra attempt(s) before refinement"
                )
                for _ in range(extra):
                    attempt_num = len(answers) + 1
                    temp = get_temperature_for_attempt(attempt_num)
                    logger.info(f"Extra attempt {attempt_num} (temperature={temp})")
                    answer, metadata = solve_single_attempt(
                        problem_latex,
                        model,
                        tokenizer,
                        attempt_num=attempt_num,
                        use_sampling=temp > 0,
                        hints=hints,
                        problem_type=problem_type,
                    )
                    metadata["is_extension"] = True
                    all_metadata.append(metadata)
                    if answer is not None:
                        answer = validate_and_fix_answer(
                            answer,
                            problem_latex,
                            fallback=DEFAULT_ANSWER,
                            problem_type=problem_type,
                            all_attempts=answers,
                        )
                    answers.append(answer)
                agreement_info = check_answer_agreement(answers)
                logger.info(
                    f"Agreement after extra attempts: {agreement_info['agreement']:.0%} ({agreement_info['confidence']} confidence)"
                )
    except Exception as e:
        logger.debug(f"Dynamic attempt budgeting skipped due to error: {e}")

    # Phase 2: Iterative refinement if agreement is low
    if (
        ENABLE_ITERATIVE_REFINEMENT
        and agreement_info["agreement"] < REFINEMENT_THRESHOLD
        and agreement_info["unique_answers"] > 1
    ):
        logger.info(
            f"Low agreement ({agreement_info['agreement']:.0%}) - initiating iterative refinement"
        )

        def _pick_attempt_text_for_answer(target_answer: int) -> str:
            """Pick the best prior attempt text for a given candidate answer."""
            best_idx = None
            best_score = -1.0
            for idx, (ans, md) in enumerate(zip(answers, all_metadata)):
                if ans is None or ans != target_answer:
                    continue
                score = 0.0
                if md.get("code_success"):
                    score += 3.0
                if md.get("code_text_agree"):
                    score += 1.0
                if md.get("has_boxed"):
                    score += 0.5
                if md.get("is_greedy") or md.get("attempt_num") == 1:
                    score += 0.2
                txt = md.get("generated_text") or ""
                score += min(1.0, len(txt) / 2000.0)
                if score > best_score:
                    best_score = score
                    best_idx = idx
            if best_idx is None:
                return ""
            return all_metadata[best_idx].get("generated_text", "") or ""

        for refine_i in range(MAX_REFINEMENT_ATTEMPTS):
            refine_num = len(answers) + 1
            logger.info(f"Refinement attempt {refine_i + 1}/{MAX_REFINEMENT_ATTEMPTS}")

            # Build refinement prompt with info about disagreement
            valid_answers = [a for a in answers if a is not None]
            # Prefer a critique-then-refine prompt using one concrete prior attempt
            # for the most common candidate answer.
            distribution = agreement_info.get("distribution", {})
            proposed_answer = None
            if distribution:
                try:
                    proposed_answer = max(distribution.items(), key=lambda kv: kv[1])[0]
                except Exception:
                    proposed_answer = None

            proposed_text = ""
            if proposed_answer is not None:
                proposed_text = _pick_attempt_text_for_answer(int(proposed_answer))

            if proposed_answer is not None and proposed_text:
                refinement_prompt = build_prompt_critique_refine(
                    problem_latex,
                    proposed_text,
                    int(proposed_answer),
                    agreement_info["distribution"],
                    hints=hints,
                )
            else:
                refinement_prompt = build_prompt_refinement(
                    problem_latex,
                    valid_answers,
                    agreement_info["distribution"],
                    hints=hints,
                )

            # Run refinement attempt with custom prompt
            answer, metadata = solve_single_attempt(
                problem_latex,
                model,
                tokenizer,
                attempt_num=refine_num,
                use_sampling=True,  # Use sampling for diversity
                hints=hints,
                custom_prompt=refinement_prompt,
            )

            # Mark as refinement attempt and give it bonus weight
            metadata["is_refinement"] = True
            all_metadata.append(metadata)

            if answer is not None:
                answer = validate_and_fix_answer(
                    answer,
                    problem_latex,
                    fallback=DEFAULT_ANSWER,
                    problem_type=problem_type,
                    all_attempts=answers,
                )

            answers.append(answer)
            logger.info(
                f"Refinement {refine_i + 1} answer: {answer} (code_success={metadata['code_success']})"
            )

            # Re-check agreement
            new_agreement_info = check_answer_agreement(answers)
            if new_agreement_info["agreement"] >= REFINEMENT_THRESHOLD:
                logger.info(
                    f"Agreement improved to {new_agreement_info['agreement']:.0%} - stopping refinement"
                )
                agreement_info = new_agreement_info
                break
            agreement_info = new_agreement_info

    # Use weighted voting with metadata for better accuracy
    weighted_answer = weighted_majority_vote(answers, all_metadata)
    simple_answer = majority_vote(answers)

    if weighted_answer != simple_answer:
        logger.info(
            f"Weighted vote ({weighted_answer}) differs from simple majority ({simple_answer})"
        )

    # Prefer weighted vote
    final_answer = weighted_answer

    # Phase 3: Verification pass if confidence is low
    if ENABLE_VERIFICATION:
        # Calculate confidence metrics
        valid_answers = [a for a in answers if a is not None]
        if valid_answers:
            # Check if we should verify based on agreement
            should_verify = (
                agreement_info["agreement"] < VERIFICATION_AGREEMENT_THRESHOLD
            )

            # Also verify if confidence indicator from metadata is low
            # (e.g., no code success, no boxed answers)
            code_successes = sum(1 for m in all_metadata if m.get("code_success"))
            boxed_count = sum(1 for m in all_metadata if m.get("has_boxed"))
            confidence_score = (
                (code_successes + boxed_count) / (2 * len(all_metadata))
                if all_metadata
                else 0
            )

            if confidence_score < VERIFICATION_CONFIDENCE_THRESHOLD:
                should_verify = True
                logger.info(
                    f"Low confidence score ({confidence_score:.2f}) - triggering verification"
                )

            if should_verify:
                logger.info(f"Running verification pass for answer: {final_answer}")

                # Use Chain-of-Thought verification if enabled (more thorough)
                if ENABLE_COT_VERIFICATION:
                    logger.info("Using Chain-of-Thought verification")
                    verification_prompt = build_prompt_cot_verification(
                        problem_latex, final_answer, problem_type=problem_type
                    )
                    verify_temperature = COT_VERIFICATION_TEMPERATURE
                else:
                    verification_prompt = build_prompt_verification(
                        problem_latex, final_answer, hints=hints
                    )
                    verify_temperature = 0.3

                # Run verification with low temperature for more deterministic check
                verified_answer, verify_metadata = solve_single_attempt(
                    problem_latex,
                    model,
                    tokenizer,
                    attempt_num=len(answers) + 1,
                    use_sampling=True,
                    hints=hints,
                    custom_prompt=verification_prompt,
                    temperature_override=verify_temperature,
                    problem_type=problem_type,
                )

                verify_metadata["is_verification"] = True

                if verified_answer is not None:
                    verified_answer = validate_and_fix_answer(
                        verified_answer, problem_latex, fallback=final_answer
                    )

                    if verified_answer == final_answer:
                        if verify_metadata.get("code_success") or verify_metadata.get(
                            "has_boxed"
                        ):
                            logger.info(
                                f"Verification CONFIRMED answer: {final_answer}"
                            )
                        else:
                            logger.info(
                                f"Verification matched {final_answer} but had low confidence (no code/boxed); treating as inconclusive"
                            )
                    else:
                        # Verification suggests different answer - decide whether to trust it
                        # Only change if verification had high confidence indicators
                        if verify_metadata.get("code_success") or verify_metadata.get(
                            "has_boxed"
                        ):
                            logger.info(
                                f"Verification CHANGED answer: {final_answer} -> {verified_answer}"
                            )
                            final_answer = verified_answer
                        else:
                            logger.info(
                                f"Verification suggested {verified_answer} but keeping original {final_answer} (low verification confidence)"
                            )
                else:
                    logger.info(
                        f"Verification returned no answer, keeping: {final_answer}"
                    )
            else:
                logger.debug(
                    f"High confidence ({confidence_score:.2f}) - skipping verification"
                )

    # Phase 4: Arbiter pass if we still have disagreement after refinement/verification
    # This is a single extra attempt whose job is to pick among candidate answers.
    try:
        post_info = check_answer_agreement(answers)
        if post_info.get("unique_answers", 0) > 1:
            # Trigger arbiter when weighted vote margin is small or overall agreement is low.
            # We approximate margin by recomputing top-2 weighted scores.
            from collections import defaultdict

            scores = defaultdict(float)
            for ans, md in zip(answers, all_metadata):
                if ans is None:
                    continue
                # Mirror voting weight logic but keep per-answer totals here.
                w = 1.0
                if md.get("code_success"):
                    w += 0.5
                if md.get("code_text_agree"):
                    w += 0.3
                if md.get("is_greedy") or md.get("attempt_num") == 1:
                    w += 0.2
                if md.get("has_boxed"):
                    w += 0.2
                if md.get("is_verification"):
                    w += 0.4
                if md.get("is_refinement"):
                    w += 0.1
                temp = md.get("temperature", 1.0)
                if temp is not None and temp <= 0.3:
                    w += 0.1
                scores[ans] += w

            sorted_scores = sorted(scores.items(), key=lambda x: -x[1])
            margin = (
                (sorted_scores[0][1] - sorted_scores[1][1])
                if len(sorted_scores) >= 2
                else 999.0
            )
            should_arbitrate = post_info.get("agreement", 0.0) < 0.6 or margin < 0.5

            if should_arbitrate:
                candidates = [
                    int(a) for a in post_info["distribution"].keys() if a is not None
                ]
                if candidates:
                    logger.info(
                        f"Arbiter triggered: agreement={post_info.get('agreement', 0.0):.0%}, margin={margin:.2f}"
                    )
                    arb_prompt = build_prompt_self_consistency_check(
                        problem_latex, candidates, post_info["distribution"]
                    )
                    arb_answer, arb_md = solve_single_attempt(
                        problem_latex,
                        model,
                        tokenizer,
                        attempt_num=len(answers) + 1,
                        use_sampling=True,
                        hints=hints,
                        custom_prompt=arb_prompt,
                        temperature_override=0.2,
                        problem_type=problem_type,
                    )
                    arb_md["is_arbiter"] = True
                    if arb_answer is not None:
                        arb_answer = validate_and_fix_answer(
                            arb_answer, problem_latex, fallback=final_answer
                        )
                        answers.append(arb_answer)
                        # Give arbiter a strong weight comparable to verification.
                        arb_md["is_verification"] = True
                        all_metadata.append(arb_md)
                        final_answer = weighted_majority_vote(answers, all_metadata)
                        logger.info(f"Arbiter updated final answer to: {final_answer}")
    except Exception as e:
        logger.debug(f"Arbiter pass skipped due to error: {e}")

    # Final validation on the chosen answer
    final_answer = validate_and_fix_answer(
        final_answer, problem_latex, fallback=DEFAULT_ANSWER
    )

    logger.info(f"Final answer (validated): {final_answer}")

    return final_answer


def solve_math_problem_with_traces(problem_latex: str) -> tuple[int, list[dict]]:
    """
    Solve a mathematical problem and return the answer along with all thinking traces.

    This function is similar to solve_math_problem but also returns metadata including
    the generated text (thinking traces) for each attempt.

    Args:
        problem_latex: Problem statement in LaTeX format

    Returns:
        Tuple of (integer answer, list of metadata dicts with traces)
    """
    from src.prompt import build_prompt_refinement, build_prompt_critique_refine

    # Use cached model for efficiency
    model, tokenizer = get_cached_model_and_tokenizer()

    # Classify the problem to get specialized hints
    classification_info = get_classification_info(problem_latex)
    problem_type = classification_info["type"]
    hints = classification_info["hints"]
    difficulty = classification_info["difficulty"]

    logger.info(f"Problem classified as: {problem_type} (difficulty: {difficulty})")
    if hints:
        logger.debug(f"Using hints: {hints[:100]}...")

    # Determine number of attempts based on difficulty
    num_attempts = get_num_attempts_for_difficulty(difficulty)
    logger.info(f"Using {num_attempts} attempts for {difficulty} difficulty problem")

    answers = []
    all_metadata = []

    # Phase 1: Initial attempts with temperature scheduling and early stopping
    for i in range(num_attempts):
        temp = get_temperature_for_attempt(i + 1)
        logger.info(f"Attempt {i + 1}/{num_attempts} (temperature={temp})")

        # Temperature scheduling handles greedy vs sampling automatically
        use_sampling = temp > 0

        answer, metadata = solve_single_attempt(
            problem_latex,
            model,
            tokenizer,
            attempt_num=i + 1,
            use_sampling=use_sampling,
            hints=hints,
            problem_type=problem_type,
        )

        # Store metadata for weighted voting
        all_metadata.append(metadata)

        # Validate and fix each answer before adding to list
        if answer is not None:
            answer = validate_and_fix_answer(
                answer,
                problem_latex,
                fallback=DEFAULT_ANSWER,
                problem_type=problem_type,
                all_attempts=answers,  # Pass previous answers for outlier detection
            )

        answers.append(answer)
        logger.info(
            f"Attempt {i + 1} answer: {answer} (code_success={metadata['code_success']}, has_boxed={metadata['has_boxed']})"
        )

        # Check for early stopping
        should_stop, current_agreement = check_early_stopping(answers)
        if should_stop:
            logger.info(f"Early stopping: {current_agreement:.0%} agreement reached")
            break

    # Check agreement between attempts
    agreement_info = check_answer_agreement(answers)
    logger.info(
        f"Answer agreement: {agreement_info['agreement']:.0%} ({agreement_info['confidence']} confidence)"
    )
    if agreement_info["unique_answers"] > 1:
        logger.info(f"Answer distribution: {agreement_info['distribution']}")

    # Phase 2: Iterative refinement if agreement is low
    if (
        ENABLE_ITERATIVE_REFINEMENT
        and agreement_info["agreement"] < REFINEMENT_THRESHOLD
        and agreement_info["unique_answers"] > 1
    ):
        logger.info(
            f"Low agreement ({agreement_info['agreement']:.0%}) - initiating iterative refinement"
        )

        def _pick_attempt_text_for_answer(target_answer: int) -> str:
            best_idx = None
            best_score = -1.0
            for idx, (ans, md) in enumerate(zip(answers, all_metadata)):
                if ans is None or ans != target_answer:
                    continue
                score = 0.0
                if md.get("code_success"):
                    score += 3.0
                if md.get("code_text_agree"):
                    score += 1.0
                if md.get("has_boxed"):
                    score += 0.5
                if md.get("is_greedy") or md.get("attempt_num") == 1:
                    score += 0.2
                txt = md.get("generated_text") or ""
                score += min(1.0, len(txt) / 2000.0)
                if score > best_score:
                    best_score = score
                    best_idx = idx
            if best_idx is None:
                return ""
            return all_metadata[best_idx].get("generated_text", "") or ""

        for refine_i in range(MAX_REFINEMENT_ATTEMPTS):
            refine_num = len(answers) + 1
            logger.info(f"Refinement attempt {refine_i + 1}/{MAX_REFINEMENT_ATTEMPTS}")

            # Build refinement prompt with info about disagreement
            valid_answers = [a for a in answers if a is not None]
            distribution = agreement_info.get("distribution", {})
            proposed_answer = None
            if distribution:
                try:
                    proposed_answer = max(distribution.items(), key=lambda kv: kv[1])[0]
                except Exception:
                    proposed_answer = None

            proposed_text = ""
            if proposed_answer is not None:
                proposed_text = _pick_attempt_text_for_answer(int(proposed_answer))

            if proposed_answer is not None and proposed_text:
                refinement_prompt = build_prompt_critique_refine(
                    problem_latex,
                    proposed_text,
                    int(proposed_answer),
                    agreement_info["distribution"],
                    hints=hints,
                )
            else:
                refinement_prompt = build_prompt_refinement(
                    problem_latex,
                    valid_answers,
                    agreement_info["distribution"],
                    hints=hints,
                )

            # Run refinement attempt with custom prompt
            answer, metadata = solve_single_attempt(
                problem_latex,
                model,
                tokenizer,
                attempt_num=refine_num,
                use_sampling=True,  # Use sampling for diversity
                hints=hints,
                custom_prompt=refinement_prompt,
            )

            # Mark as refinement attempt and give it bonus weight
            metadata["is_refinement"] = True
            all_metadata.append(metadata)

            if answer is not None:
                answer = validate_and_fix_answer(
                    answer,
                    problem_latex,
                    fallback=DEFAULT_ANSWER,
                    problem_type=problem_type,
                    all_attempts=answers,
                )

            answers.append(answer)
            logger.info(
                f"Refinement {refine_i + 1} answer: {answer} (code_success={metadata['code_success']})"
            )

            # Re-check agreement
            new_agreement_info = check_answer_agreement(answers)
            if new_agreement_info["agreement"] >= REFINEMENT_THRESHOLD:
                logger.info(
                    f"Agreement improved to {new_agreement_info['agreement']:.0%} - stopping refinement"
                )
                agreement_info = new_agreement_info
                break
            agreement_info = new_agreement_info

    # Use weighted voting with metadata for better accuracy
    weighted_answer = weighted_majority_vote(answers, all_metadata)
    simple_answer = majority_vote(answers)

    if weighted_answer != simple_answer:
        logger.info(
            f"Weighted vote ({weighted_answer}) differs from simple majority ({simple_answer})"
        )

    # Prefer weighted vote
    final_answer = weighted_answer

    # Phase 3: Verification pass if confidence is low
    if ENABLE_VERIFICATION:
        # Calculate confidence metrics
        valid_answers = [a for a in answers if a is not None]
        if valid_answers:
            # Check if we should verify based on agreement
            should_verify = (
                agreement_info["agreement"] < VERIFICATION_AGREEMENT_THRESHOLD
            )

            # Also verify if confidence indicator from metadata is low
            # (e.g., no code success, no boxed answers)
            code_successes = sum(1 for m in all_metadata if m.get("code_success"))
            boxed_count = sum(1 for m in all_metadata if m.get("has_boxed"))
            confidence_score = (
                (code_successes + boxed_count) / (2 * len(all_metadata))
                if all_metadata
                else 0
            )

            if confidence_score < VERIFICATION_CONFIDENCE_THRESHOLD:
                should_verify = True
                logger.info(
                    f"Low confidence score ({confidence_score:.2f}) - triggering verification"
                )

            if should_verify:
                logger.info(f"Running verification pass for answer: {final_answer}")

                # Use Chain-of-Thought verification if enabled (more thorough)
                if ENABLE_COT_VERIFICATION:
                    logger.info("Using Chain-of-Thought verification")
                    verification_prompt = build_prompt_cot_verification(
                        problem_latex, final_answer, problem_type=problem_type
                    )
                    verify_temperature = COT_VERIFICATION_TEMPERATURE
                else:
                    verification_prompt = build_prompt_verification(
                        problem_latex, final_answer, hints=hints
                    )
                    verify_temperature = 0.3

                # Run verification with low temperature for more deterministic check
                verified_answer, verify_metadata = solve_single_attempt(
                    problem_latex,
                    model,
                    tokenizer,
                    attempt_num=len(answers) + 1,
                    use_sampling=True,
                    hints=hints,
                    custom_prompt=verification_prompt,
                    temperature_override=verify_temperature,
                    problem_type=problem_type,
                )

                verify_metadata["is_verification"] = True
                all_metadata.append(verify_metadata)

                if verified_answer is not None:
                    verified_answer = validate_and_fix_answer(
                        verified_answer, problem_latex, fallback=final_answer
                    )

                    if verified_answer == final_answer:
                        logger.info(f"Verification CONFIRMED answer: {final_answer}")
                    else:
                        # Verification suggests different answer - decide whether to trust it
                        # Only change if verification had high confidence indicators
                        if verify_metadata.get("code_success") or verify_metadata.get(
                            "has_boxed"
                        ):
                            logger.info(
                                f"Verification CHANGED answer: {final_answer} -> {verified_answer}"
                            )
                            final_answer = verified_answer
                        else:
                            logger.info(
                                f"Verification suggested {verified_answer} but keeping original {final_answer} (low verification confidence)"
                            )
                else:
                    logger.info(
                        f"Verification returned no answer, keeping: {final_answer}"
                    )
            else:
                logger.debug(
                    f"High confidence ({confidence_score:.2f}) - skipping verification"
                )

    # Final validation on the chosen answer
    final_answer = validate_and_fix_answer(
        final_answer, problem_latex, fallback=DEFAULT_ANSWER
    )

    logger.info(f"Final answer (validated): {final_answer}")

    return final_answer, all_metadata
