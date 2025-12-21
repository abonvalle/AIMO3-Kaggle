"""
Code execution utilities for AIMO Competition Solution.
Implements safe Python/SymPy code execution for Tool-Integrated Reasoning.
Includes enhanced retry logic with automatic error fixing.
"""

import re
import subprocess
import tempfile
import os
from typing import Optional, Tuple

from src.config import CODE_TIMEOUT, CODE_MAX_RETRIES, ENABLE_CODE_RETRY, ENABLE_MULTI_TURN_CODE, MAX_CODE_TURNS
from src.logger import get_logger

logger = get_logger(__name__)

# Safe imports to prepend to executed code
SAFE_IMPORTS = """
import math
import itertools
import functools
import operator
import random
from fractions import Fraction
from decimal import Decimal
from collections import Counter, defaultdict, deque

try:
    from sympy import *
    from sympy.ntheory import *
    from sympy.combinatorics import *
    from sympy.functions.combinatorial.numbers import *
except ImportError:
    pass

try:
    import numpy as np
except ImportError:
    pass

try:
    import networkx as nx
except ImportError:
    pass
"""

# Common code fixes for automatic retry
CODE_FIXES = [
    # Fix missing print statement
    {
        "pattern": r"^([a-zA-Z_][a-zA-Z0-9_]*)\s*$",
        "check": lambda code, output: "result" in code.lower() or "answer" in code.lower(),
        "fix": lambda code: code + "\nprint(result if 'result' in dir() else answer if 'answer' in dir() else 'No result')"
    },
    # Encourage exact rational arithmetic (avoid changing semantics via //)
    # If the code uses simple rational literals like 1/2, wrap them with Fraction.
    {
        "pattern": r"(?<!/)\b(\d+)\s*/\s*(\d+)\b(?!/)",
        "check": lambda code, output: "/" in code and "Fraction" not in code and "Rational" not in code,
        "fix": lambda code: "from fractions import Fraction\n" + re.sub(
            r"(?<!/)\b(\d+)\s*/\s*(\d+)\b(?!/)",
            r"Fraction(\1, \2)",
            code,
        )
    },
    # Fix SymPy simplify issues
    {
        "pattern": r"simplify\(",
        "check": lambda code, output: "simplify" in code and "sympify" not in code,
        "fix": lambda code: "from sympy import simplify, sympify\n" + code.replace("simplify(", "simplify(sympify(").replace("))", "))")
    },
]


def try_fix_code(code: str, error: str) -> Optional[str]:
    """
    Attempt to fix common code errors.
    
    Args:
        code: Original code that failed
        error: Error message from execution
        
    Returns:
        Fixed code or None if no fix available
    """
    fixed_code = code
    
    # Fix 1: Missing variable definition
    if "NameError" in error:
        match = re.search(r"name '(\w+)' is not defined", error)
        if match:
            var_name = match.group(1)
            # Try to find if it's a common math function
            if var_name in ["sqrt", "sin", "cos", "tan", "log", "exp", "pi", "e"]:
                fixed_code = f"from math import {var_name}\n" + fixed_code
                logger.debug(f"Fixed: Added import for {var_name}")
                return fixed_code
            # Check if it's a SymPy symbol
            if var_name in ["x", "y", "z", "n", "k", "m", "a", "b", "c"]:
                fixed_code = f"from sympy import Symbol\n{var_name} = Symbol('{var_name}')\n" + fixed_code
                logger.debug(f"Fixed: Added Symbol definition for {var_name}")
                return fixed_code
    
    # Fix 2: Division by zero or modulo issues
    if "ZeroDivisionError" in error:
        # Can't easily fix this, but log it
        logger.debug("ZeroDivisionError detected - cannot auto-fix")
        return None
    
    # Fix 3: Type errors with print
    if "TypeError" in error and "print" in code:
        # Ensure print converts to int if needed
        fixed_code = re.sub(
            r'print\(([^)]+)\)',
            r'print(int(\1) if isinstance(\1, (float, int)) else \1)',
            fixed_code
        )
        logger.debug("Fixed: Added int conversion in print")
        return fixed_code
    
    # Fix 4: SymPy evaluation issues
    if "sympify" in error or "could not parse" in error.lower():
        # Wrap expressions in sympify
        fixed_code = re.sub(
            r'(\w+)\s*=\s*([^=\n]+)$',
            r'\1 = sympify("\2")',
            fixed_code,
            flags=re.MULTILINE
        )
        logger.debug("Fixed: Added sympify wrapping")
        return fixed_code
    
    # Fix 5: Missing print for result
    if not any(kw in code for kw in ['print(', 'print (']):
        # Find the last assignment and print it
        lines = fixed_code.strip().split('\n')
        last_line = lines[-1].strip()
        if '=' in last_line and not last_line.startswith('if') and not last_line.startswith('for'):
            var = last_line.split('=')[0].strip()
            fixed_code = fixed_code + f"\nprint({var})"
            logger.debug(f"Fixed: Added print statement for {var}")
            return fixed_code
    
    # Fix 6: Indentation errors
    if "IndentationError" in error or "unexpected indent" in error.lower():
        # Try to fix indentation by removing leading spaces
        lines = fixed_code.split('\n')
        fixed_lines = [line.lstrip() if not line.strip().startswith(('def ', 'class ', 'if ', 'for ', 'while ', 'try:', 'except', 'with ')) else line for line in lines]
        fixed_code = '\n'.join(fixed_lines)
        logger.debug("Fixed: Attempted to fix indentation")
        return fixed_code
    
    return None


def extract_code_blocks(text: str) -> list[str]:
    """
    Extract Python code blocks from model output.
    
    Args:
        text: Model output text containing code blocks
        
    Returns:
        List of extracted code strings
    """
    # Match ```python ... ``` blocks
    pattern = r'```python\n(.*?)```'
    blocks = re.findall(pattern, text, re.DOTALL)
    
    # Also match ```py ... ``` blocks
    pattern_py = r'```py\n(.*?)```'
    blocks.extend(re.findall(pattern_py, text, re.DOTALL))
    
    # Also match generic ``` ... ``` that looks like Python
    pattern_generic = r'```\n(.*?)```'
    for block in re.findall(pattern_generic, text, re.DOTALL):
        # Check if it looks like Python code
        if any(kw in block for kw in ['import ', 'def ', 'print(', 'for ', 'while ', '=']):
            blocks.append(block)
    
    return blocks


def execute_code(code: str, timeout: Optional[int] = None) -> Tuple[bool, str]:
    """
    Safely execute Python code and return output.
    
    Args:
        code: Python code to execute
        timeout: Execution timeout in seconds (uses config default if None)
        
    Returns:
        Tuple of (success: bool, output: str)
    """
    if timeout is None:
        timeout = CODE_TIMEOUT
    
    try:
        # Create temporary file with safe imports + code
        with tempfile.NamedTemporaryFile(
            mode='w',
            suffix='.py',
            delete=False,
            encoding='utf-8'
        ) as f:
            full_code = SAFE_IMPORTS + "\n" + code
            f.write(full_code)
            temp_path = f.name
        
        try:
            # Execute the code
            result = subprocess.run(
                ['python', temp_path],
                capture_output=True,
                text=True,
                timeout=timeout,
                env={**os.environ, 'PYTHONIOENCODING': 'utf-8'}
            )
            
            if result.returncode == 0:
                output = result.stdout.strip()
                logger.debug(f"Code executed successfully: {output[:200]}...")
                return True, output
            else:
                error = result.stderr.strip()
                logger.debug(f"Code execution error: {error[:200]}...")
                return False, f"Error: {error}"
                
        finally:
            # Clean up temp file
            os.unlink(temp_path)
            
    except subprocess.TimeoutExpired:
        logger.warning(f"Code execution timed out after {timeout}s")
        return False, "Error: Code execution timed out"
    except Exception as e:
        logger.error(f"Code execution failed: {e}")
        return False, f"Error: {str(e)}"


def execute_code_with_retry(
    code: str,
    timeout: Optional[int] = None,
    max_retries: int = None
) -> Tuple[bool, str, int]:
    """
    Execute code with automatic retry and error fixing.
    
    Args:
        code: Python code to execute
        timeout: Execution timeout in seconds
        max_retries: Maximum retry attempts (uses config default if None)
        
    Returns:
        Tuple of (success: bool, output: str, attempts: int)
    """
    if max_retries is None:
        max_retries = CODE_MAX_RETRIES if ENABLE_CODE_RETRY else 0
    
    current_code = code
    attempts = 0
    last_error = ""
    
    for attempt in range(max_retries + 1):
        attempts = attempt + 1
        success, output = execute_code(current_code, timeout)
        
        if success:
            if attempt > 0:
                logger.info(f"Code succeeded after {attempt} fix(es)")
            return True, output, attempts
        
        # Extract error message
        last_error = output
        
        # Try to fix the code if we have retries left
        if attempt < max_retries and ENABLE_CODE_RETRY:
            fixed_code = try_fix_code(current_code, last_error)
            if fixed_code and fixed_code != current_code:
                logger.debug(f"Retry {attempt + 1}: Attempting fix for error")
                current_code = fixed_code
            else:
                logger.debug(f"Retry {attempt + 1}: No fix available for error")
                break
        else:
            break
    
    return False, last_error, attempts


def extract_answer_from_code_output(output: str) -> Optional[int]:
    """
    Extract an integer answer from code execution output.
    
    Args:
        output: stdout from code execution
        
    Returns:
        Integer answer if found, None otherwise
    """
    if not output:
        return None
    
    # Look for the last line that contains a number
    lines = output.strip().split('\n')
    
    for line in reversed(lines):
        line = line.strip()
        
        # Try to parse as integer directly
        try:
            return int(line)
        except ValueError:
            pass
        
        # Try to find integer in the line
        numbers = re.findall(r'(-?\d+)', line)
        if numbers:
            return int(numbers[-1])
    
    return None


def execute_and_extract(text: str) -> Optional[int]:
    """
    Extract code blocks from text, execute them with retry, and return the answer.
    
    Args:
        text: Model output containing code blocks
        
    Returns:
        Integer answer from code execution, or None if failed
    """
    code_blocks = extract_code_blocks(text)
    
    if not code_blocks:
        logger.debug("No code blocks found in output")
        return None
    
    logger.info(f"Found {len(code_blocks)} code block(s), executing with retry...")
    
    total_attempts = 0
    
    # Execute each code block and try to get an answer
    for i, code in enumerate(code_blocks):
        logger.debug(f"Executing code block {i + 1}/{len(code_blocks)}")
        
        # Use enhanced retry logic
        success, output, attempts = execute_code_with_retry(code)
        total_attempts += attempts
        
        if success and output:
            answer = extract_answer_from_code_output(output)
            if answer is not None:
                if attempts > 1:
                    logger.info(f"Code execution returned answer: {answer} (after {attempts} attempt(s))")
                else:
                    logger.info(f"Code execution returned answer: {answer}")
                return answer
    
    if total_attempts > len(code_blocks):
        logger.debug(f"No valid answer from code execution (tried {total_attempts} attempts across {len(code_blocks)} blocks)")
    else:
        logger.debug("No valid answer from code execution")
    return None


def execute_and_extract_multi_turn(
    initial_text: str,
    generate_fn: callable,
    build_continuation_prompt_fn: callable,
    problem_latex: str = "",
) -> Tuple[Optional[int], str, int]:
    """
    Execute code with multi-turn feedback - allows model to see output and iterate.
    
    This is the enhanced version that enables the model to see code execution 
    results and refine its approach if needed.
    
    Args:
        initial_text: Initial model output containing code blocks
        generate_fn: Function to generate more text, signature: (prompt) -> text
        build_continuation_prompt_fn: Function to build continuation prompt,
                                       signature: (problem, code, output, error) -> prompt
        problem_latex: Original problem for context
        
    Returns:
        Tuple of (answer, final_text, num_turns)
    """
    if not ENABLE_MULTI_TURN_CODE:
        # Fall back to single-turn execution
        answer = execute_and_extract(initial_text)
        return answer, initial_text, 1
    
    current_text = initial_text
    all_text = initial_text  # Accumulate all generated text
    
    for turn in range(MAX_CODE_TURNS):
        code_blocks = extract_code_blocks(current_text)
        
        if not code_blocks:
            logger.debug(f"Turn {turn + 1}: No code blocks found")
            if turn == 0:
                return None, all_text, turn + 1
            break
        
        # Try executing the last code block (most recent attempt)
        code = code_blocks[-1]
        logger.debug(f"Turn {turn + 1}: Executing code block")
        
        success, output, attempts = execute_code_with_retry(code)
        
        if success and output:
            answer = extract_answer_from_code_output(output)
            if answer is not None:
                logger.info(f"Multi-turn code execution: Got answer {answer} on turn {turn + 1}")
                return answer, all_text, turn + 1
            else:
                # Output but no extractable answer - let model try again
                logger.debug(f"Turn {turn + 1}: Code ran but no integer answer in output: {output[:100]}")
                
                if turn < MAX_CODE_TURNS - 1:
                    # Ask model to interpret or fix
                    continuation_prompt = build_continuation_prompt_fn(
                        problem_latex,
                        code,
                        output,
                        None  # No error
                    )
                    current_text = generate_fn(continuation_prompt)
                    all_text += "\n\n" + current_text
        else:
            # Code failed - give model the error to fix
            error_msg = output  # output contains error when success=False
            logger.debug(f"Turn {turn + 1}: Code failed: {error_msg[:100]}")
            
            if turn < MAX_CODE_TURNS - 1:
                # Ask model to fix the error
                continuation_prompt = build_continuation_prompt_fn(
                    problem_latex,
                    code,
                    None,
                    error_msg
                )
                current_text = generate_fn(continuation_prompt)
                all_text += "\n\n" + current_text
    
    # Exhausted turns, try to extract any answer from accumulated text
    logger.debug(f"Multi-turn exhausted after {MAX_CODE_TURNS} turns, trying final extraction")
    final_answer = execute_and_extract(all_text)
    return final_answer, all_text, MAX_CODE_TURNS


def build_code_continuation_prompt(
    problem_latex: str,
    code: str,
    output: Optional[str],
    error: Optional[str]
) -> str:
    """
    Build a prompt to continue code execution after seeing output/error.
    
    Args:
        problem_latex: Original problem
        code: Code that was executed
        output: stdout from execution (if successful)
        error: Error message (if failed)
        
    Returns:
        Prompt for model to continue
    """
    if error:
        return f"""The following code produced an error:

```python
{code}
```

Error:
{error}

Please fix the code and try again. Make sure to print the final integer answer.

Prefer exact arithmetic: use Fraction from fractions or SymPy Rational, not floating point.

```python"""
    elif output:
        return f"""The code executed and produced this output:
{output}

This doesn't seem to be a clear integer answer. Please analyze this output and either:
1. Extract the final answer and print just the integer, or
2. Write corrected code that computes and prints the final integer answer.

Prefer exact arithmetic: use Fraction from fractions or SymPy Rational, not floating point.

The answer should be a non-negative integer.

```python"""
    else:
        return """The code executed but produced no output. Please fix the code to print the final integer answer.

    Prefer exact arithmetic: use Fraction from fractions or SymPy Rational, not floating point.

```python"""
