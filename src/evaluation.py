"""
Testing and evaluation utilities for AIMO Competition Solution.
"""

from src.data import split_train_validation
from src.solver import solve_math_problem
from src.logger import get_logger

logger = get_logger(__name__)


def test_locally(num_samples: int = 5, val_size: float = 0.2) -> None:
    """
    Test solution locally without sending to Kaggle.
    
    Args:
        num_samples: Number of validation problems to test
        val_size: Validation split size (default: 0.2)
    """
    logger.info("Starting local test mode")
    
    # Load and split data
    train_df, val_df = split_train_validation("reference.csv", val_size=val_size)
    
    # Test on sample of validation set
    test_set = val_df.head(num_samples)
    
    correct = 0
    total = len(test_set)
    
    logger.info(f"Testing on {total} problems...")
    
    for idx, (_, row) in enumerate(test_set.iterrows()):
        problem_id = row["id"]
        problem_text = row["problem"]
        expected_answer = int(row["answer"])
        
        logger.info(f"Test {idx + 1}/{total}: Problem {problem_id}")
        
        predicted_answer = solve_math_problem(problem_text)
        
        is_correct = predicted_answer == expected_answer
        correct += is_correct
        
        status = "✓ CORRECT" if is_correct else "✗ WRONG"
        logger.info(
            f"  {status} | Expected: {expected_answer}, Got: {predicted_answer}"
        )
    
    accuracy = (correct / total) * 100
    logger.info(f"\n{'='*60}")
    logger.info(f"Local Test Results: {correct}/{total} correct ({accuracy:.1f}%)")
    logger.info(f"{'='*60}\n")
