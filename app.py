"""
AIMO Competition Solution
Main entry point for Kaggle submission.
"""

from src.solver import solve_math_problem
from src.evaluation import test_locally
from src.logger import get_logger

logger = get_logger(__name__)


def main():
    """Main entry point for AIMO competition submission."""
    from kaggle_evaluation.aimo_3_gateway import AIMOService
    
    logger.info("Starting AIMO solution")
    service = AIMOService()

    answers = []
    for idx, problem in enumerate(service):
        problem_id = problem["id"]
        text = problem["text"]
        
        logger.info(f"Solving problem {idx + 1}: {problem_id}")
        ans = solve_math_problem(text)
        
        answers.append({"id": problem_id, "answer": ans})
        service.write_answer(problem, ans)
        
        logger.info(f"Problem {problem_id} -> Answer: {ans}")

    service.finish()
    logger.info(f"Submission complete. Solved {len(answers)} problems.")


if __name__ == "__main__":
    # Use test_locally() for development
    # Use main() for Kaggle submission
    test_locally(num_samples=5, export_training_data=True, save_traces=True, traces_dir="logs")
