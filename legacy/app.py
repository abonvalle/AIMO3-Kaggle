"""
AIMO Competition Solution
Main entry point for Kaggle submission.
"""

import os

from src.solver import solve_math_problem
from src.evaluation import test_locally
from src.logger import get_logger

logger = get_logger(__name__)


def main():
    """Main entry point for AIMO competition submission.

    This competition uses Kaggle's evaluation gateway. Your code must start an
    inference server exposing a `predict` endpoint; Kaggle's gateway calls it.
    """

    import polars as pl
    from kaggle_evaluation.aimo_3_inference_server import AIMO3InferenceServer

    def predict(id: pl.Series, text: pl.Series) -> pl.DataFrame:  # noqa: A002
        answers: list[str] = []
        # Gateway provides 1-row batches by default, but keep this vectorized.
        for problem_id, problem_text in zip(id.to_list(), text.to_list()):
            logger.info(f"Solving problem: {problem_id}")
            ans = solve_math_problem(problem_text)
            answers.append(str(ans))
            logger.info(f"Problem {problem_id} -> Answer: {ans}")

        # Return a named dataframe so the gateway can write `submission.parquet`.
        return pl.DataFrame({"answer": answers})

    inference_server = AIMO3InferenceServer(predict)

    if os.getenv("KAGGLE_IS_COMPETITION_RERUN") is not None:
        logger.info("Starting Kaggle inference server (competition rerun)")
        inference_server.serve()
    else:
        # Local smoke test that exercises the gateway-server loop.
        test_path = os.getenv("AIMO_TEST_PATH", "test.csv")
        logger.info(f"Running local gateway against {test_path}")
        inference_server.run_local_gateway((test_path,))


if __name__ == "__main__":
    # Use test_locally() for development
    # Use main() for Kaggle submission
    # main()
    test_locally(
        num_samples=5, export_training_data=True, save_traces=True, traces_dir="logs"
    )
