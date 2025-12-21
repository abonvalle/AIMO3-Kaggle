"""Reference-data retrieval utilities.

This module retrieves similar problems from `reference.csv` to provide
example context in prompts.

Design goals:
- No heavy dependencies beyond scikit-learn (already in requirements).
- Cached index in-memory for speed.
- Robust to small datasets and missing columns.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import pandas as pd

from src.logger import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class RetrievedExample:
    problem_id: str
    problem: str
    answer: Optional[int]
    score: float


_tfidf_vectorizer = None
_tfidf_matrix = None
_reference_df: Optional[pd.DataFrame] = None
_reference_path: Optional[str] = None


def _load_reference_df(reference_csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(reference_csv_path)
    # Normalize column names
    df.columns = [c.strip().lower() for c in df.columns]
    if "problem" not in df.columns:
        raise ValueError("reference.csv must contain a 'problem' column")
    if "id" not in df.columns:
        # allow missing id; synthesize one
        df["id"] = [str(i) for i in range(len(df))]
    # 'answer' may be absent in some setups
    if "answer" not in df.columns:
        df["answer"] = None
    # Ensure string type
    df["problem"] = df["problem"].astype(str)
    df["id"] = df["id"].astype(str)
    return df


def _ensure_tfidf_index(reference_csv_path: str) -> None:
    global _tfidf_vectorizer, _tfidf_matrix, _reference_df, _reference_path

    if _reference_df is not None and _reference_path == reference_csv_path and _tfidf_matrix is not None:
        return

    logger.info(f"Building TF-IDF retrieval index from {reference_csv_path}")
    df = _load_reference_df(reference_csv_path)

    from sklearn.feature_extraction.text import TfidfVectorizer

    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),
        max_features=50000,
        min_df=1,
    )
    matrix = vectorizer.fit_transform(df["problem"].tolist())

    _reference_df = df
    _reference_path = reference_csv_path
    _tfidf_vectorizer = vectorizer
    _tfidf_matrix = matrix


def retrieve_similar_problems(
    query_problem: str,
    k: int = 3,
    reference_csv_path: str = "reference.csv",
    exclude_exact_match: bool = True,
) -> list[RetrievedExample]:
    """Retrieve top-k similar problems from the reference set.

    Uses cosine similarity in TF-IDF space.
    """
    if not query_problem or not query_problem.strip():
        return []

    _ensure_tfidf_index(reference_csv_path)
    assert _reference_df is not None
    assert _tfidf_vectorizer is not None
    assert _tfidf_matrix is not None

    query_vec = _tfidf_vectorizer.transform([query_problem])

    # cosine similarity because tf-idf vectors are L2-normalized by default
    # sim = (A * B^T)
    sims = (_tfidf_matrix @ query_vec.T).toarray().ravel()

    # Rank high-to-low
    ranked_idx = sims.argsort()[::-1]

    examples: list[RetrievedExample] = []
    query_norm = " ".join(query_problem.split())

    for idx in ranked_idx:
        row = _reference_df.iloc[int(idx)]
        prob_text = str(row.get("problem", ""))
        if exclude_exact_match:
            if " ".join(prob_text.split()) == query_norm:
                continue

        try:
            ans_val = row.get("answer")
            ans_int = None if pd.isna(ans_val) else int(ans_val)
        except Exception:
            ans_int = None

        examples.append(
            RetrievedExample(
                problem_id=str(row.get("id", idx)),
                problem=prob_text,
                answer=ans_int,
                score=float(sims[int(idx)]),
            )
        )

        if len(examples) >= max(0, k):
            break

    return examples


def format_retrieved_examples_for_prompt(
    examples: list[RetrievedExample],
    include_answer: bool = False,
    max_chars_per_problem: int = 900,
) -> str:
    """Format retrieved examples as compact prompt text.

    We intentionally keep this short and structured.
    """
    if not examples:
        return ""

    blocks: list[str] = []
    for ex in examples:
        problem = ex.problem.strip()
        if len(problem) > max_chars_per_problem:
            problem = problem[: max_chars_per_problem - 3].rstrip() + "..."

        ans_line = ""
        if include_answer and ex.answer is not None:
            ans_line = f"Known final answer (from reference set): {ex.answer}\n"

        blocks.append(
            "\n".join(
                [
                    f"Similar reference problem (id={ex.problem_id}, sim={ex.score:.3f}):",
                    problem,
                    ans_line.rstrip(),
                ]
            ).rstrip()
        )

    return "\n\n".join(blocks) + "\n\n"
