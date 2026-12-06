"""
Configuration settings for AIMO Competition Solution.
"""

import os
from dotenv import load_dotenv

load_dotenv()

# -----------------------------------------------------------------------------
# Environment Settings (must be set before importing tokenizers/transformers)
# -----------------------------------------------------------------------------
# Disable tokenizer parallelism to avoid fork warnings during code execution
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# -----------------------------------------------------------------------------
# Model Configuration
# -----------------------------------------------------------------------------
# For full precision (requires ~14GB+ VRAM):
# MODEL_NAME = "AI-MO/NuminaMath-7B-TIR"

# For quantized GGUF (recommended for 16GB Mac M-series):
MODEL_NAME = "bartowski/NuminaMath-7B-TIR-GGUF"
MODEL_FILE = "NuminaMath-7B-TIR-Q4_K_M.gguf"  # ~4.4GB, good quality/size balance

# Model backend: "gguf" for llama-cpp-python, "transformers" for HF, "remote" for HTTP inference
MODEL_BACKEND = os.getenv("MODEL_BACKEND", "gguf")

# Context length for GGUF models
N_CTX = 8192
N_GPU_LAYERS = -1  # -1 = all layers on GPU (Metal on Mac)

MAX_NEW_TOKENS = 8192
DEFAULT_ANSWER = 0

# -----------------------------------------------------------------------------
# Voting / Multi-attempt Configuration
# -----------------------------------------------------------------------------
NUM_ATTEMPTS = 5  # Base number of attempts (can be adjusted by difficulty)
TEMPERATURE = 0.7  # Base temperature for sampling (used if scheduling disabled)

# Temperature scheduling: gradually increase diversity across attempts
# First attempt is always greedy (temp=0), subsequent use this schedule
ENABLE_TEMPERATURE_SCHEDULING = True
TEMPERATURE_SCHEDULE = [0.0, 0.3, 0.5, 0.7, 0.9]  # One per attempt

# Adaptive attempts based on problem difficulty
ENABLE_ADAPTIVE_ATTEMPTS = True
EASY_PROBLEM_ATTEMPTS = 3  # Fewer attempts for easy problems
MEDIUM_PROBLEM_ATTEMPTS = 5  # Standard attempts
HARD_PROBLEM_ATTEMPTS = 7  # More attempts for hard problems

# Early stopping on consensus
ENABLE_EARLY_STOPPING = True
EARLY_STOPPING_THRESHOLD = 0.8  # Stop if agreement >= 80%
EARLY_STOPPING_MIN_ATTEMPTS = 3  # Minimum attempts before early stopping

# Iterative refinement settings
ENABLE_ITERATIVE_REFINEMENT = True  # Whether to refine when confidence is low
REFINEMENT_THRESHOLD = 0.5  # Add refinement attempt if agreement below this
MAX_REFINEMENT_ATTEMPTS = 2  # Maximum extra attempts for refinement

# -----------------------------------------------------------------------------
# Verification Pass Configuration
# -----------------------------------------------------------------------------
ENABLE_VERIFICATION = True  # Whether to verify answers with a second pass
VERIFICATION_CONFIDENCE_THRESHOLD = 0.7  # Only verify if confidence below this
VERIFICATION_AGREEMENT_THRESHOLD = 0.6  # Only verify if agreement below this

# Chain-of-Thought verification (more thorough but slower)
ENABLE_COT_VERIFICATION = True  # Use detailed step-by-step verification
COT_VERIFICATION_TEMPERATURE = 0.2  # Low temperature for deterministic verification

# -----------------------------------------------------------------------------
# Classification Configuration
# -----------------------------------------------------------------------------
# Embedding-based classification (requires sentence-transformers)
ENABLE_EMBEDDING_CLASSIFICATION = True  # Use embeddings instead of keywords
EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # Fast, good quality model
EMBEDDING_CLASSIFICATION_THRESHOLD = 0.5  # Minimum similarity to classify

# -----------------------------------------------------------------------------
# Retrieval Configuration (reference.csv few-shot)
# -----------------------------------------------------------------------------
ENABLE_REFERENCE_RETRIEVAL = True
RETRIEVAL_TOP_K = 3
RETRIEVAL_INCLUDE_ANSWER = False  # Usually better to avoid leaking exact answers

# -----------------------------------------------------------------------------
# Optional learned voting weights (offline calibration)
# -----------------------------------------------------------------------------
LEARNED_VOTING_WEIGHTS_PATH = os.getenv("LEARNED_VOTING_WEIGHTS_PATH", "")

# -----------------------------------------------------------------------------
# Code Execution Configuration
# -----------------------------------------------------------------------------
CODE_TIMEOUT = 60  # Timeout in seconds for code execution
ENABLE_CODE_EXECUTION = True  # Whether to execute code blocks from model output

# Enhanced code retry settings
CODE_MAX_RETRIES = 2  # Maximum retries for failed code execution
ENABLE_CODE_RETRY = True  # Whether to retry with fixes on code failure

# Multi-turn code execution (let model see output and iterate)
ENABLE_MULTI_TURN_CODE = True  # Allow model to see code output and refine
MAX_CODE_TURNS = 2  # Maximum code execution iterations per attempt

# -----------------------------------------------------------------------------
# Answer Validation Configuration
# -----------------------------------------------------------------------------
# Answer reasonableness bounds (common in AIMO)
ENABLE_ANSWER_BOUNDS_CHECK = True
DEFAULT_ANSWER_LOWER_BOUND = 0  # Most AIMO answers are non-negative
DEFAULT_ANSWER_UPPER_BOUND = 10**9  # Reasonable upper bound

# Auto-apply modulo from problem
ENABLE_AUTO_MODULO = True

# -----------------------------------------------------------------------------
# Hugging Face Token
# -----------------------------------------------------------------------------
HF_TOKEN = os.getenv("HF_TOKEN", None)

# -----------------------------------------------------------------------------
# Remote Model Configuration (e.g., Scaleway hosted inference)
# -----------------------------------------------------------------------------
# This expects an OpenAI-compatible API (commonly provided by vLLM/TGI) at BASE_URL.
# Example:
#   export MODEL_BACKEND=remote
#   export REMOTE_BASE_URL=https://<your-host>/v1
#   export REMOTE_MODEL=<served-model-name>
#   export REMOTE_API_KEY=<optional>
REMOTE_BASE_URL = os.getenv("REMOTE_BASE_URL", "").rstrip("/")
REMOTE_API_KEY = os.getenv("REMOTE_API_KEY", "")
REMOTE_MODEL = os.getenv("REMOTE_MODEL", MODEL_NAME)
# "chat" -> POST {base}/chat/completions, "completions" -> POST {base}/completions
REMOTE_API_STYLE = os.getenv("REMOTE_API_STYLE", "chat").lower()
REMOTE_TIMEOUT = float(os.getenv("REMOTE_TIMEOUT", "120"))
REMOTE_VERIFY_SSL = os.getenv("REMOTE_VERIFY_SSL", "true").lower() in {
    "1",
    "true",
    "yes",
    "y",
}

# Auth/header customization for hosted providers that don't use Authorization: Bearer
REMOTE_API_KEY_HEADER = os.getenv("REMOTE_API_KEY_HEADER", "Authorization")
REMOTE_API_KEY_PREFIX = os.getenv("REMOTE_API_KEY_PREFIX", "Bearer ")

# If true, logs URL + status + response schema hints (never logs full prompt).
REMOTE_DEBUG = os.getenv("REMOTE_DEBUG", "false").lower() in {"1", "true", "yes", "y"}
