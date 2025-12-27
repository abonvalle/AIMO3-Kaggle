"""
Model loading and management for AIMO Competition Solution.
Supports both GGUF (llama-cpp-python) and Transformers backends.
"""

import os
from typing import Optional, Tuple, Any, Union

from src.config import (
    MODEL_NAME,
    MODEL_BACKEND,
    HF_TOKEN,
    MAX_NEW_TOKENS,
    N_CTX,
    N_GPU_LAYERS,
    REMOTE_BASE_URL,
    REMOTE_API_KEY,
    REMOTE_MODEL,
    REMOTE_API_STYLE,
    REMOTE_TIMEOUT,
    REMOTE_VERIFY_SSL,
    REMOTE_API_KEY_HEADER,
    REMOTE_API_KEY_PREFIX,
    REMOTE_DEBUG,
)
from src.logger import get_logger

logger = get_logger(__name__)

# -----------------------------------------------------------------------------
# Lazy model loading
# -----------------------------------------------------------------------------
_model: Optional[Any] = None
_tokenizer: Optional[Any] = None


class GGUFModelWrapper:
    """
    Wrapper for llama-cpp-python model to provide a consistent interface.
    """

    def __init__(self, llm):
        self.llm = llm
        self.device = "mps"  # Metal on Mac

    def generate(
        self,
        input_ids=None,
        max_new_tokens=512,
        temperature=1.0,
        do_sample=False,
        pad_token_id=None,
        streamer=None,
        **kwargs,
    ):
        """Generate is handled differently for GGUF - see solve_single_attempt."""
        # This is a placeholder - actual generation happens in solver
        pass


class GGUFTokenizerWrapper:
    """
    Wrapper for llama-cpp-python tokenizer to provide a consistent interface.
    """

    def __init__(self, llm):
        self.llm = llm
        self.eos_token_id = llm.token_eos()

    def __call__(self, text, return_tensors=None, **kwargs):
        """Tokenize text."""
        tokens = self.llm.tokenize(text.encode("utf-8"))
        return {"input_ids": tokens}

    def decode(self, tokens, skip_special_tokens=True):
        """Decode tokens to text."""
        if isinstance(tokens, list):
            return self.llm.detokenize(tokens).decode("utf-8")
        return str(tokens)


class RemoteModelWrapper:
    """Lightweight wrapper for a remote inference endpoint."""

    def __init__(self):
        self.base_url = (REMOTE_BASE_URL or "").rstrip("/")
        self.api_key = REMOTE_API_KEY or ""
        self.model = REMOTE_MODEL or MODEL_NAME
        self.api_style = (REMOTE_API_STYLE or "chat").lower()
        self.timeout = float(REMOTE_TIMEOUT)
        self.verify_ssl = bool(REMOTE_VERIFY_SSL)

    @property
    def device(self) -> str:
        return "remote"


class RemoteTokenizerWrapper:
    """Dummy tokenizer to keep solver code happy for cached loading."""

    eos_token_id = 0

    def __call__(self, text, return_tensors=None, **kwargs):
        return {"input_ids": []}

    def decode(self, tokens, skip_special_tokens=True):
        return str(tokens)


def _load_gguf_model():
    """Load a GGUF model using llama-cpp-python."""
    from llama_cpp import Llama
    from huggingface_hub import hf_hub_download
    from src.config import MODEL_FILE

    logger.info(f"Loading GGUF model: {MODEL_NAME}/{MODEL_FILE}")

    # Download the GGUF file from HuggingFace
    model_path = hf_hub_download(
        repo_id=MODEL_NAME,
        filename=MODEL_FILE,
        token=HF_TOKEN,
    )
    logger.info(f"Model downloaded to: {model_path}")

    # Load with llama-cpp-python
    llm = Llama(
        model_path=model_path,
        n_ctx=N_CTX,
        n_gpu_layers=N_GPU_LAYERS,  # -1 = use all layers on GPU
        verbose=False,
    )
    logger.info("GGUF model loaded successfully")

    return llm


def _load_transformers_model():
    """Load model using HuggingFace Transformers."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    logger.info(f"Loading Transformers model: {MODEL_NAME}")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME, use_fast=True, trust_remote_code=True, token=HF_TOKEN
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        device_map="auto",
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
        token=HF_TOKEN,
    )
    logger.info("Transformers model loaded successfully")

    return model, tokenizer


def get_model_and_tokenizer() -> Tuple[Any, Any]:
    """
    Lazy-load the model and tokenizer on first use.

    Returns:
        Tuple of (model, tokenizer) - type depends on backend
    """
    global _model, _tokenizer

    if _model is None or _tokenizer is None:
        if MODEL_BACKEND == "remote":
            if not REMOTE_BASE_URL:
                raise ValueError("MODEL_BACKEND=remote but REMOTE_BASE_URL is not set")
            _model = RemoteModelWrapper()
            _tokenizer = RemoteTokenizerWrapper()
        elif MODEL_BACKEND == "gguf":
            llm = _load_gguf_model()
            _model = GGUFModelWrapper(llm)
            _tokenizer = GGUFTokenizerWrapper(llm)
        else:
            _model, _tokenizer = _load_transformers_model()

    return _model, _tokenizer


def is_gguf_backend() -> bool:
    """Check if using GGUF backend."""
    return MODEL_BACKEND == "gguf"


def is_remote_backend() -> bool:
    """Check if using remote HTTP backend."""
    return MODEL_BACKEND == "remote"


def generate_remote(
    model: RemoteModelWrapper,
    prompt: str,
    max_tokens: int = MAX_NEW_TOKENS,
    temperature: float = 0.0,
    stop: list | None = None,
) -> str:
    """Generate text via an OpenAI-compatible HTTP endpoint.

    Supports two common styles:
    - chat: POST {base_url}/chat/completions
    - completions: POST {base_url}/completions

    REMOTE_BASE_URL should typically be like: https://host/v1
    """
    import requests

    if not model.base_url:
        raise ValueError("Remote model base_url is empty")

    headers = {"Content-Type": "application/json"}
    if model.api_key:
        # Default matches OpenAI: Authorization: Bearer <key>
        # Some providers require X-API-Key or other header names.
        headers[REMOTE_API_KEY_HEADER] = (
            f"{REMOTE_API_KEY_PREFIX}{model.api_key}"
            if REMOTE_API_KEY_PREFIX is not None
            else model.api_key
        )

    stop = stop or ["```output", "```\nOutput"]

    if model.api_style == "completions":
        url = f"{model.base_url}/completions"
        payload = {
            "model": model.model,
            "prompt": prompt,
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "stop": stop,
            "stream": False,
        }
    else:
        # default: chat
        url = f"{model.base_url}/chat/completions"
        payload = {
            "model": model.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "stop": stop,
            "stream": False,
        }

    resp = requests.post(
        url,
        headers=headers,
        json=payload,
        timeout=model.timeout,
        verify=model.verify_ssl,
    )
    if REMOTE_DEBUG:
        logger.info(
            f"Remote inference HTTP {resp.status_code} from {url} (model={model.model}, prompt_chars={len(prompt)}, max_tokens={int(max_tokens)})"
        )
    if resp.status_code >= 400:
        raise RuntimeError(
            f"Remote inference error {resp.status_code}: {resp.text[:500]}"
        )

    # Parse JSON and extract text in a robust way.
    try:
        data = resp.json()
    except Exception as e:
        raise RuntimeError(
            f"Remote inference returned non-JSON body: {resp.text[:300]}"
        ) from e

    if isinstance(data, dict) and data.get("error"):
        raise RuntimeError(
            f"Remote inference returned error object: {str(data.get('error'))[:500]}"
        )

    choices = None
    if isinstance(data, dict):
        choices = data.get("choices")

    if not choices or not isinstance(choices, list):
        raise RuntimeError(
            "Remote inference response missing 'choices'. "
            f"Top-level keys={list(data.keys()) if isinstance(data, dict) else type(data)}; body={str(data)[:500]}"
        )

    first = choices[0] if choices else {}
    text_out = ""

    # Common OpenAI-compatible variants
    if isinstance(first, dict):
        # chat
        msg = first.get("message")
        if isinstance(msg, dict):
            # Standard OpenAI-compatible
            if isinstance(msg.get("content"), str):
                text_out = msg.get("content") or ""

            # Scaleway / some providers: reasoning-only field with content=null
            if not text_out and isinstance(msg.get("reasoning"), str):
                text_out = msg.get("reasoning") or ""

            # Some providers nest refusal text
            if not text_out and isinstance(msg.get("refusal"), str):
                text_out = msg.get("refusal") or ""

        # some servers return 'text' even for chat
        if not text_out and isinstance(first.get("text"), str):
            text_out = first.get("text") or ""

        # streaming-like shape (even when stream=false on some proxies)
        delta = first.get("delta")
        if not text_out and isinstance(delta, dict):
            if isinstance(delta.get("content"), str):
                text_out = delta.get("content") or ""
            if not text_out and isinstance(delta.get("reasoning"), str):
                text_out = delta.get("reasoning") or ""

    text_out = (text_out or "").strip("\ufeff")
    if not text_out.strip():
        raise RuntimeError(
            "Remote inference returned an empty completion. "
            f"choice_keys={list(first.keys()) if isinstance(first, dict) else type(first)}; body={str(data)[:500]}"
        )

    return text_out


def generate_gguf(
    model: GGUFModelWrapper,
    prompt: str,
    max_tokens: int = MAX_NEW_TOKENS,
    temperature: float = 0.0,
    stop: list | None = None,
) -> str:
    """
    Generate text using GGUF model.

    Args:
        model: GGUFModelWrapper instance
        prompt: Input prompt
        max_tokens: Maximum tokens to generate
        temperature: Sampling temperature (0 = greedy)
        stop: Stop sequences

    Returns:
        Generated text
    """
    if stop is None:
        stop = ["```output", "```\nOutput"]  # Stop before output blocks for TIR

    output = model.llm(
        prompt,
        max_tokens=max_tokens,
        temperature=temperature,
        stop=stop,
        echo=False,
    )

    return output["choices"][0]["text"]
