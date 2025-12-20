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
        **kwargs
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
        tokens = self.llm.tokenize(text.encode('utf-8'))
        return {"input_ids": tokens}
    
    def decode(self, tokens, skip_special_tokens=True):
        """Decode tokens to text."""
        if isinstance(tokens, list):
            return self.llm.detokenize(tokens).decode('utf-8')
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
        MODEL_NAME,
        use_fast=True,
        trust_remote_code=True,
        token=HF_TOKEN
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        device_map="auto",
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
        token=HF_TOKEN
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
        if MODEL_BACKEND == "gguf":
            llm = _load_gguf_model()
            _model = GGUFModelWrapper(llm)
            _tokenizer = GGUFTokenizerWrapper(llm)
        else:
            _model, _tokenizer = _load_transformers_model()
    
    return _model, _tokenizer


def is_gguf_backend() -> bool:
    """Check if using GGUF backend."""
    return MODEL_BACKEND == "gguf"


def generate_gguf(
    model: GGUFModelWrapper,
    prompt: str,
    max_tokens: int = MAX_NEW_TOKENS,
    temperature: float = 0.0,
    stop: list = None,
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
