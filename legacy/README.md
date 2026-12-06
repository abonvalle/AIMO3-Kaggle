# Legacy: my NuminaMath-7B-TIR pipeline

This folder is **my personal attempt** at AIMO3, kept for history. It is not the public
baseline in [`../aimo3_solution.ipynb`](../aimo3_solution.ipynb); that notebook is a fork of
[parthenos's weighted-entropy notebook](https://www.kaggle.com/code/nihilisticneuralnet/43-50-aimo-3-gpt-oss-120b-weighted-entropy)
and is not my work.

## What it is

A modular pipeline built around `NuminaMath-7B-TIR`, the strongest open math model that fitted
on the 16 GB laptop this project started on:

- three backends: GGUF via `llama-cpp-python` (4-bit, Metal), full-precision Transformers, or
  a remote OpenAI-compatible endpoint;
- multi-attempt sampling with weighted majority voting (code execution, boxed answers and
  greedy decoding all add weight);
- stateful SymPy code execution for tool-integrated reasoning, with retry-on-error;
- heuristic problem classification and prompt selection;
- runtime guardrails against common mis-modelling patterns;
- learned voting weights, offline calibration and retrieval features;
- a local evaluation harness that scores `data/reference.csv` and exports correct traces to
  `training_data/`.

## Why it did not beat the baseline

Everything above is scaffolding for a model that was too weak for the task. A 7B model at
4-bit does not reliably solve olympiad problems, and each heuristic (classification, keyword
guardrails, learned voting weights, calibration, retrieval) added complexity without a
measurable gain on held-out problems.

The public baseline is a different regime: a 120B model, a real Python interpreter, eight
parallel attempts, sixteen kernels and a five-hour inference budget. Model capability and
inference-time compute dominated the scaffolding I could build around a small model. I could
not close that gap with prompt engineering or voting tweaks.

The honest conclusion was to stop adding heuristics, keep the failed attempt here for
reference, and use the stronger public baseline as the reference point.

## Running it

The dependency set differs from the notebook's (see `src/config.py`), and the code expects
`reference.csv` in the working directory:

```bash
pip install torch transformers llama-cpp-python python-dotenv pandas numpy sympy scikit-learn
cd legacy
ln -s ../data/reference.csv reference.csv
python app.py   # runs test_locally(num_samples=5)
```
