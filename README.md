# AIMO3: a public baseline and my from-scratch attempt

> **This is not my AIMO3 solution.**
> [`aimo3_solution.ipynb`](./aimo3_solution.ipynb) is an unmodified copy of the public
> [gpt-oss-120b weighted-entropy notebook](https://www.kaggle.com/code/nihilisticneuralnet/43-50-aimo-3-gpt-oss-120b-weighted-entropy)
> by parthenos / nihilisticneuralnet, which builds on
> [Andreas Bisiadis's GPT-OSS-120B TIR notebook](https://www.kaggle.com/code/andreasbis/aimo-3-gpt-oss-120b-with-tools).
> All credit for the solver belongs to them. I include it here only as the baseline I used.
>
> My own work is in [`legacy/`](./legacy): a from-scratch NuminaMath-7B-TIR pipeline that I
> built, measured, and abandoned because it did not beat that baseline.

## The baseline I used

The baseline is an inference-time ensemble around `gpt-oss-120b`: vLLM serving, OpenAI's
Harmony chat format, a stateful Jupyter kernel as a Python tool, eight parallel attempts per
problem, and entropy-weighted answer selection. It is a strong public solution; see its Kaggle
page for the authors' reported results. I did not modify the notebook.

## My attempt (`legacy/`)

Before adopting the baseline, I built a complete pipeline from scratch around
`NuminaMath-7B-TIR`, the strongest open math model that fitted on the 16 GB laptop this
project started on.

What I built:

- three backends: GGUF via `llama-cpp-python` (4-bit, Metal), full-precision Transformers, and
  a remote OpenAI-compatible endpoint;
- multi-attempt sampling with weighted majority voting, where code execution, boxed answers
  and greedy decoding all added weight;
- stateful SymPy code execution for tool-integrated reasoning, with retry-on-error;
- heuristic problem classification and prompt selection;
- runtime guardrails against common mis-modelling patterns;
- learned voting weights, offline calibration and retrieval features;
- a local evaluation harness that scored `data/reference.csv` and exported correct traces to
  `training_data/`.

## Why it did not beat the baseline

- **Model capability was the ceiling.** A 7B model at 4-bit did not solve enough olympiad
  problems per attempt. No amount of voting or prompt scaffolding recovered the missing
  capability.
- **The heuristics did not generalise.** Classification, keyword guardrails, learned weights,
  calibration and retrieval each added complexity, but none produced a measurable gain on
  held-out problems.
- **The baseline is a different regime.** A 120B model, a real Python interpreter, eight
  parallel attempts, sixteen kernels and a five-hour inference budget dominate what I could
  build around a small model on a laptop.
- **I could not close the gap with prompt or voting tweaks.** In the end, model capability and
  inference-time compute mattered far more than the scaffolding I added.

The honest conclusion was that the from-scratch pipeline was not going to become competitive
by adding more heuristics. I replaced it with the public baseline and kept the failed attempt
here, with its code and notes, rather than hiding it.

## What I learned

- Measure the baseline before adding complexity.
- Prefer a strong base model and a simple selection rule over a weak model and many heuristics.
- Be explicit about what is mine and what is borrowed.
- Know when to stop: a well-understood failure is more useful than an unmeasurable improvement.

## Repository layout

```
.
├── aimo3_solution.ipynb    # unmodified copy of the public baseline (not my work)
├── README.md
├── LICENSE                 # MIT for my original code and this README
├── NOTICE                  # attribution for the Apache-2.0 baseline
├── LICENSES/
│   └── Apache-2.0.txt
├── requirements.txt        # dependencies of the baseline notebook
├── data/
│   ├── reference.csv       # 10 public reference problems with answers
│   ├── test.csv            # 3-row toy file for gateway smoke tests
│   └── sample_submission.csv
├── docs/
│   ├── AIMO3_Reference_Problems.pdf
│   └── notes.tex           # competition notation conventions
├── kaggle_evaluation/      # Kaggle-provided gateway and inference server (vendored)
└── legacy/                 # my from-scratch NuminaMath-7B-TIR pipeline
```

## Attribution and license

- Base solver: Andreas Bisiadis, *AIMO 3 | GPT-OSS-120B (with tools)* — Apache-2.0.
- Weighted-entropy fork: parthenos / nihilisticneuralnet — Apache-2.0.
- `aimo3_solution.ipynb` is an unmodified copy and remains Apache-2.0. See [`NOTICE`](./NOTICE)
  and [`LICENSES/Apache-2.0.txt`](./LICENSES/Apache-2.0.txt).
- The code under `legacy/` and this README are MIT — see [`LICENSE`](./LICENSE).
- `gpt-oss-120b` weights and the Harmony format belong to OpenAI.

## Running

### The baseline notebook

The notebook is the forked baseline and expects the original Kaggle environment: the
competition data, the `aimo-3-utils` wheel archive, and the `gpt-oss-120b` model dataset.
Open the [Kaggle notebook](https://www.kaggle.com/code/nihilisticneuralnet/43-50-aimo-3-gpt-oss-120b-weighted-entropy)
for the authors' setup and results.

### The legacy pipeline

The legacy pipeline has its own dependencies and expects `reference.csv` in its working
directory. See [`legacy/README.md`](./legacy/README.md) for the full instructions.
