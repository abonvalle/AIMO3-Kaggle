# AI Mathematical Olympiad (AIMO) Progress Prize - Solution #3

A machine learning solution for the Kaggle AI Mathematical Olympiad (AIMO) competition, focused on solving complex mathematical problems using AI.

## 📋 Project Overview

This repository contains a submission for the AIMO Progress Prize competition on Kaggle. The solution implements mathematical problem-solving capabilities with LaTeX processing and symbolic computation.

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- macOS, Linux, or Windows

### Installation

1. Clone this repository:
```bash
git clone <repository-url>
cd ai-mathematical-olympiad-progress-prize-3
```

2. Create a virtual environment:
```bash
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## 📦 Dependencies

- **numpy** - Numerical computing
- **pandas** - Data manipulation and analysis
- **sympy** - Symbolic mathematics
- **scikit-learn** - Machine learning utilities
- **matplotlib** - Data visualization
- **jupyter** - Interactive notebooks
- **requests** - HTTP library for API calls

## 📁 Project Structure

```
.
├── app.py                          # Main application with LaTeX processing
├── requirements.txt                # Python dependencies
├── reference.csv                   # Reference data for problems
├── test.csv                        # Test dataset
├── sample_submission.csv           # Sample submission format
├── AIMO3_Reference_Problems.pdf    # Problem reference guide
├── kaggle_evaluation/              # Kaggle evaluation module
│   ├── aimo_3_gateway.py
│   ├── aimo_3_inference_server.py
│   ├── core/
│   │   ├── base_gateway.py
│   │   ├── relay.py
│   │   ├── templates.py
│   │   └── generated/              # Protocol buffers
│   │       ├── kaggle_evaluation_pb2.py
│   │       └── kaggle_evaluation_pb2_grpc.py
│   └── kaggle_evaluation.proto     # Protocol buffer definition
└── README.md                       # This file
```

## 🔧 Core Modules

### `app.py`
Main module containing LaTeX processing utilities:
- `clean_latex(text)` - Normalizes and cleans LaTeX formatted mathematical expressions
  - Removes visual-only commands (\left, \right)
  - Normalizes equation environments
  - Collapses excessive whitespace

### `kaggle_evaluation/`
Handles Kaggle submission evaluation and inference:
- `aimo_3_gateway.py` - Gateway for handling requests
- `aimo_3_inference_server.py` - Inference server implementation
- `core/` - Core evaluation logic with gRPC support

## 📊 Data Files

- **reference.csv** - Reference problems and solutions
- **test.csv** - Test dataset for evaluation
- **sample_submission.csv** - Template for submission format

## 🏆 AIMO Competition

The AI Mathematical Olympiad (AIMO) challenges AI systems to solve challenging mathematical problems across multiple domains including:
- Algebra
- Geometry
- Number Theory
- Combinatorics
- Analysis

## 🔄 Workflow

1. **Data Preparation** - Load and preprocess problem data from CSV files
2. **LaTeX Processing** - Clean and normalize mathematical expressions
3. **Problem Solving** - Apply mathematical algorithms and ML models
4. **Evaluation** - Validate solutions against test cases
5. **Submission** - Generate formatted submission file

## 📝 Usage Example

```python
from app import clean_latex

# Clean LaTeX mathematical expressions
equation = r"$$\begin{equation}x^2 + y^2 = z^2\end{equation}$$"
cleaned = clean_latex(equation)
print(cleaned)  # Output: $$x^2 + y^2 = z^2$$
```

## 🧪 Running the Solution

To run the inference server:
```bash
python kaggle_evaluation/aimo_3_inference_server.py
```

## 📧 Contact & Support

For questions or issues regarding this solution, please refer to the competition guidelines on Kaggle.

## 📄 License

This project is submitted as part of the Kaggle AIMO Progress Prize competition.

---

**Last Updated:** December 2025
