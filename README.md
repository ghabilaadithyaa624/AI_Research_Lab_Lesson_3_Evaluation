# AI Research Lab — Lesson 3: Base Model vs. LoRA Evaluation

A standalone evaluation and LoRA comparison lab for measuring **answer-only token-masked loss** and **perplexity** between the pretrained `Qwen/Qwen2.5-0.5B-Instruct` base model and a fine-tuned LoRA adapter. Designed to fit inside 6 GB VRAM (NVIDIA RTX 3050) by loading one model at a time.

> See also [README_LESSON_3.md](README_LESSON_3.md) for the original lesson lab notes.

## Features

- **Sequential Low-VRAM Evaluation (`evaluate_models.py`)**: Evaluates the base model and LoRA adapter one after the other using identical answer-only token masking on held-out examples (`data/validation.jsonl` or a custom `--validation` JSONL file).
- **Structured Metrics Export**:
  - `results/evaluation_comparison.csv`: Per-question loss comparison between base and LoRA models.
  - `results/evaluation_summary.json`: Token-weighted losses, `LORA - BASE` delta, and perplexities.
- **LoRA Training & Generation (`train_lora.py`, `compare.py`)**: Included so the evaluation pipeline can be reproduced end-to-end from `data/train.jsonl` and `data/validation.jsonl`.

## Project Structure

```text
.
├── evaluate_models.py    # Sequential base vs. LoRA answer-masked evaluation
├── train_lora.py         # LoRA fine-tuning script for Qwen2.5-0.5B-Instruct
├── compare.py            # Interactive base vs. adapter prompt comparison
├── data/
│   ├── train.jsonl       # Training examples
│   └── validation.jsonl  # Held-out validation examples (6 examples)
├── requirements.txt      # numpy, transformers, peft, accelerate, safetensors
├── README_LESSON_3.md    # Lesson 3 laboratory instructions
└── .gitignore
```

## Setup (Windows PowerShell + CUDA)

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip numpy
# Install CUDA-enabled PyTorch from https://pytorch.org/get-started/locally/
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Usage

1. Train the LoRA adapter (if `results/lora_adapter/` is not yet generated):

```powershell
.\.venv\Scripts\python.exe train_lora.py --steps 30
```

2. Run the Base vs. LoRA evaluation on the validation set:

```powershell
.\.venv\Scripts\python.exe evaluate_models.py
```

3. Evaluate against an independent held-out test set:

```powershell
.\.venv\Scripts\python.exe evaluate_models.py --validation data/test.jsonl
```

## Interpreting Results

- A **negative** `LORA - BASE` loss difference indicates the LoRA adapter assigns higher likelihood to the reference answers in that dataset; a **positive** difference favors the base model.
- Because the default validation split has only 6 examples consulted during development, neither direction establishes general model improvement—always pair token-loss metrics with an independent test split and human review.
