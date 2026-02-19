# LoRA vs Full Fine-Tuning on Small Soccer Transformer (CSE 6521 Project)

Author: Daniel Nedic

This project compares traditional full fine-tuning and LoRA on a small transformer model (DistilBERT) for soccer-related text classification:

1. Match outcome prediction (win / draw / loss)
2. Player performance classification (above vs below 7.0 rating)

## Setup

Install dependencies with below command:

```bash
pip install -r requirements.txt
```

## Reproducing Experiments

To reproduce each of the experiments, simply run the line below in terminal.
It will run each experiment in this order:

- Match Outcomes (full FT)
- Match Outcomes (LoRA)
- Player Performance (full FT)
- Player Performance (LoRA)
- Match Outcomes Ablation (LoRA)

```bash
python reproduce.py
```
