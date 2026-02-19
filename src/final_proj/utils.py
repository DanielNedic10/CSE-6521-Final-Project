"""
File Name: utils.py
Author: Daniel Nedic
Course: CSE-6521


Helper functions used during the model's training and results.
Includes metric computation, parameter counting, result saving functions.
"""

import json
import os
import time
import evaluate
import torch

ACC = evaluate.load("accuracy")
F1  = evaluate.load("f1")

# Computes the main metrics for accuracy and macro-f1 from the model outputs
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = logits.argmax(axis = -1)
    return {
        "accuracy": ACC.compute(predictions = preds, references = labels)["accuracy"],
        "f1_macro": F1.compute(predictions = preds, references = labels, average = "macro")["f1"],
    }

# Counts the trainable parameters in the model
def count_trainable_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

# Save metrics in json
def save_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok = True)
    with open(path, "w") as f:
        json.dump(obj, f, indent = 2)

# returns a timestamp string
def timestamp():
    return time.strftime("%Y%m%d-%H%M%S")

def device_info():
    if torch.cuda.is_available():
        return {
            "cuda_available": True,
            "num_gpus": torch.cuda.device_count(),
            "gpu_name": torch.cuda.get_device_name(0),
        }
    else:
        return {"cuda_available": False, "num_gpus": 0, "gpu_name": None}
