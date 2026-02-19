"""
File Name: train.py
Author: Daniel Nedic
Course: CSE-6521

Runs the training for full fine-tuning and LoRA experiments on the text classification tasks
Saves the performance and efficiency metrics used in final results in results folder.
"""

import os
import time
import argparse

import torch
from transformers import (
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
)
from peft import LoraConfig, get_peft_model, TaskType

from .data import load_csv, tokenize_dataset
from .utils import compute_metrics, count_trainable_params, save_json, timestamp, device_info

# build models
def build_model(model_name: str, num_labels: int, method: str, lora_r = 8, lora_alpha = 16,
                lora_dropout = 0.1, ablation: str = "none"):
    base = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=num_labels
    )

    # full fine-tuning, update all params
    if method == "full":
        return base

    # LoRA, update subset of params
    if method == "lora":
        target_modules = ["q_lin", "k_lin", "v_lin", "out_lin"]

        if ablation == "reduced_rank":
            lora_r = max(1, lora_r // 2)
        elif ablation == "attention_only_qv":
            target_modules = ["q_lin", "v_lin"]
        elif ablation == "none":
            pass
        else:
            raise ValueError(f"Unknown ablation: {ablation}")

        lcfg = LoraConfig(
            task_type = TaskType.SEQ_CLS,
            r = lora_r,
            lora_alpha = lora_alpha,
            lora_dropout = lora_dropout,
            target_modules = target_modules,
        )
        model = get_peft_model(base, lcfg)
        model.print_trainable_parameters()
        return model

    raise ValueError("method must be 'full' or 'lora'")


def run_experiment(
    csv_path: str,
    task: str,
    method: str,
    model_name: str = "distilbert-base-uncased",
    epochs: int = 4,
    lr: float = 2e-5,
    batch_size: int = 32,
    lora_r: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.1,
    ablation: str = "none",
    outdir_root: str = "results",
):
    dataset_dict, num_labels = load_csv(csv_path, task)
    tokenizer, ds_tok = tokenize_dataset(dataset_dict, model_name)
    collator = DataCollatorWithPadding(tokenizer)

    model = build_model(
        model_name,
        num_labels,
        method,
        lora_r = lora_r,
        lora_alpha = lora_alpha,
        lora_dropout = lora_dropout,
        ablation = ablation,
    )

    run_id = f"{task}_{method}_{ablation}_{timestamp()}"
    outdir = os.path.join(outdir_root, run_id)
    os.makedirs(outdir, exist_ok = True)

    if method == "lora" and lr == 2e-5:
        lr = 1e-3

    args = TrainingArguments(
        output_dir = outdir,
        per_device_train_batch_size = batch_size,
        per_device_eval_batch_size = max(2 * batch_size, 64),
        learning_rate = lr,
        num_train_epochs = epochs,
        weight_decay = 0.01,
        logging_steps = 50,
        report_to = "none",
        seed = 42,
        fp16 = torch.cuda.is_available(),
    )

    trainer = Trainer(
        model = model,
        args = args,
        train_dataset = ds_tok["train"],
        eval_dataset = ds_tok["validation"],
        tokenizer = tokenizer,
        data_collator = collator,
        compute_metrics = compute_metrics,
    )

    # measures the training time, important for efficiency
    t0 = time.time()
    trainer.train()
    train_time = time.time() - t0

    val_metrics = trainer.evaluate(ds_tok["validation"])
    test_metrics = trainer.evaluate(ds_tok["test"])

    # save experiment metrics and information for later analysis and latex write-up
    results = {
        "task": task,
        "method": method,
        "ablation": ablation,
        "model_name": model_name,
        "epochs": epochs,
        "learning_rate": lr,
        "batch_size": batch_size,
        "lora_r": lora_r if method == "lora" else None,
        "lora_alpha": lora_alpha if method == "lora" else None,
        "lora_dropout": lora_dropout if method == "lora" else None,
        "train_time_sec": train_time,
        "trainable_params": count_trainable_params(model),
        "val": val_metrics,
        "test": test_metrics,
        "device": device_info(),
    }

    save_json(os.path.join(outdir, "metrics.json"), results)
    print("Experiment Finished")
    print(results)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required = True)
    parser.add_argument("--task", choices = ["matches", "player"], required = True)
    parser.add_argument("--method", choices = ["full", "lora"], required = True)
    parser.add_argument("--model_name", default = "distilbert-base-uncased")
    parser.add_argument("--epochs", type = int, default = 4)
    parser.add_argument("--lr", type = float, default = 2e-5)
    parser.add_argument("--batch_size", type = int, default = 32)
    parser.add_argument("--lora_r", type = int, default = 8)
    parser.add_argument("--lora_alpha", type = int, default = 16)
    parser.add_argument("--lora_dropout", type = float, default = 0.1)
    parser.add_argument("--ablation", default = "none")
    parser.add_argument("--outdir_root", default = "results")
    args = parser.parse_args()

    run_experiment(
        csv_path = args.csv,
        task = args.task,
        method = args.method,
        model_name = args.model_name,
        epochs = args.epochs,
        lr = args.lr,
        batch_size = args.batch_size,
        lora_r = args.lora_r,
        lora_alpha = args.lora_alpha,
        lora_dropout = args.lora_dropout,
        ablation = args.ablation,
        outdir_root = args.outdir_root,
    )


if __name__ == "__main__":
    main()
