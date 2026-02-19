"""
File Name: data.py
Author: Daniel Nedic
Course: CSE-6521

Functions for loading, splitting, and tokenizing text datasets.
"""

import pandas as pd
from datasets import Dataset, DatasetDict
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer

# Class mapping for match outcome labels
LABELS_MATCHES = {"win": 0, "draw": 1, "loss": 2}


def load_csv(path: str, task: str, test_size = 0.1, val_size = 0.1, seed = 42):
    df = pd.read_csv(path)
    assert "text" in df.columns and "label" in df.columns

    if task == "matches":
        df["label"] = df["label"].map(LABELS_MATCHES)
        assert df["label"].notna().all()
        num_labels = 3

        # Do chronological order split on seasons
        if "season" in df.columns:
            def parse_season_year(s):
                try:
                    return int(str(s).split("/")[0])
                except Exception:
                    return None

            df["season_year"] = df["season"].apply(parse_season_year)
            df = df.dropna(subset=["season_year"])

            df = df.sort_values("season_year").reset_index(drop=True)

            n = len(df)
            test_n = int(round(n * test_size))
            val_n = int(round(n * val_size))

            if test_n + val_n >= n:
                test_n = max(1, int(n * test_size))
                val_n = max(1, int(n * val_size))
                if test_n + val_n >= n:
                    val_n = max(1, min(val_n, n - test_n - 1))

            train_n = n - val_n - test_n

            train_df = df.iloc[:train_n]
            val_df = df.iloc[train_n: train_n + val_n]
            test_df = df.iloc[train_n + val_n:]

        else:
            train_df, temp_df = train_test_split(
                df,
                test_size = (test_size + val_size),
                stratify = df["label"],
                random_state = seed,
            )
            rel_test_size = test_size / (test_size + val_size)
            val_df, test_df = train_test_split(
                temp_df,
                test_size = rel_test_size,
                stratify = temp_df["label"],
                random_state = seed,
            )

    # binary classification task, player performance
    elif task == "player":
        num_labels = 2

        train_df, temp_df = train_test_split(
            df,
            test_size = (test_size + val_size),
            stratify = df["label"],
            random_state = seed,
        )
        rel_test_size = test_size / (test_size + val_size)
        val_df, test_df = train_test_split(
            temp_df,
            test_size = rel_test_size,
            stratify = temp_df["label"],
            random_state = seed,
        )

    else:
        raise ValueError(f"Error with Task: {task}")

    dd = DatasetDict(
        {
            "train": Dataset.from_pandas(train_df.reset_index(drop = True)),
            "validation": Dataset.from_pandas(val_df.reset_index(drop = True)),
            "test": Dataset.from_pandas(test_df.reset_index(drop = True)),
        }
    )
    return dd, num_labels


def tokenize_dataset(dataset_dict: DatasetDict, model_name: str):
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    def preprocess(batch):
        return tokenizer(
            batch["text"],
            truncation = True,
        )

    dd_tok = dataset_dict.map(preprocess, batched = True)
    return tokenizer, dd_tok
