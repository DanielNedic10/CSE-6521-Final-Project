from src.final_proj.train import run_experiment

def main():
    # Match outcome: full FT
    run_experiment(
        csv_path = "data/matches.csv",
        task = "matches",
        method = "full",
        epochs = 4,
        lr = 2e-5,
        batch_size = 32,
    )

    # Match outcomes: LoRA
    run_experiment(
        csv_path = "data/matches.csv",
        task = "matches",
        method = "lora",
        epochs = 4,
        lr = 1e-3,
        batch_size = 32,
        lora_r = 8,
        lora_alpha = 16,
        lora_dropout = 0.1,
    )

    # Player performance: full FT
    run_experiment(
        csv_path = "data/players.csv",
        task = "player",
        method = "full",
        epochs = 4,
        lr = 2e-5,
        batch_size = 32,
    )

    # Player performance: LoRA
    run_experiment(
        csv_path = "data/players.csv",
        task = "player",
        method = "lora",
        epochs = 4,
        lr = 1e-3,
        batch_size = 32,
        lora_r = 8,
        lora_alpha = 16,
        lora_dropout = 0.1,
    )


     # Match outcomes: LoRA with reduced-rank ablation
    run_experiment(
        csv_path = "data/matches.csv",
        task = "matches",
        method = "lora",
        epochs = 4,
        lr = 1e-3,
        batch_size = 32,
        lora_r = 2,
        lora_alpha = 16,
        lora_dropout = 0.1,
        ablation = "reduced_rank",
    )

if __name__ == "__main__":
    main()
