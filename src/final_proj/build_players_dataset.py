"""
File Name: build_players_dataset.py
Author: Daniel Nedic
Course: CSE-6521

Builds labeled text classification dataset for player performance predictions 
using 24/25 English Premier League (EPL) player statistics.

Each player is assigned a score based on goals and assists,
which is then compared to the median score to produce a binary label
(above or below the median performance).
"""

import argparse
from pathlib import Path
import pandas as pd

PLAYER_COL = "Player Name"
TEAM_COL = "Club"
POS_COL = "Position"
GOALS_COL = "Goals"
ASSISTS_COL = "Assists"

SEASON_STR = "2024/2025 Premier League"

# performance score. Note that assists are worth less than goals
def compute_perf_score(row):
    goals = row.get(GOALS_COL, 0) or 0
    assists = row.get(ASSISTS_COL, 0) or 0
    return goals + 0.7 * assists


def make_text(row):
    player = row[PLAYER_COL]
    team = row[TEAM_COL]
    pos = row[POS_COL]
    apps = row["Appearances"]
    mins = row["Minutes"]

    return (
        f"In the {SEASON_STR} season, {player} played for {team} as a {pos}, "
        f"making {apps} appearances and playing {mins} minutes."
    )


def main(in_csv: str, out_csv: str, max_players: int | None = None):
    df = pd.read_csv(in_csv)

    for col in [PLAYER_COL, TEAM_COL, POS_COL, GOALS_COL, ASSISTS_COL]:
        if col not in df.columns:
            raise ValueError(f"column Error: {col}")

    df = df.dropna(subset = [GOALS_COL, ASSISTS_COL, PLAYER_COL, TEAM_COL, POS_COL])

    df["perf_score"] = df.apply(compute_perf_score, axis = 1)

    median_score = df["perf_score"].median()
    print(f"Median performance score = {median_score:.3f}")

    df["label"] = (df["perf_score"] >= median_score).astype(int)

    df["text"] = df.apply(make_text, axis=1)

    df_out = df[["text", "label"]].copy()

    df_out = df_out.sample(frac = 1.0, random_state = 42).reset_index(drop = True)
    if max_players is not None:
        df_out = df_out.head(max_players)

    out_path = Path(out_csv)
    out_path.parent.mkdir(parents = True, exist_ok = True)
    df_out.to_csv(out_path, index = False)

    print(f"Saved {len(df_out)} rows to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--in_csv", required = True, help = "Raw EPL player stats CSV")
    parser.add_argument("--out_csv", default = "data/players.csv", help = "Output dataset CSV")
    parser.add_argument("--max_players", type = int, default = 1000)
    args = parser.parse_args()

    main(args.in_csv, args.out_csv, args.max_players if args.max_players > 0 else None)
