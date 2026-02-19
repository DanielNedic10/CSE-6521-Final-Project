"""
File Name: build_matches_dataset.py
Author: Daniel Nedic
Course: CSE-6521

Builds match outcome dataset from soccer SQLite database. 
Each of the matches are labeled as a win, loss, or draw 
based on the goals of the home team against the away team.
"""

import argparse
import sqlite3
import pandas as pd
from pathlib import Path

def make_label(row):
    if row["home_team_goal"] > row["away_team_goal"]:
        return "win"
    elif row["home_team_goal"] < row["away_team_goal"]:
        return "loss"
    else:
        return "draw"

def make_text(row):
    home = row["team_long_name_home"]
    away = row["team_long_name_away"]
    season = row["season"]
    return f"In the {season} season, {home} played {away}."

def main(db_path: str, out_path: str, max_games: int | None = None):
    conn = sqlite3.connect(db_path)

    matches = pd.read_sql_query(
        """
        SELECT
            m.id,
            m.home_team_api_id,
            m.away_team_api_id,
            m.home_team_goal,
            m.away_team_goal,
            m.season
        FROM Match AS m
        """,
        conn,
    )

    teams = pd.read_sql_query(
        """
        SELECT
            team_api_id,
            team_long_name
        FROM Team
        """,
        conn,
    )

    df = matches.merge(
        teams,
        left_on = "home_team_api_id",
        right_on = "team_api_id",
        how = "left",
    ).merge(
        teams,
        left_on = "away_team_api_id",
        right_on = "team_api_id",
        how = "left",
        suffixes = ("_home", "_away"),
    )

    df = df.dropna(subset = ["team_long_name_home", "team_long_name_away"])

    df["label"] = df.apply(make_label, axis = 1)
    df["text"] = df.apply(make_text, axis = 1)

    df = df[["text", "label", "season"]]

    df = df.sample(frac = 1.0, random_state = 42).reset_index(drop = True)
    if max_games is not None:
        df = df.head(max_games)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents = True, exist_ok = True)

    df.to_csv(out_path, index = False)
    print(f"Saved {len(df)} rows to {out_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--db_path", default = "database.sqlite")
    parser.add_argument("--out_path", default = "data/matches.csv")
    args = parser.parse_args()

    main(args.db_path, args.out_path, args.max_games if args.max_games > 0 else None)
