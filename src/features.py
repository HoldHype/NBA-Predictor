from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from numba import njit

@njit
def compute_elo_teams(
    home_idx: np.ndarray,
    away_idx: np.ndarray,
    home_win: np.ndarray,
    n_teams: int,
    elo_start: float,
    elo_k: float,
    home_adv: float
) -> Tuple[np.ndarray, np.ndarray]:
    n_games = len(home_idx)
    ratings = np.full(n_teams, elo_start, dtype = np.float64)
    elo_home_before = np.empty(n_games, dtype = np.float64)
    elo_away_before = np.empty(n_games, dtype = np.float64)

    for i in range(n_games):
        h = home_idx[i]
        a = away_idx[i]

        r_h = ratings[h]
        r_a = ratings[a]

        elo_home_before[i] = r_h
        elo_away_before[i] = r_a

        exp_home = 1.0 / (1.0 + 10.0 ** ((r_a - (r_h + home_adv)) / 400.0))
        actual_home = float(home_win[i])

        delta = elo_k * (actual_home - exp_home)
        ratings[h] = r_h + delta
        ratings[a] = r_a - delta

    return elo_home_before, elo_away_before

def add_elo_features(
    df: pd.DataFrame,
    elo_start: float = 1500.0,
    elo_k: float = 20.0,
    home_adv: float = 100.0,
) -> pd.DataFrame:
    df = df.copy()
    all_teams = pd.concat([df['TEAM_ABBREVIATION_HOME'], df['TEAM_ABBREVIATION_AWAY']])
    teams = sorted(all_teams.unique())

    team_to_idx = {}
    for idx, team in enumerate(teams):
        team_to_idx[team] = idx

    home_idx = df['TEAM_ABBREVIATION_HOME'].map(team_to_idx).to_numpy(dtype = np.int64)
    away_idx = df['TEAM_ABBREVIATION_AWAY'].map(team_to_idx).to_numpy(dtype = np.int64)
    home_win = df['HOME_WIN'].to_numpy(dtype = np.int64)

    elo_h, elo_a = compute_elo_teams(
        home_idx=home_idx,
        away_idx=away_idx,
        home_win=home_win,
        n_teams=len(teams),
        elo_start=elo_start,
        elo_k=elo_k,
        home_adv=home_adv,
    )
    df["ELO_HOME"] = elo_h
    df["ELO_AWAY"] = elo_a
    df["ELO_DIFF"] = elo_h - elo_a
    return df


def build_team_history(games: pd.DataFrame) -> pd.DataFrame:
    home_margin = games["PTS_HOME"] - games["PTS_AWAY"]

    home = pd.DataFrame(
        {
            "GAME_ID": games["GAME_ID"],
            "GAME_DATE": games["GAME_DATE"],
            "TEAM": games["TEAM_ABBREVIATION_HOME"],
            "SIDE": "HOME",
            "NET_PTS": home_margin,
        }
    )
    away = pd.DataFrame(
        {
            "GAME_ID": games["GAME_ID"],
            "GAME_DATE": games["GAME_DATE"],
            "TEAM": games["TEAM_ABBREVIATION_AWAY"],
            "SIDE": "AWAY",
            "NET_PTS": -home_margin,
        }
    )

    return pd.concat([home, away], ignore_index=True)


def add_form_features(games: pd.DataFrame) -> pd.DataFrame:
    history = build_team_history(games).sort_values(["TEAM", "GAME_DATE"])
    history["NET_PTS_5"] = history.groupby("TEAM")["NET_PTS"].transform(
        lambda margins: margins.shift(1).rolling(window=5, min_periods=1).mean()
    )

    form = history.pivot(index="GAME_ID", columns="SIDE", values="NET_PTS_5")
    form = form.reindex(columns=["HOME", "AWAY"]).rename(
        columns={"HOME": "NET_PTS_HOME_5", "AWAY": "NET_PTS_AWAY_5"}
    )

    result = games.join(form, on="GAME_ID")
    result["NET_PTS_DIFF_5"] = result["NET_PTS_HOME_5"] - result["NET_PTS_AWAY_5"]
    return result
