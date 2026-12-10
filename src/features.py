from collections import defaultdict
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
    # Для формы усредняем разницу в счёте за прошлые игры команды (до пяти).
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


def add_rest_features(games: pd.DataFrame) -> pd.DataFrame:
    seasons = games.set_index("GAME_ID")["SEASON"]
    history = build_team_history(games).join(seasons, on="GAME_ID", validate="many_to_one")
    history["GAME_DATE"] = pd.to_datetime(history["GAME_DATE"]).dt.normalize()
    history = history.sort_values(["SEASON", "TEAM", "GAME_DATE"])

    # Между матчами в соседние дни у команды ноль дней отдыха.
    days_since_previous_game = history.groupby(["SEASON", "TEAM"])["GAME_DATE"].diff().dt.days
    history["REST_DAYS"] = days_since_previous_game - 1
    rest = history.pivot(index="GAME_ID", columns="SIDE", values="REST_DAYS")
    rest = rest.reindex(columns=["HOME", "AWAY"])
    rest_diff = (rest["HOME"] - rest["AWAY"]).rename("REST_DIFF")
    return games.join(rest_diff, on="GAME_ID", validate="one_to_one")


def add_score_rating_features(
    games: pd.DataFrame,
    update_rate: float = 0.05,
    home_advantage: float = 3.0,
) -> pd.DataFrame:
    games_by_date = games.sort_values("GAME_DATE", kind="stable")
    ratings = defaultdict(float)
    rating_diffs = []
    columns = ["TEAM_ABBREVIATION_HOME", "TEAM_ABBREVIATION_AWAY", "PTS_HOME", "PTS_AWAY"]
    game_rows = games_by_date[columns].itertuples(index=False, name=None)

    for home, away, home_points, away_points in game_rows:
        # Записываем разницу рейтингов до того, как обновим их по счёту матча.
        rating_diff = ratings[home] - ratings[away]
        rating_diffs.append(rating_diff)

        actual_margin = home_points - away_points
        if pd.notna(actual_margin):
            expected_margin = rating_diff + home_advantage
            update = update_rate * (actual_margin - expected_margin)
            ratings[home] += update
            ratings[away] -= update

    score_rating_diff = pd.Series(
        rating_diffs, index=games_by_date["GAME_ID"], name="SCORE_RATING_DIFF", dtype=float
    )
    return games.join(score_rating_diff, on="GAME_ID", validate="one_to_one")
