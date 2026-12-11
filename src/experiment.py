from pathlib import Path

from src.features import (
    add_elo_features,
    add_form_features,
    add_rest_features,
    add_score_rating_features,
)
from src.models import build_catboost_model, build_logistic_model, build_random_forest_model

DEVELOPMENT_SEASONS = ["2019-20", "2020-21", "2021-22", "2022-23", "2023-24"]
FEATURE_COLUMNS = ["ELO_DIFF", "NET_PTS_DIFF_5", "REST_DIFF", "SCORE_RATING_DIFF"]
TUNING_RESULTS_PATH = Path("data/tuning_results.json")

MODELS = {
    "logistic": ("Логрегрессия", build_logistic_model),
    "random_forest": ("Случайный лес", build_random_forest_model),
    "catboost": ("CatBoost", build_catboost_model),
}


def build_features(games):
    games = games.sort_values("GAME_DATE", kind="stable")
    games = add_form_features(add_elo_features(games))
    games = add_rest_features(games)
    return add_score_rating_features(games)
