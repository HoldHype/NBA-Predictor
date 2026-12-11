import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd
from sklearn.model_selection import GridSearchCV

from src.data_loader import fetch_games
from src.experiment import (
    DEVELOPMENT_SEASONS,
    FEATURE_COLUMNS,
    MODELS,
    TUNING_RESULTS_PATH,
    build_features,
)


def main() -> None:
    games = fetch_games()
    games = games.loc[games["SEASON"].isin(DEVELOPMENT_SEASONS)]
    missing_seasons = set(DEVELOPMENT_SEASONS) - set(games["SEASON"])
    if missing_seasons:
        raise ValueError(f"В данных нет сезонов для подбора: {', '.join(sorted(missing_seasons))}")

    games = build_features(games).reset_index(drop=True)

    # Обучение растёт на один сезон, валидация всегда идёт следом.
    folds = []
    validation_seasons = DEVELOPMENT_SEASONS[2:]
    for season_index, val_season in enumerate(validation_seasons, start=2):
        train_seasons = DEVELOPMENT_SEASONS[:season_index]
        train_rows = games.index[games["SEASON"].isin(train_seasons)].to_numpy()
        val_rows = games.index[games["SEASON"] == val_season].to_numpy()
        if games.loc[train_rows, "GAME_DATE"].max() >= games.loc[val_rows, "GAME_DATE"].min():
            raise ValueError(f"Сезон {val_season} должен идти после обучающих сезонов.")
        folds.append((train_rows, val_rows))
        print(
            f"Обучение {train_seasons[0]} – {train_seasons[-1]} ({len(train_rows)} матчей), "
            f"валидация {val_season} ({len(val_rows)} матчей)"
        )

    grids = {
        "logistic": {"model__C": [0.01, 0.1, 1.0, 10.0]},
        "random_forest": {
            "model__n_estimators": [100, 200],
            "model__max_depth": [4, 8],
            "model__min_samples_leaf": [15, 60],
        },
        "catboost": {
            "model__depth": [2, 4],
            "model__learning_rate": [0.03, 0.1],
            "model__iterations": [100, 200, 400],
        },
    }

    best_by_model = {}
    for model_id, (name, build_model) in MODELS.items():
        print(f"\n{name}")
        model = build_model()
        if model_id == "catboost":
            model.set_params(model__thread_count=4)
        search = GridSearchCV(
            model,
            grids[model_id],
            cv=folds,
            scoring={"LogLoss": "neg_log_loss", "Accuracy": "accuracy", "F1": "f1"},
            refit=False,
            error_score="raise",
        )
        search.fit(games[FEATURE_COLUMNS], games["HOME_WIN"])
        results = search.cv_results_

        table = pd.DataFrame(results["params"]).rename(
            columns=lambda name: name.removeprefix("model__")
        )
        for split, season in enumerate(validation_seasons):
            table[f"LogLoss {season}"] = -results[f"split{split}_test_LogLoss"]
        table["Средний LogLoss"] = -results["mean_test_LogLoss"]
        table["Средняя accuracy"] = results["mean_test_Accuracy"]
        table["Средний F1"] = results["mean_test_F1"]
        table = table.sort_values("Средний LogLoss", kind="stable")
        print(table.to_string(index=False, float_format="{:.6f}".format))
        print("Первая строка — минимальный средний LogLoss.")

        best_index = table.index[0]
        best_by_model[model_id] = {
            "params": {
                param.removeprefix("model__"): value
                for param, value in results["params"][best_index].items()
            },
            "mean_log_loss": float(table.iloc[0]["Средний LogLoss"]),
        }

    best_model = min(best_by_model, key=lambda model_id: best_by_model[model_id]["mean_log_loss"])
    save_tuning_results({
        "features": FEATURE_COLUMNS,
        "development_seasons": DEVELOPMENT_SEASONS,
        "validation_seasons": validation_seasons,
        "best_model": best_model,
        "models": best_by_model,
    })
    print(f"\nПобедитель по среднему LogLoss — {MODELS[best_model][0]}.")
    print(f"Параметры сохранены в {TUNING_RESULTS_PATH}.")


def save_tuning_results(results: dict) -> None:
    TUNING_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    # Заменяем файл только после записи всех результатов перебора.
    with NamedTemporaryFile(
        mode="w", dir=TUNING_RESULTS_PATH.parent, encoding="utf-8", delete_on_close=False
    ) as output:
        json.dump(results, output, indent=2, ensure_ascii=False)
        output.write("\n")
        output.close()
        Path(output.name).replace(TUNING_RESULTS_PATH)


if __name__ == "__main__":
    main()
