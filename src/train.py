import json
from argparse import ArgumentParser

import numpy as np
from sklearn.metrics import f1_score, log_loss

from src.data_loader import fetch_games, load_config
from src.experiment import (
    DEVELOPMENT_SEASONS,
    FEATURE_COLUMNS,
    MODELS,
    TUNING_RESULTS_PATH,
    build_features,
)


def main(final: bool = False) -> None:
    tuning_results = load_tuning_results()
    print(f"Параметры из {TUNING_RESULTS_PATH}")
    games_with_features = build_features(fetch_games())

    train_seasons = DEVELOPMENT_SEASONS[:-1]
    val_season = DEVELOPMENT_SEASONS[-1]
    train_mask = games_with_features["SEASON"].isin(train_seasons)
    val_mask = games_with_features["SEASON"] == val_season

    if final:
        # Модель выбрана по среднему LogLoss на валидационных сезонах.
        test_season = load_config()["split"]["test_season"]
        train = games_with_features.loc[train_mask | val_mask]
        test = games_with_features.loc[games_with_features["SEASON"] == test_season]
        test = test.sort_values(["GAME_DATE", "GAME_ID"])

        if test.empty or train["SEASON"].nunique() != len(train_seasons) + 1:
            raise ValueError("В данных есть не все сезоны для финальной оценки.")
        if test["GAME_DATE"].min() <= train["GAME_DATE"].max():
            raise ValueError("Тестовый сезон должен идти после сезонов обучения.")

        y_test = test["HOME_WIN"]
        model_id = tuning_results["best_model"]
        name, build_model = MODELS[model_id]
        params = tuning_results["models"][model_id]["params"]
        model = build_model(**params)
        y_pred, y_proba = evaluate(
            train[FEATURE_COLUMNS], train["HOME_WIN"], test[FEATURE_COLUMNS], model
        )

        print(f"Финальная модель — {name}")
        print(f"Параметры: {format_params(params)}")
        print(f"Обучение {train_seasons[0]} – {val_season} ({len(train)} матчей)")
        print(f"Тест {test_season} ({len(test)} матчей)")
        print(f"Точность: {(y_pred == y_test.to_numpy()).mean():.2%}")
        print(f"F1: {f1_score(y_test, y_pred, pos_label=1):.4f}")
        print(f"LogLoss: {log_loss(y_test, y_proba, labels=[0, 1]):.4f}")

        game = test.iloc[1]
        p_home = y_proba[1]
        print(f"\nПример предматчевого прогноза за {game['GAME_DATE']:%Y-%m-%d}")
        print(f"{game['TEAM_ABBREVIATION_HOME']} (дома) — {p_home:.2%}")
        print(f"{game['TEAM_ABBREVIATION_AWAY']} (в гостях) — {1 - p_home:.2%}")
        return

    experiments = {
        "Логрегрессия (только Эло)": ("logistic", FEATURE_COLUMNS[:1]),
        "Логрегрессия (Эло + форма)": ("logistic", FEATURE_COLUMNS[:2]),
        "Логрегрессия (Эло + форма + отдых)": ("logistic", FEATURE_COLUMNS[:3]),
    }
    for model_id, (name, _) in MODELS.items():
        experiments[f"{name} (все четыре признака)"] = (model_id, FEATURE_COLUMNS)

    y_train = games_with_features.loc[train_mask, "HOME_WIN"]
    y_val = games_with_features.loc[val_mask, "HOME_WIN"]

    print(f"Обучение {train_seasons[0]}–{train_seasons[-1]} ({len(y_train)} матчей)")
    print(f"Валидация {val_season} ({len(y_val)} матчей)")

    #Бейзлайн
    #Всегда выбираем хозяев
    baseline_accuracy = y_val.mean()
    baseline_home_win_prob = y_train.mean()
    baseline_proba = np.full(len(y_val), baseline_home_win_prob)
    baseline_log_loss = log_loss(y_val, baseline_proba, labels=[0, 1])
    print(f"Точность бейслайна: {baseline_accuracy:.2%}")
    print(f"Доля ошибок: {1 - baseline_accuracy:.2%}")
    print(f"LogLoss бейслайна: {baseline_log_loss:.4f}\n")
    results = {"Бейслайн": {"accuracy": baseline_accuracy, "log_loss": baseline_log_loss}}

    #Сравнение моделей
    #Для каждого варианта создаём и обучаем отдельную модель.
    for name, (model_id, feature_columns) in experiments.items():
        X_train = games_with_features.loc[train_mask, feature_columns]
        X_val = games_with_features.loc[val_mask, feature_columns]

        _, build_model = MODELS[model_id]
        params = tuning_results["models"][model_id]["params"]
        model = build_model(**params)
        y_pred, y_proba = evaluate(X_train, y_train, X_val, model)

        correct = y_pred == y_val.to_numpy()
        model_accuracy = correct.mean()
        model_log_loss = log_loss(y_val, y_proba, labels=[0, 1])
        results[name] = {"accuracy": model_accuracy, "log_loss": model_log_loss}
        print(name)
        print(f"Параметры: {format_params(params)}")
        print(f"Точность: {model_accuracy:.2%}")
        print(f"Доля ошибок: {1 - model_accuracy:.2%}")
        print(f"LogLoss: {model_log_loss:.4f}\n")

    best_name = min(results, key=lambda name: results[name]["log_loss"])
    best_result = results[best_name]
    print(f"Лучший результат по LogLoss на валидации {val_season}")
    print(f"{best_name} — LogLoss {best_result['log_loss']:.4f}, accuracy {best_result['accuracy']:.2%}")


def load_tuning_results() -> dict:
    rerun_command = "Выполните poetry run python -m src.tune."
    try:
        results = json.loads(TUNING_RESULTS_PATH.read_text(encoding="utf-8"))
        params_by_model = results["models"]
        valid_results = (
            results["features"] == FEATURE_COLUMNS
            and results["development_seasons"] == DEVELOPMENT_SEASONS
            and results["best_model"] in MODELS
            and all(isinstance(params_by_model[model_id]["params"], dict) for model_id in MODELS)
        )
    except FileNotFoundError:
        raise SystemExit(f"Нет файла {TUNING_RESULTS_PATH}. {rerun_command}") from None
    except (ValueError, KeyError, TypeError):
        valid_results = False

    if not valid_results:
        raise SystemExit(f"Файл {TUNING_RESULTS_PATH} повреждён или устарел. {rerun_command}")
    return results


def format_params(params: dict) -> str:
    return ", ".join(f"{name}={value}" for name, value in params.items())


def evaluate(X_train, y_train, X_val, model):
    model.fit(X_train, y_train)
    y_pred = model.predict(X_val)
    y_proba = model.predict_proba(X_val)[:, 1]
    return y_pred, y_proba

if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--final", action="store_true", help="Оценить выбранную модель на тестовом сезоне")
    main(final=parser.parse_args().final)
