from argparse import ArgumentParser

import numpy as np
from sklearn.metrics import log_loss

from src.data_loader import fetch_games, load_config
from src.features import (
    add_elo_features,
    add_form_features,
    add_rest_features,
    add_score_rating_features,
)
from src.models import build_catboost_model, build_logistic_model, build_random_forest_model

def main(final: bool = False) -> None:
    games = fetch_games()

    #Предматчевые признаки
    #Эло — разница рейтингов. Форма — разница в среднем перевесе за 5 игр.
    #Отдых — разница в днях отдыха. Рейтинг по счёту учитывает силу соперника.
    games_with_features = add_form_features(add_elo_features(games))
    games_with_features = add_rest_features(games_with_features)
    games_with_features = add_score_rating_features(games_with_features)

    elo_and_form = ["ELO_DIFF", "NET_PTS_DIFF_5"]
    elo_form_and_rest = [*elo_and_form, "REST_DIFF"]
    all_features = [*elo_form_and_rest, "SCORE_RATING_DIFF"]

    train_seasons = ["2019-20", "2020-21", "2021-22", "2022-23"]
    val_season = "2023-24"
    train_mask = games_with_features["SEASON"].isin(train_seasons)
    val_mask = games_with_features["SEASON"] == val_season

    if final:
        #Лучшая модель на валидационных данных
        test_season = load_config()["split"]["test_season"]
        train = games_with_features.loc[train_mask | val_mask]
        test = games_with_features.loc[games_with_features["SEASON"] == test_season]
        test = test.sort_values(["GAME_DATE", "GAME_ID"])

        if test.empty or train["SEASON"].nunique() != len(train_seasons) + 1:
            raise ValueError("В данных есть не все сезоны для финальной оценки.")
        if test["GAME_DATE"].min() <= train["GAME_DATE"].max():
            raise ValueError("Тестовый сезон должен идти после сезонов обучения.")

        y_test = test["HOME_WIN"]
        model = build_logistic_model(C=10.0)
        y_pred, y_proba = evaluate(train[all_features], train["HOME_WIN"], test[all_features], model)

        print("Финальная модель — логрегрессия (C=10, все четыре признака)")
        print(f"Обучение {train_seasons[0]} – {val_season} ({len(train)} матчей)")
        print(f"Тест {test_season} ({len(test)} матчей)")
        print(f"Точность: {(y_pred == y_test.to_numpy()).mean():.2%}")
        print(f"LogLoss: {log_loss(y_test, y_proba, labels=[0, 1]):.4f}")

        game = test.iloc[1]
        p_home = y_proba[1]
        print(f"\nПример предматчевого прогноза за {game['GAME_DATE']:%Y-%m-%d}")
        print(f"{game['TEAM_ABBREVIATION_HOME']} (дома) — {p_home:.2%}")
        print(f"{game['TEAM_ABBREVIATION_AWAY']} (в гостях) — {1 - p_home:.2%}")
        return

    experiments = {
        "Логрегрессия (только Эло)": (build_logistic_model, ["ELO_DIFF"]),
        "Логрегрессия (Эло + форма)": (build_logistic_model, elo_and_form),
        "Логрегрессия (Эло + форма + отдых)": (build_logistic_model, elo_form_and_rest),
        "Логрегрессия (все четыре признака)": (build_logistic_model, all_features),
        "Случайный лес (все четыре признака)": (build_random_forest_model, all_features),
        "CatBoost (все четыре признака)": (build_catboost_model, all_features),
    }

    y_train = games_with_features.loc[train_mask, "HOME_WIN"]
    y_val = games_with_features.loc[val_mask, "HOME_WIN"]

    print(f"Обучение {train_seasons[0]}–{train_seasons[-1]} ({len(y_train)} матчей)")
    print(f"Валидация {val_season} ({len(y_val)} матчей)")

    #Бейслайн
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
    # Для каждого варианта создаём и обучаем отдельную модель.
    for name, (build_model, feature_columns) in experiments.items():
        X_train = games_with_features.loc[train_mask, feature_columns]
        X_val = games_with_features.loc[val_mask, feature_columns]

        model = build_model()
        y_pred, y_proba = evaluate(X_train, y_train, X_val, model)

        correct = y_pred == y_val.to_numpy()
        model_accuracy = correct.mean()
        model_log_loss = log_loss(y_val, y_proba, labels=[0, 1])
        results[name] = {"accuracy": model_accuracy, "log_loss": model_log_loss}
        print(name)
        print(f"Точность: {model_accuracy:.2%}")
        print(f"Доля ошибок: {1 - model_accuracy:.2%}")
        print(f"LogLoss: {model_log_loss:.4f}\n")

    best_name = min(results, key=lambda name: results[name]["log_loss"])
    best_result = results[best_name]
    print(f"Лучший результат по LogLoss на валидации {val_season}")
    print(f"{best_name} — LogLoss {best_result['log_loss']:.4f}, accuracy {best_result['accuracy']:.2%}")

def evaluate(X_train, y_train, X_val, model):
    model.fit(X_train, y_train)
    y_pred = model.predict(X_val)
    y_proba = model.predict_proba(X_val)[:, 1]
    return y_pred, y_proba

if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--final", action="store_true", help="Оценить выбранную модель на тестовом сезоне")
    main(final=parser.parse_args().final)
