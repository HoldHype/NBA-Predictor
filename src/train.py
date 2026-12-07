import pandas as pd
import numpy as np
from src.data_loader import fetch_games
from src.features import add_elo_features, add_form_features
from src.models import build_logistic_model

#baseline
games = fetch_games()
train_seasons = ["2019-20","2020-21","2021-22","2022-23"]
train_mask = games["SEASON"].isin(train_seasons)

y_val = games.loc[games["SEASON"] == "2023-24", "HOME_WIN"]
accuracy = y_val.mean()
print(f"Точность бейслайна: {accuracy:.2%}")
print(f"Доля ошибок: {1 - accuracy:.2%}")

#LogRegression
games_with_features = add_form_features(add_elo_features(games))
features_columns = ["ELO_DIFF", "NET_PTS_DIFF_5"]

X_train = games_with_features.loc[train_mask, features_columns]
y_train = games_with_features.loc[train_mask, "HOME_WIN"]
val_mask = games_with_features["SEASON"] == "2023-24"
X_val = games_with_features.loc[val_mask, features_columns]

model = build_logistic_model()
model.fit(X_train, y_train)
y_pred = model.predict(X_val)

correct = y_pred == y_val.to_numpy()
model_accuracy = correct.mean()
print(f"Точность логрегрессии: {model_accuracy:.2%}")
print(f"Доля ошибок: {1 - model_accuracy:.2%}")




