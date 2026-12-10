from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_logistic_model(C: float = 10.0) -> Pipeline:
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(C=C)),
    ])


def build_random_forest_model(
    n_estimators: int = 200,
    max_depth: int = 4,
    min_samples_leaf: int = 60,
) -> Pipeline:
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("model", RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            max_features="sqrt",
            random_state=42,
        )),
    ])


def build_catboost_model(
    depth: int = 2,
    learning_rate: float = 0.03,
    iterations: int = 200,
) -> Pipeline:
    from catboost import CatBoostClassifier

    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("model", CatBoostClassifier(
            depth=depth,
            learning_rate=learning_rate,
            iterations=iterations,
            loss_function="Logloss",
            l2_leaf_reg=3,
            random_seed=42,
            verbose=False,
            allow_writing_files=False,
        )),
    ])
