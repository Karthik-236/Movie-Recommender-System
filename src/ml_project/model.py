from __future__ import annotations

from typing import Dict, Tuple

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline

from .config import ModelConfig


def _search_space(model_name: str) -> Dict[str, list]:
    if model_name == "random_forest":
        return {
            "model__n_estimators": [100, 300],
            "model__max_depth": [None, 5, 10],
            "model__min_samples_split": [2, 5],
        }
    if model_name == "logistic_regression":
        return {
            "model__C": [0.1, 1.0, 10.0],
            "model__penalty": ["l2"],
            "model__solver": ["lbfgs"],
            "model__max_iter": [1000],
        }
    raise ValueError(f"Unknown model_name: {model_name}")


def _base_estimator(model_config: ModelConfig):
    if model_config.model_name == "random_forest":
        return RandomForestClassifier(
            random_state=model_config.random_state,
            n_jobs=model_config.n_jobs,
            **model_config.hyperparams,
        )
    if model_config.model_name == "logistic_regression":
        return LogisticRegression(
            random_state=model_config.random_state,
            n_jobs=None,
            **model_config.hyperparams,
        )
    raise ValueError(f"Unknown model_name: {model_config.model_name}")


def build_model(preprocessor: Pipeline, model_config: ModelConfig, scoring: str, cv_folds: int, n_jobs: int = -1) -> Tuple[Pipeline, GridSearchCV]:
    base = _base_estimator(model_config)
    pipe = Pipeline(steps=[("preprocess", preprocessor), ("model", base)])
    param_grid = _search_space(model_config.model_name)

    tuner = GridSearchCV(
        estimator=pipe,
        param_grid=param_grid,
        scoring=scoring,
        cv=cv_folds,
        n_jobs=n_jobs,
        refit=True,
        verbose=1,
        return_train_score=False,
    )

    return pipe, tuner


