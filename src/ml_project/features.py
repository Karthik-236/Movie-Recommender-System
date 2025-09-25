from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_preprocess_pipeline(feature_names: list[str] | None = None) -> Pipeline:
    """Create a preprocessing pipeline.

    For this numeric-only dataset, we standardize all features.
    """
    numeric_transformer = Pipeline(steps=[("scaler", StandardScaler())])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, feature_names),
        ],
        remainder="drop",
        n_jobs=None,
    )

    return preprocessor


