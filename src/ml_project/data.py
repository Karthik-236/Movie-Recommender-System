from __future__ import annotations

from typing import Tuple

import pandas as pd
from sklearn.datasets import load_breast_cancer


def load_default_dataset() -> Tuple[pd.DataFrame, pd.Series]:
    """Load the Breast Cancer Wisconsin dataset as a Pandas DataFrame/Series.

    Returns
    -------
    X : pd.DataFrame
        Feature matrix with column names.
    y : pd.Series
        Binary target.
    """
    dataset = load_breast_cancer(as_frame=True)
    X = dataset.data
    y = dataset.target
    return X, y


