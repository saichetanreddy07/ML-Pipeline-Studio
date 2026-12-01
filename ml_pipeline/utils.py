import pandas as pd

from ml_pipeline.config import CLASSIFICATION, CLASSIFICATION_THRESHOLD, REGRESSION


def detect_problem_type(target: pd.Series) -> str:
    """Classify a target as categorical or continuous."""
    if target.dtype == "object" or target.nunique() <= CLASSIFICATION_THRESHOLD:
        return CLASSIFICATION
    return REGRESSION


def get_numerical_columns(df: pd.DataFrame):
    """Return numerical column names."""
    return df.select_dtypes(include="number").columns


def get_categorical_columns(df: pd.DataFrame, include_bool=False):
    """Return categorical column names."""
    data_types = ["object", "category"]
    if include_bool:
        data_types.append("bool")
    return df.select_dtypes(include=data_types).columns