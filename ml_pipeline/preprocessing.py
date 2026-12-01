import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ml_pipeline.config import RANDOM_STATE, TEST_SIZE
from ml_pipeline.utils import (
    detect_problem_type,
    get_categorical_columns,
    get_numerical_columns,
)


class Preprocessing:
    def __init__(self, df: pd.DataFrame, target_column: str):
        self.df = df.copy()
        self.target_column = target_column

    def split_features_target(self):
        """Split the dataset into features and target."""
        X = self.df.drop(columns=self.target_column)
        y = self.df[self.target_column]
        return X, y

    def detect_problem_type(self):
        """Detect whether the problem is classification or regression."""
        return detect_problem_type(self.df[self.target_column])

    def train_test_split_data(self, test_size=TEST_SIZE, random_state=RANDOM_STATE):
        """Split the data into training and testing sets."""
        X, y = self.split_features_target()
        return train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=random_state,
        )

    def preprocess(self, X_train, X_test):
        """Fit preprocessing on training features and transform both splits."""
        numerical_columns = get_numerical_columns(X_train)
        categorical_columns = get_categorical_columns(X_train)
        preprocessor = ColumnTransformer(
            transformers=[
                ("num", StandardScaler(), numerical_columns),
                (
                    "cat",
                    OneHotEncoder(handle_unknown="ignore"),
                    categorical_columns,
                ),
            ]
        )
        X_train_transformed = preprocessor.fit_transform(X_train)
        X_test_transformed = preprocessor.transform(X_test)
        return X_train_transformed, X_test_transformed, preprocessor

    def prepare_data(self):
        """Prepare features, target, train-test splits, and preprocessing."""
        X_train, X_test, y_train, y_test = self.train_test_split_data()
        X_train_transformed, X_test_transformed, preprocessor = self.preprocess(
            X_train,
            X_test,
        )
        return {
            "Problem Type": self.detect_problem_type(),
            "X_train": X_train,
            "X_test": X_test,
            "y_train": y_train,
            "y_test": y_test,
            "X_train_transformed": X_train_transformed,
            "X_test_transformed": X_test_transformed,
            "Preprocessor": preprocessor,
        }
