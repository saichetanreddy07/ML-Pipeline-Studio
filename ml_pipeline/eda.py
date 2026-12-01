import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from ml_pipeline.config import CLASSIFICATION
from ml_pipeline.utils import detect_problem_type


class EDA:
    def __init__(self, df: pd.DataFrame, target_column: str):
        self.df = df.copy()
        self.target_column = target_column
        self.problem_type = self.detect_problem_type()

    def detect_problem_type(self):
        """Detect whether the task is classification or regression."""
        return detect_problem_type(self.df[self.target_column])

    def plot_target_distribution(self):
        """Plot the target distribution."""
        fig, ax = plt.subplots()
        if self.problem_type == CLASSIFICATION:
            self.df[self.target_column].value_counts().plot(
                kind="pie",
                autopct="%1.1f%%",
                ax=ax,
            )
            ax.set_ylabel("")
        else:
            sns.histplot(data=self.df, x=self.target_column, ax=ax)

        ax.set_title("Target Distribution")
        return fig

    def plot_numerical_feature(self, feature_column):
        """Plot a numerical feature against or grouped by the target."""
        fig, ax = plt.subplots()
        if self.problem_type == CLASSIFICATION:
            sns.histplot(
                data=self.df,
                x=feature_column,
                hue=self.target_column,
                ax=ax,
            )
        else:
            sns.scatterplot(
                data=self.df,
                x=feature_column,
                y=self.target_column,
                ax=ax,
            )
        return fig

    def plot_categorical_feature(self, feature_column):
        """Plot counts for a categorical feature."""
        fig, ax = plt.subplots()
        sns.countplot(
            data=self.df,
            x=feature_column,
            hue=self.target_column,
            ax=ax,
        )
        return fig

    def plot_regression_line(self, feature_column):
        """Plot the regression line for a numerical feature."""
        fig, ax = plt.subplots()
        sns.regplot(
            data=self.df,
            x=feature_column,
            y=self.target_column,
            ax=ax,
        )
        return fig
