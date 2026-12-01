import pandas as pd

from ml_pipeline.config import IQR_MULTIPLIER
from ml_pipeline.utils import (
    get_categorical_columns,
    get_numerical_columns,
)


class DataCleaning:
    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()

    def remove_duplicates(self):
        """Remove duplicate rows."""
        self.df = self.df.drop_duplicates()
        return self.df

    def handle_missing_values(self):
        """Fill numerical values with the median and categories with the mode."""
        for column in get_numerical_columns(self.df):
            self.df[column] = self.df[column].fillna(
                self.df[column].median()
            )

        for column in get_categorical_columns(self.df):
            modes = self.df[column].mode()
            if not modes.empty:
                self.df[column] = self.df[column].fillna(modes[0])

        return self.df

    def handle_outliers(self):
        """Remove numerical outliers using the IQR method."""
        for column in get_numerical_columns(self.df):
            first_quartile = self.df[column].quantile(0.25)
            third_quartile = self.df[column].quantile(0.75)
            interquartile_range = third_quartile - first_quartile
            lower_limit = first_quartile - IQR_MULTIPLIER * interquartile_range
            upper_limit = third_quartile + IQR_MULTIPLIER * interquartile_range
            self.df = self.df[
                (self.df[column] >= lower_limit)
                & (self.df[column] <= upper_limit)
            ]

        return self.df

    def remove_columns(self, columns):
        """Remove selected columns."""
        self.df = self.df.drop(columns=columns)
        return self.df

    def get_cleaned_data(self):
        """Return the cleaned dataframe."""
        return self.df
