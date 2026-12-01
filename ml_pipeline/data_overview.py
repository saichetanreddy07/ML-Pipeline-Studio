import pandas as pd


class DataOverview:

    def __init__(self, file_path):
        self.file_path = file_path
        self.df = self.load_dataset()

    def load_dataset(self):
        """Load the dataset."""
        return pd.read_csv(self.file_path)

    def get_dataset_shape(self):
        """Return dataset shape."""
        return self.df.shape

    def get_dataset_info(self):
        """Return basic dataset information."""
        return {
            "Rows": self.df.shape[0],
            "Columns": self.df.shape[1],
            "Column Names": list(self.df.columns),
        }

    def get_missing_values(self):
        """Return missing values count."""
        return self.df.isnull().sum().to_dict()

    def get_duplicate_count(self):
        """Return duplicate row count."""
        return self.df.duplicated().sum()

    def get_summary_statistics(self):
        """Return summary statistics."""
        return self.df.describe(include="all")

    def validate_target_column(self, target_column):
        """Check whether the selected target column exists."""
        return target_column in self.df.columns

    def generate_overview(self):
        """Return all dataset information."""
        return {
            "DataFrame": self.df,
            "Shape": self.get_dataset_shape(),
            "Dataset Info": self.get_dataset_info(),
            "Missing Values": self.get_missing_values(),
            "Duplicate Rows": self.get_duplicate_count(),
            "Summary Statistics": self.get_summary_statistics(),
        }