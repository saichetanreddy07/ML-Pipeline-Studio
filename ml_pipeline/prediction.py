import pandas as pd

from scipy import sparse
from sklearn.naive_bayes import GaussianNB


class Prediction:
    def __init__(self, model, preprocessor):
        self.model = model
        self.preprocessor = preprocessor

    def predict(self, new_data):
        """Predict using unseen data."""
        transformed_data = self.preprocessor.transform(new_data)
        if isinstance(self.model, GaussianNB) and sparse.issparse(transformed_data):
            transformed_data = transformed_data.toarray()

        predictions = self.model.predict(transformed_data)
        return pd.DataFrame(predictions, columns=["Prediction"])