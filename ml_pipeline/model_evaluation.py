import numpy as np

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)

from ml_pipeline.config import CLASSIFICATION


class ModelEvaluation:
    def __init__(self, problem_type, y_test, predictions):
        self.problem_type = problem_type
        self.y_test = y_test
        self.predictions = predictions

    def evaluate(self):
        """Evaluate the model and return task-appropriate metrics."""
        if self.problem_type == CLASSIFICATION:
            return {
                "Accuracy": accuracy_score(self.y_test, self.predictions),
                "Precision": precision_score(
                    self.y_test,
                    self.predictions,
                    average="weighted",
                ),
                "Recall": recall_score(
                    self.y_test,
                    self.predictions,
                    average="weighted",
                ),
                "F1 Score": f1_score(
                    self.y_test,
                    self.predictions,
                    average="weighted",
                ),
                "Confusion Matrix": confusion_matrix(
                    self.y_test,
                    self.predictions,
                ),
                "Classification Report": classification_report(
                    self.y_test,
                    self.predictions,
                ),
            }

        mse = mean_squared_error(self.y_test, self.predictions)
        return {
            "MAE": mean_absolute_error(self.y_test, self.predictions),
            "MSE": mse,
            "RMSE": np.sqrt(mse),
            "R2 Score": r2_score(self.y_test, self.predictions),
        }
