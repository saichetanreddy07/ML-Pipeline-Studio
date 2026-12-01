from scipy import sparse
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from xgboost import XGBClassifier, XGBRegressor

from ml_pipeline.config import (
    CLASSIFICATION,
    CLASSIFICATION_MODELS,
    DECISION_TREE,
    KNN,
    LINEAR_REGRESSION,
    LOGISTIC_REGRESSION,
    NAIVE_BAYES,
    RANDOM_FOREST,
    REGRESSION_MODELS,
    SVM,
    SVR_MODEL_NAME,
    XGBOOST,
)


class ModelTraining:
    CLASSIFICATION_ESTIMATORS = {
        LOGISTIC_REGRESSION: LogisticRegression(),
        KNN: KNeighborsClassifier(),
        DECISION_TREE: DecisionTreeClassifier(),
        RANDOM_FOREST: RandomForestClassifier(),
        SVM: SVC(),
        NAIVE_BAYES: GaussianNB(),
        XGBOOST: XGBClassifier(),
    }

    REGRESSION_ESTIMATORS = {
        LINEAR_REGRESSION: LinearRegression(),
        KNN: KNeighborsRegressor(),
        DECISION_TREE: DecisionTreeRegressor(),
        RANDOM_FOREST: RandomForestRegressor(),
        SVR_MODEL_NAME: SVR(),
        XGBOOST: XGBRegressor(),
    }

    def __init__(self, X_train, X_test, y_train, y_test, problem_type):
        self.X_train = X_train
        self.X_test = X_test
        self.y_train = y_train
        self.y_test = y_test
        self.problem_type = problem_type

    def get_available_models(self):
        """Return available models."""
        if self.problem_type == CLASSIFICATION:
            return list(CLASSIFICATION_MODELS)
        return list(REGRESSION_MODELS)

    def train_model(self, model_name):
        """Train selected model."""
        if self.problem_type == CLASSIFICATION:
            model = clone(self.CLASSIFICATION_ESTIMATORS[model_name])
        else:
            model = clone(self.REGRESSION_ESTIMATORS[model_name])

        X_train = self.X_train
        X_test = self.X_test
        if isinstance(model, GaussianNB):
            if sparse.issparse(X_train):
                X_train = X_train.toarray()
            if sparse.issparse(X_test):
                X_test = X_test.toarray()

        model.fit(X_train, self.y_train)
        predictions = model.predict(X_test)
        return {
            "Model": model,
            "Predictions": predictions,
            "Model Name": model_name,
        }