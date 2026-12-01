from scipy import sparse
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.naive_bayes import GaussianNB

from ml_pipeline.config import (
    CLASSIFICATION,
    CV_FOLDS,
    DEFAULT_OPTIMIZATION_METHOD,
    GRID_SEARCH_CV,
    MODEL_PARAMETER_GRIDS,
    OPTIMIZATION_METHODS,
    RANDOM_SEARCH_ITERATIONS,
    RANDOM_STATE,
    REGRESSION,
    OPTIMIZATION_SCORING,
)


class ModelOptimization:
    def __init__(self, model, model_name, X_train, y_train, problem_type):
        self.model = model
        self.model_name = model_name
        self.X_train = X_train
        self.y_train = y_train
        self.problem_type = problem_type

    def optimize_model(self, method=DEFAULT_OPTIMIZATION_METHOD):
        """Optimize the trained model."""
        if self.problem_type not in {CLASSIFICATION, REGRESSION}:
            raise ValueError(
                f"problem_type must be {CLASSIFICATION} or {REGRESSION}."
            )
        if method not in OPTIMIZATION_METHODS:
            raise ValueError(f"Unsupported optimization method: {method}")

        if method == DEFAULT_OPTIMIZATION_METHOD:
            return {
                "Model": self.model,
                "Best Parameters": None,
                "Best Score": None,
            }

        scoring = OPTIMIZATION_SCORING[self.problem_type]
        parameter_grid = MODEL_PARAMETER_GRIDS[self.model_name]
        if method == GRID_SEARCH_CV:
            search = GridSearchCV(
                estimator=self.model,
                param_grid=parameter_grid,
                cv=CV_FOLDS,
                scoring=scoring,
            )
        else:
            search = RandomizedSearchCV(
                estimator=self.model,
                param_distributions=parameter_grid,
                n_iter=RANDOM_SEARCH_ITERATIONS,
                cv=CV_FOLDS,
                scoring=scoring,
                random_state=RANDOM_STATE,
            )

        X_train = self.X_train
        if isinstance(self.model, GaussianNB) and sparse.issparse(X_train):
            X_train = X_train.toarray()
        search.fit(X_train, self.y_train)
        return {
            "Model": search.best_estimator_,
            "Best Parameters": search.best_params_,
            "Best Score": search.best_score_,
        }