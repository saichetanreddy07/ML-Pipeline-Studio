"""Application configuration grouped by workflow feature."""


# Application
APP_NAME = "ML Pipeline Studio"
REPORT_TITLE = "Machine Learning Pipeline Report"
SUPPORTED_FILE_TYPES = ("csv",)
PAGE_ICON = ":material/insights:"
PAGE_LAYOUT = "wide"
INITIAL_SIDEBAR_STATE = "expanded"


# Data Cleaning
IQR_MULTIPLIER = 1.5


# Preprocessing
TEST_SIZE = 0.2
RANDOM_STATE = 42
SCALING_METHOD = "StandardScaler"
ENCODING_METHOD = "OneHotEncoder"
CLASSIFICATION_THRESHOLD = 10


# Model Names
LOGISTIC_REGRESSION = "Logistic Regression"
LINEAR_REGRESSION = "Linear Regression"
KNN = "KNN"
DECISION_TREE = "Decision Tree"
RANDOM_FOREST = "Random Forest"
SVM = "SVM"
SVR_MODEL_NAME = "SVR"
NAIVE_BAYES = "Naive Bayes"
XGBOOST = "XGBoost"

MODEL_DISPLAY_NAMES = {
    KNN: "K-Nearest Neighbors (KNN)",
    SVM: "Support Vector Machine (SVM)",
    SVR_MODEL_NAME: "Support Vector Regressor (SVR)",
}


# Classification
CLASSIFICATION = "Classification"
CLASSIFICATION_MODELS = (
    LOGISTIC_REGRESSION,
    KNN,
    DECISION_TREE,
    RANDOM_FOREST,
    SVM,
    NAIVE_BAYES,
    XGBOOST,
)


# Regression
REGRESSION = "Regression"
REGRESSION_MODELS = (
    LINEAR_REGRESSION,
    KNN,
    DECISION_TREE,
    RANDOM_FOREST,
    SVR_MODEL_NAME,
    XGBOOST,
)


# Model Optimization
NO_OPTIMIZATION = "None"
GRID_SEARCH_CV = "GridSearchCV"
RANDOMIZED_SEARCH_CV = "RandomizedSearchCV"
OPTIMIZATION_METHODS = (
    NO_OPTIMIZATION,
    GRID_SEARCH_CV,
    RANDOMIZED_SEARCH_CV,
)
DEFAULT_OPTIMIZATION_METHOD = NO_OPTIMIZATION
CV_FOLDS = 5
RANDOM_SEARCH_ITERATIONS = 10
OPTIMIZATION_SCORING = {
    CLASSIFICATION: "accuracy",
    REGRESSION: "r2",
}
MODEL_PARAMETER_GRIDS = {
    LOGISTIC_REGRESSION: {
        "C": [0.1, 1, 10],
        "max_iter": [1000],
    },
    KNN: {
        "n_neighbors": [3, 5, 7],
        "weights": ["uniform", "distance"],
    },
    DECISION_TREE: {
        "max_depth": [None, 5, 10],
    },
    RANDOM_FOREST: {
        "n_estimators": [100, 200],
        "max_depth": [None, 10],
    },
    SVM: {
        "C": [0.1, 1, 10],
        "kernel": ["linear", "rbf"],
    },
    NAIVE_BAYES: {
        "var_smoothing": [1e-9, 1e-8],
    },
    XGBOOST: {
        "n_estimators": [100, 200],
        "max_depth": [3, 6],
    },
    LINEAR_REGRESSION: {
        "fit_intercept": [True, False],
    },
    SVR_MODEL_NAME: {
        "C": [0.1, 1, 10],
        "kernel": ["linear", "rbf"],
    },
}


# Pipeline
PIPELINE_STEP_IDS = (
    "upload",
    "overview",
    "eda",
    "cleaning",
    "preprocessing",
    "training",
    "optimization",
    "evaluation",
    "prediction",
)
PIPELINE_STEP_TITLES = (
    "Upload dataset",
    "Data overview",
    "Exploratory data analysis",
    "Data cleaning",
    "Preprocessing",
    "Model training",
    "Model optimization",
    "Model evaluation",
    "Prediction",
)
PIPELINE_STEP_ICONS = (
    ":material/upload_file:",
    ":material/analytics:",
    ":material/monitoring:",
    ":material/cleaning_services:",
    ":material/tune:",
    ":material/smart_toy:",
    ":material/rocket_launch:",
    ":material/assessment:",
    ":material/online_prediction:",
)
