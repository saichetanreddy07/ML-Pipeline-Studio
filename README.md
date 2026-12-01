# 🚀 ML Pipeline Studio

**An interactive, no-code Streamlit web application for building, optimizing, evaluating, and documenting end-to-end machine learning workflows.**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.67%2B-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-22C55E?style=for-the-badge)

---

## 📌 Project Overview

**ML Pipeline Studio** is a guided, dark-themed machine learning dashboard built with Python and Streamlit. It transforms a standard tabular CSV dataset into a complete machine learning workflow—from exploratory data analysis and cleaning to model training, hyperparameter tuning, test evaluation, batch prediction, and automated PDF reporting—without writing boilerplate code.

### Who It Is For
- **Students & Beginners** learning how end-to-end machine learning pipelines work in practice.
- **Data Analysts & Practitioners** who want to quickly baseline Classification and Regression models on CSV datasets.
- **Portfolio Reviewers & Recruiters** looking for clean, modular Python ML engineering paired with a polished frontend UI.

### What Problems It Solves
- Eliminates repetitive setup for data profiling, missing-value imputation, outlier filtering, train/test splitting, encoding, and scaling.
- Prevents data leakage by fitting `StandardScaler` and `OneHotEncoder` strictly on the training split.
- Compares **Before vs. After Optimization** test metrics side by side so hyperparameter tuning improvements are immediately clear.
- Automatically compiles results, charts, and metrics into a shareable PDF report.

---

## ✨ Features

- **📂 Dataset Upload**: Upload CSV files, validate non-empty multi-column structure, preview top rows, and select a target column.
- **📊 Data Overview**: View dataset dimensions, missing value counts, duplicate row counts, column data types, unique counts, and summary statistics.
- **📈 Exploratory Data Analysis (EDA)**: Automatically generates target distribution plots, numerical histograms/scatter plots, categorical count plots, and regression line plots.
- **🧹 Data Cleaning**: Interactively remove duplicate rows, impute missing values (median for numerical, mode for categorical), filter outliers via the IQR method (`1.5 × IQR`), or drop unwanted columns.
- **🤖 Automatic Problem Type Detection**: Classifies the task as **Classification** (object target or `<= 10` unique values) or **Regression** automatically.
- **⚙️ Feature & Target Split + Train-Test Split**: Separates features and target, then splits data into **80% training / 20% testing** (`random_state=42`).
- **📏 Standard Scaling & One-Hot Encoding**: Uses `ColumnTransformer` with `StandardScaler` on numerical features and `OneHotEncoder(handle_unknown="ignore")` on categorical features.
- **🧠 Model Training**: Train multiple Classification or Regression algorithms with progress indicators and baseline test metrics.
- **🚀 Hyperparameter Optimization**: Tune models using `GridSearchCV` or `RandomizedSearchCV` (5-fold CV) and inspect **Before vs. After Optimization** metrics side by side.
- **📋 Model Evaluation**: Evaluate Classification (`Accuracy`, `Precision`, `Recall`, `F1 Score`, Confusion Matrix, Classification Report) and Regression (`MAE`, `MSE`, `RMSE`, `R² Score`, Actual vs. Predicted, Residual Distribution).
- **🔮 Prediction on New Data**: Upload an unseen CSV dataset, generate predictions using the fitted preprocessor and final model, preview results, and download as CSV.
- **📄 PDF Report Generation**: Generate a multi-section PDF report with ReportLab, preview it inline, and download `ml_pipeline_report.pdf`.
- **🎨 Interactive Dark-Theme Dashboard**: Fixed left workflow navigator with step gating, completion checkmarks, rounded cards, and session-state persistence across completed steps.

---

## 📸 Screenshots

### Home

*(Add screenshot)*

### Data Overview

*(Add screenshot)*

### Model Training

*(Add screenshot)*

### Evaluation

*(Add screenshot)*

---

## 🗂️ Project Structure

```text
ML Pipeline Studio/
├── .streamlit/
│   └── config.toml                 # Dark theme, typography, borders, and sidebar styling
├── data/
│   ├── raw/
│   │   └── titanic.csv             # Sample CSV dataset included for testing
│   ├── processed/                  # Directory reserved for processed datasets
│   └── predictions/                # Directory reserved for exported prediction files
├── ml_pipeline/
│   ├── __init__.py                 # Package marker
│   ├── config.py                   # App constants, model lists, CV settings, and param grids
│   ├── data_overview.py            # CSV loading, shape, missing values, duplicates, describe()
│   ├── data_cleaning.py            # Deduplication, median/mode imputation, IQR outliers, column drop
│   ├── eda.py                      # Matplotlib & Seaborn EDA plotting methods
│   ├── preprocessing.py            # Train/test split and ColumnTransformer (Scaler + OneHotEncoder)
│   ├── model_training.py           # Classification & Regression estimator training
│   ├── model_optimization.py       # GridSearchCV and RandomizedSearchCV hyperparameter tuning
│   ├── model_evaluation.py         # Scikit-learn evaluation metrics and classification reports
│   ├── prediction.py               # Transform unseen data and generate predictions DataFrame
│   ├── report_generator.py         # ReportLab PDF builder for end-to-end pipeline summaries
│   └── utils.py                    # Problem type detection and numerical/categorical column helpers
├── models/                         # Directory reserved for saved model artifacts
├── reports/                        # Generated PDF reports output directory (gitignored)
├── main.py                         # Streamlit frontend application and 10-step workflow UI
├── requirements.txt                # Python package dependencies
└── README.md                       # Project documentation
```

---

## 🛠️ Technologies Used

| Technology | Purpose |
| :--- | :--- |
| **Python** | Core programming language (`3.12` tested) |
| **Streamlit** | Interactive web UI, sidebar workflow navigation, metrics, and layout |
| **Pandas** | Dataset loading, cleaning, tabular transformations, and CSV export |
| **NumPy** | Numerical array operations and RMSE calculation |
| **Scikit-learn** | Preprocessing (`ColumnTransformer`, `StandardScaler`, `OneHotEncoder`), ML models, CV tuning, and metrics |
| **XGBoost** | Gradient boosted tree models (`XGBClassifier`, `XGBRegressor`) |
| **Matplotlib** | Chart rendering, dark-theme styling, and regression diagnostic plots |
| **Seaborn** | Statistical visualizations (histograms, count plots, scatter plots, regression lines) |
| **ReportLab** | Programmatic multi-page PDF report generation |
| **SciPy** | Sparse matrix checks and dense conversion for `GaussianNB` compatibility |

---

## 🔄 Machine Learning Workflow

The application enforces a structured, prerequisite-gated 10-step pipeline in the left sidebar:

1. **Upload Dataset** — Load a CSV file and choose the target column.
2. **Data Overview** — Inspect row/column counts, missing values, duplicates, schema, and summary statistics.
3. **Exploratory Data Analysis** — Detect problem type and visualize target and feature distributions.
4. **Data Cleaning** — Optionally deduplicate, impute missing values, remove IQR outliers, or drop columns.
5. **Preprocessing** — Split data (80/20) and fit `StandardScaler` + `OneHotEncoder` on the training split.
6. **Model Training** — Select an algorithm and train a baseline model.
7. **Model Optimization** — Run `None`, `GridSearchCV`, or `RandomizedSearchCV` and compare Before vs. After metrics.
8. **Model Evaluation** — Evaluate the final model on the held-out test split with task-specific diagnostics.
9. **Prediction** — Upload unseen CSV data, generate predictions, and export results as CSV.
10. **Report Generator** — Compile, preview inline, and download the complete PDF pipeline report.

---

## 🤖 Supported Models

### Classification

| Model Key | Display / Estimator | Library |
| :--- | :--- | :--- |
| `Logistic Regression` | `LogisticRegression` | Scikit-learn |
| `KNN` | K-Nearest Neighbors (`KNeighborsClassifier`) | Scikit-learn |
| `Decision Tree` | `DecisionTreeClassifier` | Scikit-learn |
| `Random Forest` | `RandomForestClassifier` | Scikit-learn |
| `SVM` | Support Vector Machine (`SVC`) | Scikit-learn |
| `Naive Bayes` | Gaussian Naive Bayes (`GaussianNB`) | Scikit-learn |
| `XGBoost` | `XGBClassifier` | XGBoost |

### Regression

| Model Key | Display / Estimator | Library |
| :--- | :--- | :--- |
| `Linear Regression` | `LinearRegression` | Scikit-learn |
| `KNN` | K-Nearest Neighbors (`KNeighborsRegressor`) | Scikit-learn |
| `Decision Tree` | `DecisionTreeRegressor` | Scikit-learn |
| `Random Forest` | `RandomForestRegressor` | Scikit-learn |
| `SVR` | Support Vector Regressor (`SVR`) | Scikit-learn |
| `XGBoost` | `XGBRegressor` | XGBoost |

---

## ⚡ Hyperparameter Optimization

Step 7 supports three optimization modes configured in `ml_pipeline/config.py` and executed in `ml_pipeline/model_optimization.py`:

- **No Optimization (`None`)**: Skips tuning and retains the baseline trained model.
- **GridSearchCV (`GridSearchCV`)**: Exhaustively searches over the model's predefined parameter grid using **5-fold cross-validation** (`accuracy` for Classification, `r2` for Regression).
- **RandomizedSearchCV (`RandomizedSearchCV`)**: Samples up to **10 parameter combinations** (`random_state=42`) using **5-fold cross-validation**.

<details>
<summary>View predefined hyperparameter grids</summary>

| Model | Parameter Grid |
| :--- | :--- |
| `Logistic Regression` | `C: [0.1, 1, 10]`, `max_iter: [1000]` |
| `KNN` | `n_neighbors: [3, 5, 7]`, `weights: ["uniform", "distance"]` |
| `Decision Tree` | `max_depth: [None, 5, 10]` |
| `Random Forest` | `n_estimators: [100, 200]`, `max_depth: [None, 10]` |
| `SVM` / `SVR` | `C: [0.1, 1, 10]`, `kernel: ["linear", "rbf"]` |
| `Naive Bayes` | `var_smoothing: [1e-9, 1e-8]` |
| `XGBoost` | `n_estimators: [100, 200]`, `max_depth: [3, 6]` |
| `Linear Regression` | `fit_intercept: [True, False]` |

</details>

---

## 💻 Installation

1. **Clone the repository**

```bash
git clone https://github.com/saichetanreddy07/ML-Pipeline-Studio.git
cd "ML-Pipeline-Studio"
```

2. **Create a virtual environment**

```bash
python -m venv .venv
```

3. **Activate the virtual environment**

- **Windows (PowerShell):**
```powershell
.venv\Scripts\Activate.ps1
```

- **macOS / Linux:**
```bash
source .venv/bin/activate
```

4. **Install dependencies**

```bash
pip install -r requirements.txt
```

5. **Run the Streamlit application**

```bash
streamlit run main.py
```

---

## 📖 How to Use

1. **Upload Dataset**: Drag and drop a `.csv` file, pick your **Target column**, and click **Upload Dataset**.
2. **Data Overview**: Review the 4 dataset metric cards (`Rows`, `Columns`, `Missing Values`, `Duplicate Rows`), column profile, and summary statistics, then click **Continue to EDA**.
3. **Exploratory Data Analysis**: Inspect target distribution and interactive feature plots, then click **Continue to Data Cleaning**.
4. **Data Cleaning**: Select cleaning checkboxes (deduplication, missing value imputation, IQR outlier removal) and optional columns to drop, click **Clean Data**, and click **Continue to Preprocessing**.
5. **Preprocessing**: Click **Run Preprocessing** to execute the 80/20 split, scaling, and encoding, then click **Continue to Model Training**.
6. **Model Training**: Select an algorithm from the dropdown and click **Train Model**, then click **Continue to Model Optimization**.
7. **Model Optimization**: Choose `None`, `GridSearchCV`, or `RandomizedSearchCV`, click **Optimize Model**, review the **Before vs. After Optimization** comparison cards, and click **Continue to Model Evaluation**.
8. **Model Evaluation**: Click **Evaluate Model** to view final test metrics and diagnostic visuals, then proceed to **Prediction** or **Report Generator**.
9. **Prediction**: Upload a CSV with the trained feature columns (any target column present is automatically ignored), click **Generate Predictions**, and download `ml_pipeline_predictions.csv`.
10. **Report Generator**: Click **Generate Report** to build the PDF, preview it inside the report card, and click **Download PDF Report**.

---

## 📁 Sample Datasets

A sample dataset is included at `data/raw/titanic.csv` (`891` rows, `12` columns) so you can test every stage of the pipeline immediately:

- **Classification Training Dataset**: Use `data/raw/titanic.csv` with `Survived` as the target column (binary classification).
- **Classification Prediction Dataset**: Upload `data/raw/titanic.csv` (or a slice of it) in Step 9 (**Prediction**) — the app automatically drops the `Survived` target column if present and outputs predicted classes.
- **Regression Training Dataset**: Use `data/raw/titanic.csv` with a continuous numerical column such as `Fare` as the target column (after cleaning missing values).
- **Regression Prediction Dataset**: Upload a CSV containing the same feature columns used during regression training (with or without the target column) in Step 9 to generate continuous predictions.

The `data/processed/` and `data/predictions/` folders are also provided for organizing exported datasets and batch prediction outputs.

---

## 📄 Report Generation

The **Report Generator** (`ml_pipeline/report_generator.py`) uses **ReportLab** to build a structured A4 PDF (`reports/ml_pipeline_report.pdf`) containing:

1. **Cover Page**: Project title, generation timestamp, and detected problem type.
2. **Dataset Overview**: Row/column counts, target column, missing values, duplicate count, and shape.
3. **Data Cleaning Summary**: Duplicates removed, missing-value handling status, IQR outliers removed, dropped columns, and final shape.
4. **Exploratory Data Analysis**: High-resolution embedded PNG charts generated during Step 3.
5. **Preprocessing Summary**: Split ratio, train/test shapes, numerical/categorical feature counts, encoded feature count, scaling method, and encoding method.
6. **Model Training**: Selected model, training status, and train/test sample counts.
7. **Model Optimization**: Optimization technique used, best hyperparameters, and best cross-validation score (or a note if optimization was skipped).
8. **Model Evaluation**: Task-specific metrics, plus Confusion Matrix and Classification Report for classification tasks.
9. **Conclusion**: Final summary table of dataset size, model, optimization method, and headline score.

---

## 🔮 Future Improvements

Planned enhancements for future iterations:

- **MLflow Integration** for experiment tracking and run comparison
- **AutoML** automated multi-model leaderboard and ensembling
- **Feature Importance** visualizations for tree-based and linear models
- **Model Explainability (SHAP / LIME)** for local and global prediction explanations
- **Docker Support** with a containerized `Dockerfile` and `docker-compose.yml`
- **Cloud Deployment** guides for Streamlit Community Cloud, Render, or AWS
- **Model Export (`.pkl`)** to download trained pipelines with `joblib`
- **User Authentication** for multi-user workspaces and saved sessions

---

## 📦 Requirements

- **Python**: `3.10+` (developed and tested on Python `3.12.0`)
- **Dependencies**: Listed in `requirements.txt` (`pandas`, `numpy`, `scikit-learn`, `xgboost`, `matplotlib`, `seaborn`, `joblib`, `streamlit`, `plotly`, `reportlab`)

Install all required packages with:

```bash
pip install -r requirements.txt
```

---

## 👤 Author

**[Your Name]**
- GitHub: [@your-username](https://github.com/your-username)
- LinkedIn: [Your LinkedIn Profile](https://linkedin.com/in/your-profile)
- Email: your.email@example.com

---

## 📜 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.
