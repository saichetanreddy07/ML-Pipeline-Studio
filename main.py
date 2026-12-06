from __future__ import annotations

from datetime import datetime
from hashlib import sha256
from io import BytesIO, StringIO
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from ml_pipeline.config import (
    APP_NAME,
    CLASSIFICATION,
    DEFAULT_OPTIMIZATION_METHOD,
    ENCODING_METHOD,
    INITIAL_SIDEBAR_STATE,
    MODEL_DISPLAY_NAMES,
    OPTIMIZATION_METHODS,
    PAGE_ICON,
    PAGE_LAYOUT,
    REPORT_TITLE,
    SCALING_METHOD,
    SUPPORTED_FILE_TYPES,
)
from ml_pipeline.data_cleaning import DataCleaning
from ml_pipeline.data_overview import DataOverview
from ml_pipeline.eda import EDA
from ml_pipeline.model_evaluation import ModelEvaluation
from ml_pipeline.model_optimization import ModelOptimization
from ml_pipeline.model_training import ModelTraining
from ml_pipeline.prediction import Prediction
from ml_pipeline.preprocessing import Preprocessing
from ml_pipeline.report_generator import ReportGenerator
from ml_pipeline.utils import get_categorical_columns, get_numerical_columns

st.set_page_config(
    page_title=APP_NAME,
    page_icon=PAGE_ICON,
    layout=PAGE_LAYOUT,
    initial_sidebar_state=INITIAL_SIDEBAR_STATE,
)

PIPELINE_STEPS: tuple[dict[str, str], ...] = (
    {
        "id": "upload",
        "title": "Upload Dataset",
        "icon": ":material/upload_file:",
        "description": "Import a CSV dataset and select the target column to predict.",
    },
    {
        "id": "overview",
        "title": "Data Overview",
        "icon": ":material/analytics:",
        "description": "Review dimensions, missing values, duplicates, schema, and statistics.",
    },
    {
        "id": "eda",
        "title": "Exploratory Data Analysis",
        "icon": ":material/monitoring:",
        "description": "Explore target balance and feature relationships across your dataset.",
    },
    {
        "id": "cleaning",
        "title": "Data Cleaning",
        "icon": ":material/cleaning_services:",
        "description": "Deduplicate rows, impute missing values, handle outliers, and drop columns.",
    },
    {
        "id": "preprocessing",
        "title": "Preprocessing",
        "icon": ":material/tune:",
        "description": "Split train/test sets and apply encoding and feature scaling.",
    },
    {
        "id": "training",
        "title": "Model Training",
        "icon": ":material/smart_toy:",
        "description": "Choose an algorithm and train a baseline machine learning model.",
    },
    {
        "id": "optimization",
        "title": "Model Optimization",
        "icon": ":material/rocket_launch:",
        "description": "Tune hyperparameters and compare before vs. after performance.",
    },
    {
        "id": "evaluation",
        "title": "Model Evaluation",
        "icon": ":material/assessment:",
        "description": "Inspect held-out test metrics, error distributions, and diagnostics.",
    },
    {
        "id": "prediction",
        "title": "Prediction",
        "icon": ":material/online_prediction:",
        "description": "Score new unseen CSV records and download batch predictions.",
    },
    {
        "id": "report",
        "title": "Report Generator",
        "icon": ":material/description:",
        "description": "Compile, preview, and download a PDF summary of the entire pipeline.",
    },
)

STEP_INDEX_BY_ID = {step["id"]: idx for idx, step in enumerate(PIPELINE_STEPS)}
REPORTS_DIR = Path("reports")
REPORT_FILE_PATH = REPORTS_DIR / "ml_pipeline_report.pdf"


def _validate_pdf_bytes(pdf_bytes: bytes) -> None:
    if not pdf_bytes:
        raise ValueError("The generated PDF is empty.")
    if (
        not pdf_bytes.startswith(b"%PDF-")
        or b"%%EOF" not in pdf_bytes[-1024:]
    ):
        raise ValueError("The generated file is not a valid PDF.")


def _format_report_metric(value: Any) -> str:
    return "N/A" if value is None else f"{float(value):.4f}"


def inject_custom_css() -> None:
    """Apply modern dark AI dashboard styling across sidebar, cards, metrics, and buttons."""
    st.html(
        """
        <style>
        :root {
            --bg-primary: #0E1117;
            --bg-card: #1A1D24;
            --bg-card-hover: #1F232C;
            --bg-sidebar: #11141B;
            --border-subtle: #2D3139;
            --accent-blue: #3B82F6;
            --accent-blue-hover: #2563EB;
            --accent-success: #22C55E;
            --accent-warning: #F59E0B;
            --accent-error: #EF4444;
            --text-primary: #FAFAFA;
            --text-muted: #94A3B8;
        }

        html, body, [class*="stApp"] {
            background-color: var(--bg-primary);
            color: var(--text-primary);
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
            -webkit-font-smoothing: antialiased;
        }

        /* Keep sidebar fixed and clean while main content scrolls */
        [data-testid="stSidebar"] {
            background-color: var(--bg-sidebar);
            border-right: 1px solid var(--border-subtle);
            position: sticky;
            top: 0;
            height: 100vh;
        }

        [data-testid="stSidebar"] > div:first-child {
            height: 100vh;
            overflow-y: auto;
        }

        /* Sidebar workflow step buttons */
        [class*="st-key-nav_step_"] {
            margin-bottom: 0.22rem;
        }

        [class*="st-key-nav_step_"] button {
            width: 100%;
            justify-content: flex-start !important;
            text-align: left !important;
            border-radius: 10px !important;
            padding: 0.56rem 0.85rem !important;
            min-height: 2.5rem !important;
            font-size: 0.88rem !important;
            font-weight: 500 !important;
            border: 1px solid transparent !important;
            background-color: transparent !important;
            color: #CBD5E1 !important;
            transition: all 0.18s ease !important;
            box-shadow: none !important;
        }

        [class*="st-key-nav_step_"] button:hover:not(:disabled) {
            background-color: rgba(59, 130, 246, 0.10) !important;
            border-color: rgba(59, 130, 246, 0.35) !important;
            color: var(--text-primary) !important;
            transform: translateX(2px);
        }

        [class*="st-key-nav_step_"] button[kind="primary"] {
            background: linear-gradient(90deg, rgba(59, 130, 246, 0.22), rgba(59, 130, 246, 0.10)) !important;
            border: 1px solid rgba(59, 130, 246, 0.65) !important;
            color: var(--text-primary) !important;
            font-weight: 600 !important;
            box-shadow: 0 2px 12px rgba(59, 130, 246, 0.18) !important;
        }

        [class*="st-key-nav_step_"] button:disabled {
            opacity: 0.38 !important;
            cursor: not-allowed !important;
            color: #64748B !important;
            background-color: transparent !important;
            border-color: transparent !important;
        }

        /* Main dashboard cards */
        [class*="st-key-card_"] {
            background-color: var(--bg-card) !important;
            border: 1px solid var(--border-subtle) !important;
            border-radius: 14px !important;
            padding: 1.3rem 1.45rem !important;
            box-shadow: 0 8px 24px rgba(0, 0, 0, 0.28) !important;
            transition: border-color 0.2s ease, box-shadow 0.2s ease !important;
            margin-bottom: 0.65rem;
        }

        [class*="st-key-card_"]:hover {
            border-color: #3A404D !important;
        }

        [class*="st-key-card_header"] {
            background: linear-gradient(135deg, #1A1D24 0%, #141923 100%) !important;
            border: 1px solid var(--border-subtle) !important;
            box-shadow: 0 10px 28px rgba(0, 0, 0, 0.34) !important;
        }

        /* Metric cards */
        [data-testid="stMetric"] {
            background-color: var(--bg-card) !important;
            border: 1px solid var(--border-subtle) !important;
            border-radius: 12px !important;
            padding: 0.95rem 1.1rem !important;
            box-shadow: 0 4px 14px rgba(0, 0, 0, 0.22) !important;
            transition: border-color 0.18s ease, transform 0.18s ease !important;
        }

        [data-testid="stMetric"]:hover {
            border-color: rgba(59, 130, 246, 0.48) !important;
            transform: translateY(-1px);
        }

        [data-testid="stMetricLabel"] {
            color: var(--text-muted) !important;
            font-size: 0.92rem !important;
            font-weight: 500 !important;
            white-space: normal !important;
            overflow: visible !important;
            text-overflow: unset !important;
        }

        [data-testid="stMetricValue"] {
            color: var(--text-primary) !important;
            font-size: clamp(1.5rem, 2vw, 1.95rem) !important;
            font-weight: 700 !important;
            font-variant-numeric: tabular-nums;
            white-space: normal !important;
            overflow: visible !important;
            text-overflow: unset !important;
        }

        /* Before vs. After optimization comparison cards */
        .opt-panel-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 0.6rem 0.9rem;
            margin-bottom: 0.85rem;
            border-radius: 10px;
            background: #141821;
            border: 1px solid var(--border-subtle);
            font-size: 0.98rem;
            font-weight: 600;
            color: var(--text-primary);
        }

        .opt-panel-tag {
            font-size: 0.75rem;
            font-weight: 600;
            padding: 0.18rem 0.55rem;
            border-radius: 999px;
            letter-spacing: 0.02em;
        }

        .opt-panel-tag-before {
            color: #CBD5E1;
            background: rgba(148, 163, 184, 0.14);
            border: 1px solid rgba(148, 163, 184, 0.3);
        }

        .opt-panel-tag-after {
            color: #93C5FD;
            background: rgba(59, 130, 246, 0.16);
            border: 1px solid rgba(59, 130, 246, 0.38);
        }

        .opt-compare-grid {
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 0.9rem;
            width: 100%;
        }

        @media (max-width: 960px) {
            .opt-compare-grid {
                grid-template-columns: 1fr;
            }
        }

        .opt-metric-card {
            background-color: #141821;
            border: 1px solid var(--border-subtle);
            border-radius: 12px;
            padding: 1.15rem 0.95rem;
            min-height: 148px;
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            text-align: center;
            gap: 0.45rem;
            box-shadow: 0 4px 14px rgba(0, 0, 0, 0.22);
            transition: border-color 0.18s ease, transform 0.18s ease;
        }

        .opt-metric-card:hover {
            border-color: rgba(59, 130, 246, 0.55);
            transform: translateY(-1px);
        }

        .opt-metric-label {
            font-size: 0.95rem;
            font-weight: 600;
            color: #CBD5E1;
            line-height: 1.3;
            white-space: normal;
            overflow: visible;
            text-overflow: clip;
        }

        .opt-metric-value {
            font-size: clamp(1.75rem, 2.1vw, 2.1rem);
            font-weight: 700;
            color: #FAFAFA;
            line-height: 1.15;
            font-variant-numeric: tabular-nums;
            letter-spacing: -0.02em;
            white-space: nowrap;
            overflow: visible;
            text-overflow: clip;
        }

        .opt-metric-value-compact {
            font-size: clamp(1.45rem, 1.75vw, 1.75rem);
        }

        .opt-metric-delta {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            gap: 0.35rem;
            font-size: 0.84rem;
            font-weight: 600;
            padding: 0.22rem 0.65rem;
            border-radius: 999px;
            white-space: nowrap;
        }

        .opt-delta-improved {
            color: #4ADE80;
            background: rgba(34, 197, 94, 0.14);
            border: 1px solid rgba(34, 197, 94, 0.32);
        }

        .opt-delta-worsened {
            color: #F87171;
            background: rgba(239, 68, 68, 0.14);
            border: 1px solid rgba(239, 68, 68, 0.32);
        }

        .opt-delta-neutral {
            color: #CBD5E1;
            background: rgba(148, 163, 184, 0.12);
            border: 1px solid rgba(148, 163, 184, 0.28);
        }

        .opt-delta-baseline {
            color: #94A3B8;
            background: rgba(148, 163, 184, 0.08);
            border: 1px solid rgba(45, 49, 57, 0.9);
        }

        /* Action buttons */
        .stButton > button,
        .stDownloadButton > button {
            border-radius: 10px !important;
            min-height: 2.65rem !important;
            font-weight: 600 !important;
            font-size: 0.9rem !important;
            transition: all 0.18s ease !important;
        }

        .stButton > button[kind="primary"],
        .stDownloadButton > button[kind="primary"] {
            background-color: var(--accent-blue) !important;
            border: 1px solid var(--accent-blue) !important;
            color: #FFFFFF !important;
            box-shadow: 0 4px 14px rgba(59, 130, 246, 0.25) !important;
        }

        .stButton > button[kind="primary"]:hover:not(:disabled),
        .stDownloadButton > button[kind="primary"]:hover:not(:disabled) {
            background-color: var(--accent-blue-hover) !important;
            border-color: var(--accent-blue-hover) !important;
            box-shadow: 0 6px 18px rgba(59, 130, 246, 0.38) !important;
            transform: translateY(-1px);
        }

        .stButton > button[kind="secondary"],
        .stDownloadButton > button[kind="secondary"] {
            background-color: #212530 !important;
            border: 1px solid var(--border-subtle) !important;
            color: var(--text-primary) !important;
        }

        .stButton > button[kind="secondary"]:hover:not(:disabled),
        .stDownloadButton > button[kind="secondary"]:hover:not(:disabled) {
            background-color: #282D3A !important;
            border-color: rgba(59, 130, 246, 0.55) !important;
        }

        /* Inputs, upload dropzone, and data frames */
        [data-testid="stFileUploaderDropzone"] {
            background-color: #14171F !important;
            border: 1.5px dashed #333945 !important;
            border-radius: 12px !important;
            transition: border-color 0.2s ease !important;
        }

        [data-testid="stFileUploaderDropzone"]:hover {
            border-color: var(--accent-blue) !important;
        }

        [data-testid="stDataFrame"] {
            border: 1px solid var(--border-subtle) !important;
            border-radius: 10px !important;
            overflow: hidden !important;
        }

        [data-testid="stProgress"] > div > div > div > div {
            background: linear-gradient(90deg, #3B82F6, #60A5FA) !important;
            border-radius: 999px !important;
        }

        [data-testid="stAlert"] {
            border-radius: 12px !important;
        }

        .studio-badge {
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            padding: 0.28rem 0.72rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            letter-spacing: 0.02em;
            background: rgba(59, 130, 246, 0.14);
            color: #93C5FD;
            border: 1px solid rgba(59, 130, 246, 0.35);
        }

        .studio-subtitle {
            color: #94A3B8;
            font-size: 0.94rem;
            margin: 0.25rem 0 0.65rem 0;
            line-height: 1.45;
        }
        </style>
        """
    )


@st.cache_data(show_spinner=False)
def load_overview(file_content: bytes) -> dict[str, Any]:
    """Parse an uploaded CSV through the DataOverview backend."""
    overview = DataOverview(BytesIO(file_content))
    return overview.generate_overview()


def initialize_session_state() -> None:
    """Ensure required session state keys exist with safe defaults."""
    defaults: tuple[tuple[str, Any], ...] = (
        ("active_step", 0),
        ("completed_steps", []),
        ("upload_error", ""),
        ("cleaning_operations", []),
        ("saved_optimization_method", DEFAULT_OPTIMIZATION_METHOD),
    )
    for key, value in defaults:
        st.session_state.setdefault(key, value)


def invalidate_downstream_from(step_id: str) -> None:
    """Clear artifacts produced after `step_id` when an upstream stage changes."""
    clear_map: dict[str, tuple[str, ...]] = {
        "upload": (
            "raw_df",
            "target_column",
            "overview_results",
            "problem_type",
            "eda_figures",
            "cleaned_df",
            "cleaning_original_shape",
            "cleaning_summary",
            "preprocessing_summary",
            "preprocessing_results",
            "preprocessor",
            "trained_model",
            "model_info",
            "training_predictions",
            "baseline_evaluation",
            "model_name",
            "saved_selected_model_name",
            "optimization_results",
            "optimization_method_used",
            "optimized_model",
            "optimized_evaluation",
            "evaluation_results",
            "evaluation_predictions",
            "new_predictions",
            "prediction_source",
            "report_pdf",
            "report_generated_at",
        ),
        "cleaning": (
            "preprocessing_summary",
            "preprocessing_results",
            "preprocessor",
            "trained_model",
            "model_info",
            "training_predictions",
            "baseline_evaluation",
            "model_name",
            "saved_selected_model_name",
            "optimization_results",
            "optimization_method_used",
            "optimized_model",
            "optimized_evaluation",
            "evaluation_results",
            "evaluation_predictions",
            "new_predictions",
            "prediction_source",
            "report_pdf",
            "report_generated_at",
        ),
        "preprocessing": (
            "trained_model",
            "model_info",
            "training_predictions",
            "baseline_evaluation",
            "model_name",
            "saved_selected_model_name",
            "optimization_results",
            "optimization_method_used",
            "optimized_model",
            "optimized_evaluation",
            "evaluation_results",
            "evaluation_predictions",
            "new_predictions",
            "prediction_source",
            "report_pdf",
            "report_generated_at",
        ),
        "training": (
            "optimization_results",
            "optimization_method_used",
            "optimized_model",
            "optimized_evaluation",
            "evaluation_results",
            "evaluation_predictions",
            "new_predictions",
            "prediction_source",
            "report_pdf",
            "report_generated_at",
        ),
        "optimization": (
            "evaluation_results",
            "evaluation_predictions",
            "new_predictions",
            "prediction_source",
            "report_pdf",
            "report_generated_at",
        ),
        "evaluation": (
            "new_predictions",
            "prediction_source",
            "report_pdf",
            "report_generated_at",
        ),
    }
    for key in clear_map.get(step_id, ()):
        st.session_state.pop(key, None)

    if step_id in STEP_INDEX_BY_ID:
        cutoff = STEP_INDEX_BY_ID[step_id]
        st.session_state["completed_steps"] = [
            step["id"]
            for idx, step in enumerate(PIPELINE_STEPS)
            if idx <= cutoff and step["id"] in st.session_state.get("completed_steps", [])
        ]


def clear_pipeline_state() -> None:
    """Clear results that depend on the previously uploaded dataset."""
    for key in (
        "candidate_df",
        "candidate_overview",
        "candidate_name",
        "upload_target",
        "upload_signature",
        "saved_eda_class_numeric",
        "saved_eda_class_category",
        "saved_eda_reg_numeric",
    ):
        st.session_state.pop(key, None)
    invalidate_downstream_from("upload")
    st.session_state["completed_steps"] = []
    st.session_state["cleaning_operations"] = []


def handle_upload_change() -> None:
    """Load a new dataset and invalidate downstream results."""
    uploaded_file = st.session_state.get("dataset_upload")
    if uploaded_file is None:
        return

    content = uploaded_file.getvalue()
    signature = sha256(content).hexdigest()
    if signature == st.session_state.get("upload_signature"):
        return

    clear_pipeline_state()
    st.session_state["upload_signature"] = signature
    st.session_state["candidate_name"] = uploaded_file.name
    st.session_state["active_step"] = 0
    try:
        overview_results = load_overview(content)
        candidate_df = overview_results["DataFrame"]
        if candidate_df.empty:
            raise ValueError("The uploaded CSV contains no rows.")
        if len(candidate_df.columns) < 2:
            raise ValueError("The CSV must contain at least two columns.")
    except (pd.errors.ParserError, UnicodeDecodeError, ValueError, OSError) as error:
        st.session_state["upload_error"] = str(error)
        return

    st.session_state["candidate_df"] = candidate_df
    st.session_state["candidate_overview"] = overview_results
    st.session_state["upload_target"] = candidate_df.columns[0]
    st.session_state["upload_error"] = ""


def mark_step_completed(step_id: str) -> None:
    """Mark a workflow step completed in canonical pipeline order."""
    completed = set(st.session_state.get("completed_steps", []))
    completed.add(step_id)
    st.session_state["completed_steps"] = [
        step["id"] for step in PIPELINE_STEPS if step["id"] in completed
    ]


def complete_step(step_id: str, next_step: int) -> None:
    """Mark the current step complete and navigate to `next_step`."""
    mark_step_completed(step_id)
    st.session_state["active_step"] = next_step


def navigate_to_step(step_index: int) -> None:
    """Switch active pipeline view without clearing session results."""
    st.session_state["active_step"] = step_index


def continue_from_upload() -> None:
    """Commit the selected dataset and target to the workflow state."""
    candidate_df = st.session_state.get("candidate_df")
    target_column = st.session_state.get("upload_target") or st.session_state.get(
        "target_column"
    )
    if candidate_df is None or target_column not in candidate_df.columns:
        st.session_state["upload_error"] = "Upload a CSV and select a target column."
        return

    target_changed = st.session_state.get("target_column") != target_column
    already_committed = "raw_df" in st.session_state
    if target_changed or not already_committed:
        invalidate_downstream_from("upload")

    st.session_state["raw_df"] = candidate_df.copy()
    st.session_state["target_column"] = target_column
    st.session_state["overview_results"] = st.session_state["candidate_overview"]
    st.session_state["upload_error"] = ""
    complete_step("upload", 1)


def is_step_unlocked(step_index: int) -> bool:
    """Return True when all prerequisite steps for `step_index` are satisfied."""
    completed = set(st.session_state.get("completed_steps", []))
    prerequisites: dict[int, bool] = {
        0: True,
        1: "upload" in completed and "raw_df" in st.session_state,
        2: "overview" in completed and "raw_df" in st.session_state,
        3: "eda" in completed and "raw_df" in st.session_state,
        4: "cleaning" in completed and "cleaned_df" in st.session_state,
        5: "preprocessing" in completed and "preprocessing_results" in st.session_state,
        6: "training" in completed and "trained_model" in st.session_state,
        7: "optimization" in completed and "optimized_model" in st.session_state,
        8: "evaluation" in completed and "evaluation_results" in st.session_state,
        9: "evaluation" in completed and "evaluation_results" in st.session_state,
    }
    return prerequisites.get(step_index, False)


def render_card_header(icon: str, title: str, description: str) -> None:
    """Render a consistent card heading with icon and concise description."""
    st.subheader(title, icon=icon)
    st.caption(description)


def style_dark_figure(figure: plt.Figure) -> plt.Figure:
    """Apply dark dashboard styling and uniform dimensions to a Matplotlib figure."""
    figure.set_size_inches(6.4, 4.0)
    figure.patch.set_facecolor("#1A1D24")
    for ax in figure.get_axes():
        ax.set_facecolor("#141821")
        ax.title.set_color("#FAFAFA")
        ax.title.set_fontsize(11)
        ax.title.set_fontweight("semibold")
        ax.xaxis.label.set_color("#CBD5E1")
        ax.yaxis.label.set_color("#CBD5E1")
        ax.tick_params(colors="#94A3B8", labelsize=9)
        for spine_name in ("top", "right"):
            if spine_name in ax.spines:
                ax.spines[spine_name].set_visible(False)
        for spine_name in ("bottom", "left"):
            if spine_name in ax.spines:
                ax.spines[spine_name].set_color("#2D3139")
        ax.grid(color="#262B36", linestyle="--", linewidth=0.6, alpha=0.7)
        for text in ax.texts:
            text.set_color("#FAFAFA")
        legend = ax.get_legend()
        if legend is not None:
            legend.get_frame().set_facecolor("#1A1D24")
            legend.get_frame().set_edgecolor("#2D3139")
            for legend_text in legend.get_texts():
                legend_text.set_color("#E2E8F0")
            if legend.get_title() is not None:
                legend.get_title().set_color("#FAFAFA")
    figure.tight_layout(pad=1.2)
    return figure


def show_figure(figure: plt.Figure, alt: str) -> None:
    """Render a dark-styled Matplotlib chart inside Streamlit and close its pyplot handle."""
    style_dark_figure(figure)
    st.pyplot(figure, width="stretch", alt=alt)
    plt.close(figure)


def render_dataset_metrics(df: pd.DataFrame, duplicate_count: int | None = None) -> None:
    """Display Rows, Columns, Missing Values, and Duplicate Rows in four metric cards."""
    missing_values = int(df.isna().sum().sum())
    duplicates = int(df.duplicated().sum()) if duplicate_count is None else int(duplicate_count)
    cols = st.columns(4, gap="medium")
    cols[0].metric(
        "Rows",
        f"{df.shape[0]:,}",
        icon=":material/table_rows:",
        border=True,
        height="stretch",
    )
    cols[1].metric(
        "Columns",
        f"{df.shape[1]:,}",
        icon=":material/view_column:",
        border=True,
        height="stretch",
    )
    cols[2].metric(
        "Missing Values",
        f"{missing_values:,}",
        icon=":material/warning:",
        border=True,
        height="stretch",
    )
    cols[3].metric(
        "Duplicate Rows",
        f"{duplicates:,}",
        icon=":material/content_copy:",
        border=True,
        height="stretch",
    )


def _get_evaluation_metric_spec(
    problem_type: str,
) -> tuple[tuple[str, str, str, bool], ...]:
    """Return `(display_label, metric_key, icon, higher_is_better)` tuples for a task."""
    if problem_type == CLASSIFICATION:
        return (
            ("Accuracy", "Accuracy", ":material/check_circle:", True),
            ("Precision", "Precision", ":material/precision_manufacturing:", True),
            ("Recall", "Recall", ":material/radar:", True),
            ("F1 Score", "F1 Score", ":material/balance:", True),
        )
    return (
        ("MAE", "MAE", ":material/straighten:", False),
        ("MSE", "MSE", ":material/square_foot:", False),
        ("RMSE", "RMSE", ":material/show_chart:", False),
        ("R² Score", "R2 Score", ":material/ssid_chart:", True),
    )


def render_evaluation_metric_row(
    problem_type: str,
    metrics: dict[str, Any],
    baseline_metrics: dict[str, Any] | None = None,
) -> None:
    """Render 4 task-appropriate st.metric cards formatted to 4 decimal places."""
    spec = _get_evaluation_metric_spec(problem_type)
    columns = st.columns(4, gap="medium")
    for col, (label, key, icon, higher_is_better) in zip(columns, spec):
        value = float(metrics[key])
        delta_text: str | None = None
        if baseline_metrics is not None and key in baseline_metrics:
            diff = value - float(baseline_metrics[key])
            delta_text = f"{diff:+.4f}"
        col.metric(
            label,
            f"{value:.4f}",
            delta=delta_text,
            delta_color="normal" if higher_is_better else "inverse",
            icon=icon,
            border=True,
            height="stretch",
        )


def render_optimization_comparison_panel(
    title: str,
    tag_text: str,
    tag_variant: str,
    problem_type: str,
    metrics: dict[str, Any],
    baseline_metrics: dict[str, Any] | None = None,
) -> None:
    """Render a responsive 2x2 grid of non-truncating 4-decimal optimization metric cards."""
    spec = _get_evaluation_metric_spec(problem_type)
    cards_html: list[str] = []

    for label, key, _icon, higher_is_better in spec:
        value = float(metrics[key])
        formatted_value = f"{value:.4f}"
        value_classes = (
            "opt-metric-value opt-metric-value-compact"
            if len(formatted_value) > 9
            else "opt-metric-value"
        )

        if baseline_metrics is None or key not in baseline_metrics:
            delta_html = (
                "<span class='opt-metric-delta opt-delta-baseline'>"
                "Baseline Score"
                "</span>"
            )
        else:
            diff = value - float(baseline_metrics[key])
            if f"{abs(diff):.4f}" == "0.0000":
                delta_html = (
                    "<span class='opt-metric-delta opt-delta-neutral'>"
                    "&#9898; No Change"
                    "</span>"
                )
            else:
                improved = diff > 0 if higher_is_better else diff < 0
                if improved:
                    delta_html = (
                        "<span class='opt-metric-delta opt-delta-improved'>"
                        f"&#128994; {diff:+.4f}"
                        "</span>"
                    )
                else:
                    delta_html = (
                        "<span class='opt-metric-delta opt-delta-worsened'>"
                        f"&#128308; {diff:+.4f}"
                        "</span>"
                    )

        cards_html.append(
            f"<div class='opt-metric-card'>"
            f"<div class='opt-metric-label'>{label}</div>"
            f"<div class='{value_classes}'>{formatted_value}</div>"
            f"{delta_html}"
            f"</div>"
        )

    tag_class = (
        "opt-panel-tag opt-panel-tag-after"
        if tag_variant == "after"
        else "opt-panel-tag opt-panel-tag-before"
    )
    panel_html = (
        f"<div class='opt-panel-header'>"
        f"<span>{title}</span>"
        f"<span class='{tag_class}'>{tag_text}</span>"
        f"</div>"
        f"<div class='opt-compare-grid'>{''.join(cards_html)}</div>"
    )
    st.html(panel_html)


def render_sidebar(active_step: int) -> None:
    """Render the fixed left workflow navigator with completion badges and step gating."""
    completed = set(st.session_state.get("completed_steps", []))
    with st.sidebar:
        st.markdown("### :material/insights: ML Pipeline Studio")
        st.caption("Workflow Navigator")
        st.space("xsmall")

        for idx, step in enumerate(PIPELINE_STEPS):
            is_active = idx == active_step
            is_done = step["id"] in completed
            unlocked = is_step_unlocked(idx)
            label = (
                f"{step['title']}  :green[:material/check_circle:]"
                if is_done
                else step["title"]
            )
            st.button(
                label,
                key=f"nav_step_{idx}",
                icon=step["icon"],
                type="primary" if is_active else "secondary",
                disabled=not unlocked,
                width="stretch",
                wrap=False,
                on_click=navigate_to_step,
                args=(idx,),
            )

        st.space("small")
        with st.container(border=True, key="sidebar_session_card"):
            st.caption("SESSION STATUS")
            dataset_name = st.session_state.get("candidate_name")
            if dataset_name:
                st.markdown(f"**Dataset:** `{dataset_name}`")
            else:
                st.caption("No dataset loaded yet")

            if st.session_state.get("target_column"):
                st.markdown(f"**Target:** `{st.session_state['target_column']}`")
            if st.session_state.get("problem_type"):
                st.markdown(f"**Task:** `{st.session_state['problem_type']}`")
            if st.session_state.get("model_name"):
                display_model = MODEL_DISPLAY_NAMES.get(
                    st.session_state["model_name"],
                    st.session_state["model_name"],
                )
                st.markdown(f"**Model:** `{display_model}`")

            st.caption(
                f"{len(completed)} of {len(PIPELINE_STEPS)} steps completed"
            )


def render_header(active_step: int) -> None:
    """Render the top application header with title, subtitle, active step, and progress."""
    current_step = PIPELINE_STEPS[active_step]
    completed_count = len(st.session_state.get("completed_steps", []))
    total_steps = len(PIPELINE_STEPS)

    with st.container(border=True, key="card_header"):
        left_col, right_col = st.columns([3.2, 1], vertical_alignment="center")
        with left_col:
            st.markdown(
                f"<span class='studio-badge'>Step {active_step + 1} of {total_steps} &middot; {current_step['title']}</span>",
                unsafe_allow_html=True,
            )
            st.title("Machine Learning Pipeline Studio")
            st.markdown(
                "<p class='studio-subtitle'>"
                "Modern end-to-end machine learning studio for dataset profiling, "
                "visual exploration, preprocessing, model training, hyperparameter tuning, "
                "evaluation, prediction, and automated PDF reporting."
                "</p>",
                unsafe_allow_html=True,
            )
        with right_col:
            st.metric(
                "Pipeline Progress",
                f"{completed_count} / {total_steps}",
                icon=":material/task_alt:",
                border=True,
            )

        st.caption(f"Current Step: **{current_step['title']}** — {current_step['description']}")
        st.progress(completed_count / total_steps if completed_count else (active_step + 1) / (total_steps * 2))


def render_upload_step() -> None:
    """Render Step 0: Upload Dataset."""
    with st.container(border=True, key="card_upload_input"):
        render_card_header(
            ":material/upload_file:",
            "Upload Dataset",
            "Upload a CSV dataset from your computer and choose the target column you want the model to predict.",
        )
        st.file_uploader(
            "Select CSV file",
            type=SUPPORTED_FILE_TYPES,
            key="dataset_upload",
            on_change=handle_upload_change,
        )

        if st.session_state.upload_error:
            st.error(st.session_state.upload_error, icon=":material/error:")

        candidate_df: pd.DataFrame | None = st.session_state.get("candidate_df")
        if candidate_df is not None:
            if "upload_target" not in st.session_state:
                preferred_target = st.session_state.get("target_column")
                st.session_state["upload_target"] = (
                    preferred_target
                    if preferred_target in candidate_df.columns
                    else candidate_df.columns[0]
                )

            target_col, status_col = st.columns([1.4, 1], vertical_alignment="bottom", gap="medium")
            with target_col:
                st.selectbox(
                    "Target column",
                    options=list(candidate_df.columns),
                    key="upload_target",
                    help="Select the variable the machine learning model will learn to predict.",
                )
            with status_col:
                st.info(
                    f"Loaded **{st.session_state.get('candidate_name', 'dataset.csv')}**",
                    icon=":material/check_circle:",
                )
        else:
            st.info(
                "Choose a CSV file above to inspect its schema, summary metrics, and preview rows.",
                icon=":material/info:",
            )

        btn_col, _ = st.columns([1, 2])
        with btn_col:
            st.button(
                "Upload Dataset",
                key="btn_upload_dataset",
                type="primary",
                icon=":material/arrow_forward:",
                disabled=candidate_df is None,
                width="stretch",
                on_click=continue_from_upload,
            )

    candidate_df = st.session_state.get("candidate_df")
    if candidate_df is not None:
        with st.container(border=True, key="card_upload_preview"):
            render_card_header(
                ":material/table_view:",
                "Dataset Preview",
                f"Showing the first 10 rows of {st.session_state.get('candidate_name', 'Uploaded dataset')}.",
            )
            overview = st.session_state.get("candidate_overview", {})
            render_dataset_metrics(candidate_df, overview.get("Duplicate Rows"))
            st.space("xsmall")
            st.dataframe(
                candidate_df.head(10),
                hide_index=True,
                width="stretch",
                alt="Preview of the uploaded CSV dataset",
            )


def render_overview_step() -> None:
    """Render Step 1: Data Overview."""
    overview = st.session_state["overview_results"]
    dataset: pd.DataFrame = overview["DataFrame"]

    render_dataset_metrics(dataset, overview["Duplicate Rows"])

    preview_col, schema_col = st.columns([1.45, 1], gap="medium")
    with preview_col:
        with st.container(border=True, key="card_overview_preview"):
            render_card_header(
                ":material/table_chart:",
                "Dataset Preview",
                f"First 12 rows from {st.session_state.get('candidate_name', 'dataset')}.",
            )
            st.dataframe(
                dataset.head(12),
                hide_index=True,
                width="stretch",
                height=310,
                alt="Dataset preview table",
            )

    with schema_col:
        with st.container(border=True, key="card_overview_schema"):
            render_card_header(
                ":material/view_column:",
                "Column Profile",
                f"Target variable: {st.session_state['target_column']}",
            )
            missing_map = overview["Missing Values"]
            schema_df = pd.DataFrame(
                {
                    "Column": list(dataset.columns),
                    "Type": [str(dataset[col].dtype) for col in dataset.columns],
                    "Missing": [int(missing_map.get(col, 0)) for col in dataset.columns],
                    "Unique": [int(dataset[col].nunique(dropna=True)) for col in dataset.columns],
                }
            )
            st.dataframe(
                schema_df,
                hide_index=True,
                width="stretch",
                height=310,
                alt="Column data types and missing value counts",
            )

    with st.container(border=True, key="card_overview_stats"):
        render_card_header(
            ":material/summarize:",
            "Summary Statistics",
            "Descriptive statistics across numerical and categorical features.",
        )
        st.dataframe(
            overview["Summary Statistics"],
            width="stretch",
            alt="Summary statistics for all columns",
        )
        btn_col, _ = st.columns([1, 2])
        with btn_col:
            st.button(
                "Continue to EDA",
                key="btn_overview_continue",
                type="primary",
                icon=":material/arrow_forward:",
                width="stretch",
                on_click=complete_step,
                args=("overview", 2),
            )


def render_eda_step() -> None:
    """Render Step 2: Exploratory Data Analysis."""
    dataset: pd.DataFrame = st.session_state["raw_df"]
    target_column: str = st.session_state["target_column"]
    eda = EDA(dataset, target_column)
    st.session_state["problem_type"] = eda.problem_type

    numerical_features = [
        col for col in get_numerical_columns(dataset) if col != target_column
    ]
    categorical_features = [
        col
        for col in get_categorical_columns(dataset, include_bool=True)
        if col != target_column
    ]

    kpi_cols = st.columns(4, gap="medium")
    kpi_cols[0].metric(
        "Problem Type",
        eda.problem_type,
        icon=":material/auto_awesome:",
        border=True,
        height="stretch",
    )
    kpi_cols[1].metric(
        "Target Column",
        target_column,
        icon=":material/flag:",
        border=True,
        height="stretch",
    )
    kpi_cols[2].metric(
        "Numerical Features",
        f"{len(numerical_features)}",
        icon=":material/pin:",
        border=True,
        height="stretch",
    )
    kpi_cols[3].metric(
        "Categorical Features",
        f"{len(categorical_features)}",
        icon=":material/category:",
        border=True,
        height="stretch",
    )

    eda_figures: dict[str, plt.Figure] = {}

    if eda.problem_type == CLASSIFICATION:
        row1_left, row1_right = st.columns(2, gap="medium")
        with row1_left:
            with st.container(border=True, key="card_eda_target"):
                render_card_header(
                    ":material/pie_chart:",
                    "Target Distribution",
                    f"Class balance across '{target_column}'.",
                )
                target_fig = eda.plot_target_distribution()
                eda_figures["Target Pie Chart"] = target_fig
                show_figure(target_fig, "Target variable class distribution")

        with row1_right:
            with st.container(border=True, key="card_eda_class_num"):
                render_card_header(
                    ":material/bar_chart:",
                    "Numerical Feature vs. Target",
                    "Distribution of a numerical feature grouped by target class.",
                )
                if numerical_features:
                    saved_num = st.session_state.get("saved_eda_class_numeric")
                    default_idx = (
                        numerical_features.index(saved_num)
                        if saved_num in numerical_features
                        else 0
                    )
                    selected_numeric = st.selectbox(
                        "Numerical feature",
                        numerical_features,
                        index=default_idx,
                        key="eda_class_numeric",
                    )
                    st.session_state["saved_eda_class_numeric"] = selected_numeric
                    hist_fig = eda.plot_numerical_feature(selected_numeric)
                    eda_figures["Numerical Feature Histogram"] = hist_fig
                    show_figure(
                        hist_fig,
                        f"Histogram of {selected_numeric} grouped by {target_column}",
                    )
                else:
                    st.info("No numerical features are available in this dataset.")

        row2_left, row2_right = st.columns(2, gap="medium")
        with row2_left:
            with st.container(border=True, key="card_eda_class_cat"):
                render_card_header(
                    ":material/stacked_bar_chart:",
                    "Categorical Feature vs. Target",
                    "Category counts split by target class.",
                )
                if categorical_features:
                    saved_cat = st.session_state.get("saved_eda_class_category")
                    default_idx = (
                        categorical_features.index(saved_cat)
                        if saved_cat in categorical_features
                        else 0
                    )
                    selected_category = st.selectbox(
                        "Categorical feature",
                        categorical_features,
                        index=default_idx,
                        key="eda_class_category",
                    )
                    st.session_state["saved_eda_class_category"] = selected_category
                    count_fig = eda.plot_categorical_feature(selected_category)
                    eda_figures["Categorical Feature Count Plot"] = count_fig
                    show_figure(
                        count_fig,
                        f"Counts of {selected_category} by {target_column}",
                    )
                else:
                    st.info("No categorical features are available in this dataset.")

        with row2_right:
            with st.container(border=True, key="card_eda_class_breakdown"):
                render_card_header(
                    ":material/table_chart:",
                    "Target Class Counts",
                    "Sample counts and proportions per class.",
                )
                class_counts = (
                    dataset[target_column]
                    .value_counts(dropna=False)
                    .rename_axis("Class")
                    .reset_index(name="Count")
                )
                class_counts["Share (%)"] = (
                    class_counts["Count"] / len(dataset) * 100
                ).round(2)
                st.dataframe(
                    class_counts,
                    hide_index=True,
                    width="stretch",
                    alt="Target class frequencies and percentages",
                )
    else:
        row1_left, row1_right = st.columns(2, gap="medium")
        with row1_left:
            with st.container(border=True, key="card_eda_reg_target"):
                render_card_header(
                    ":material/ssid_chart:",
                    "Target Distribution",
                    f"Distribution of continuous target '{target_column}'.",
                )
                target_fig = eda.plot_target_distribution()
                eda_figures["Target Histogram"] = target_fig
                show_figure(target_fig, "Target variable distribution histogram")

        with row1_right:
            with st.container(border=True, key="card_eda_reg_control"):
                render_card_header(
                    ":material/tune:",
                    "Feature Selection",
                    "Choose a numerical feature to inspect linear correlation and scatter.",
                )
                if numerical_features:
                    saved_reg = st.session_state.get("saved_eda_reg_numeric")
                    default_idx = (
                        numerical_features.index(saved_reg)
                        if saved_reg in numerical_features
                        else 0
                    )
                    selected_numeric = st.selectbox(
                        "Numerical feature",
                        numerical_features,
                        index=default_idx,
                        key="eda_reg_numeric",
                    )
                    st.session_state["saved_eda_reg_numeric"] = selected_numeric
                    corr_value = dataset[[selected_numeric, target_column]].corr().iloc[0, 1]
                    st.metric(
                        f"Pearson correlation ({selected_numeric} vs {target_column})",
                        f"{corr_value:.4f}" if pd.notna(corr_value) else "N/A",
                        border=True,
                    )
                else:
                    selected_numeric = None
                    st.info("No numerical features are available in this dataset.")

        if numerical_features and selected_numeric is not None:
            row2_left, row2_right = st.columns(2, gap="medium")
            with row2_left:
                with st.container(border=True, key="card_eda_reg_scatter"):
                    render_card_header(
                        ":material/scatter_plot:",
                        "Feature vs. Target Scatter",
                        f"Relationship between {selected_numeric} and {target_column}.",
                    )
                    scatter_fig = eda.plot_numerical_feature(selected_numeric)
                    eda_figures["Numerical Feature Scatter Plot"] = scatter_fig
                    show_figure(
                        scatter_fig,
                        f"Scatter plot of {selected_numeric} and {target_column}",
                    )
            with row2_right:
                with st.container(border=True, key="card_eda_reg_line"):
                    render_card_header(
                        ":material/trending_up:",
                        "Regression Fit",
                        f"Fitted linear trend for {selected_numeric} against {target_column}.",
                    )
                    reg_fig = eda.plot_regression_line(selected_numeric)
                    eda_figures["Regression Line Plot"] = reg_fig
                    show_figure(
                        reg_fig,
                        f"Regression line for {selected_numeric} and {target_column}",
                    )

    st.session_state["eda_figures"] = eda_figures

    with st.container(border=True, key="card_eda_next"):
        render_card_header(
            ":material/arrow_forward:",
            "Proceed to Data Cleaning",
            "Save exploratory figures for the final report and continue to data cleaning.",
        )
        btn_col, _ = st.columns([1, 2])
        with btn_col:
            st.button(
                "Continue to Data Cleaning",
                key="btn_eda_continue",
                type="primary",
                icon=":material/arrow_forward:",
                width="stretch",
                on_click=complete_step,
                args=("eda", 3),
            )


def _reset_cleaning_state() -> None:
    """Restore cleaned_df back to raw_df and clear downstream state."""
    raw_df = st.session_state["raw_df"]
    st.session_state["cleaned_df"] = raw_df.copy()
    st.session_state["cleaning_original_shape"] = raw_df.shape
    st.session_state["cleaning_summary"] = {
        "duplicate_rows_removed": 0,
        "missing_values_handled": "No",
        "outliers_removed": 0,
        "columns_removed": [],
        "final_shape": raw_df.shape,
    }
    st.session_state["cleaning_operations"] = []
    invalidate_downstream_from("cleaning")


def render_cleaning_step() -> None:
    """Render Step 3: Data Cleaning."""
    if "cleaned_df" not in st.session_state:
        _reset_cleaning_state()

    cleaned_df: pd.DataFrame = st.session_state["cleaned_df"]
    original_shape: tuple[int, int] = st.session_state["cleaning_original_shape"]
    rows_removed = max(0, original_shape[0] - len(cleaned_df))

    metrics = st.columns(4, gap="medium")
    metrics[0].metric(
        "Original Shape",
        f"{original_shape[0]:,} × {original_shape[1]:,}",
        icon=":material/dataset:",
        border=True,
        height="stretch",
    )
    metrics[1].metric(
        "Cleaned Shape",
        f"{cleaned_df.shape[0]:,} × {cleaned_df.shape[1]:,}",
        icon=":material/cleaning_services:",
        border=True,
        height="stretch",
    )
    metrics[2].metric(
        "Rows Removed",
        f"{rows_removed:,}",
        icon=":material/delete_sweep:",
        border=True,
        height="stretch",
    )
    metrics[3].metric(
        "Missing Values",
        f"{int(cleaned_df.isna().sum().sum()):,}",
        icon=":material/warning:",
        border=True,
        height="stretch",
    )

    with st.container(border=True, key="card_cleaning_controls"):
        render_card_header(
            ":material/cleaning_services:",
            "Cleaning Operations",
            "Select cleaning operations to apply to your working dataset while keeping the original copy intact.",
        )

        opt_col1, opt_col2, opt_col3 = st.columns(3, gap="medium")
        with opt_col1:
            do_duplicates = st.checkbox(
                "Remove duplicate rows",
                value=True,
                key="clean_opt_duplicates",
            )
        with opt_col2:
            do_missing = st.checkbox(
                "Impute missing values (median / mode)",
                value=True,
                key="clean_opt_missing",
            )
        with opt_col3:
            do_outliers = st.checkbox(
                "Remove outliers (IQR)",
                value=False,
                key="clean_opt_outliers",
            )

        removable_columns = [
            col
            for col in cleaned_df.columns
            if col != st.session_state["target_column"]
        ]
        selected_columns = st.multiselect(
            "Drop unwanted columns (optional)",
            options=removable_columns,
            key="cleaning_columns",
            help="The target column is preserved for downstream modeling.",
        )

        btn1, btn2, btn3 = st.columns(3, gap="medium")
        with btn1:
            apply_clicked = st.button(
                "Clean Data",
                key="btn_clean_data",
                type="primary",
                icon=":material/cleaning_services:",
                width="stretch",
            )
        with btn2:
            reset_clicked = st.button(
                "Reset Dataset",
                key="btn_reset_cleaning",
                type="secondary",
                icon=":material/restart_alt:",
                width="stretch",
            )
        with btn3:
            st.button(
                "Continue to Preprocessing",
                key="btn_cleaning_continue",
                type="primary",
                icon=":material/arrow_forward:",
                width="stretch",
                on_click=complete_step,
                args=("cleaning", 4),
            )

        if reset_clicked:
            _reset_cleaning_state()
            st.toast("Dataset restored to original uploaded copy.", icon=":material/restart_alt:")
            st.rerun()

        if apply_clicked:
            working_df = st.session_state["cleaned_df"].copy()
            summary = dict(st.session_state["cleaning_summary"])
            summary["columns_removed"] = list(summary.get("columns_removed", []))
            applied: list[str] = []

            try:
                if selected_columns:
                    working_df = DataCleaning(working_df).remove_columns(selected_columns)
                    summary["columns_removed"].extend(selected_columns)
                    applied.append(f"Dropped columns: {', '.join(selected_columns)}")

                if do_duplicates:
                    before = len(working_df)
                    working_df = DataCleaning(working_df).remove_duplicates()
                    removed = before - len(working_df)
                    summary["duplicate_rows_removed"] = (
                        summary.get("duplicate_rows_removed", 0) + removed
                    )
                    applied.append(f"Removed {removed} duplicates")

                if do_missing:
                    working_df = DataCleaning(working_df).handle_missing_values()
                    summary["missing_values_handled"] = "Yes"
                    applied.append("Missing values imputed")

                if do_outliers:
                    before = len(working_df)
                    working_df = DataCleaning(working_df).handle_outliers()
                    removed = before - len(working_df)
                    summary["outliers_removed"] = (
                        summary.get("outliers_removed", 0) + removed
                    )
                    applied.append(f"Removed {removed} IQR outliers")

                summary["final_shape"] = working_df.shape
                st.session_state["cleaned_df"] = working_df
                st.session_state["cleaning_summary"] = summary
                if applied:
                    st.session_state["cleaning_operations"].extend(applied)
                invalidate_downstream_from("cleaning")
                st.success("Cleaning operations applied successfully.", icon=":material/check_circle:")
                st.rerun()
            except (IndexError, ValueError, TypeError) as error:
                st.error(f"Could not clean dataset: {error}", icon=":material/error:")

    cleaned_df = st.session_state["cleaned_df"]
    with st.container(border=True, key="card_cleaning_preview"):
        render_card_header(
            ":material/preview:",
            "Cleaned Dataset Preview",
            "Live preview of the cleaned working dataset (first 12 rows).",
        )
        if st.session_state.cleaning_operations:
            st.caption(
                "Applied operations: " + " · ".join(st.session_state.cleaning_operations)
            )
        if cleaned_df.isna().any().any():
            st.warning(
                "Some missing values remain (columns containing only missing values cannot be imputed automatically).",
                icon=":material/warning:",
            )
        st.dataframe(
            cleaned_df.head(12),
            hide_index=True,
            width="stretch",
            alt="Preview of the cleaned dataset",
        )


def render_preprocessing_step() -> None:
    """Render Step 4: Preprocessing."""
    with st.container(border=True, key="card_prep_config"):
        render_card_header(
            ":material/tune:",
            "Preprocessing Configuration",
            "Splits data into training and testing sets, then fits OneHotEncoder and StandardScaler on the training split only.",
        )

        cfg_cols = st.columns(3, gap="medium")
        cfg_cols[0].metric(
            "Scaling Method",
            SCALING_METHOD,
            icon=":material/straighten:",
            border=True,
            height="stretch",
        )
        cfg_cols[1].metric(
            "Encoding Method",
            ENCODING_METHOD,
            icon=":material/code:",
            border=True,
            height="stretch",
        )
        cfg_cols[2].metric(
            "Train / Test Split",
            "80% / 20%",
            icon=":material/call_split:",
            border=True,
            height="stretch",
        )

        st.space("xsmall")
        btn_col, _ = st.columns([1, 2])
        with btn_col:
            run_prep = st.button(
                "Run Preprocessing",
                key="btn_run_preprocessing",
                type="primary",
                icon=":material/play_arrow:",
                width="stretch",
            )

        if run_prep:
            progress = st.progress(0, text="Preparing the train-test split")
            try:
                with st.spinner("Splitting data and fitting preprocessing transformers..."):
                    progress.progress(35, text="Splitting features and target")
                    pipeline = Preprocessing(
                        st.session_state["cleaned_df"],
                        st.session_state["target_column"],
                    )
                    results = pipeline.prepare_data()
                    progress.progress(75, text="Fitting encoders and scaler")

                    original_features = st.session_state["cleaned_df"].drop(
                        columns=st.session_state["target_column"]
                    )
                    sample_count = len(results["X_train"]) + len(results["X_test"])

                    st.session_state["preprocessing_results"] = results
                    st.session_state["problem_type"] = results["Problem Type"]
                    st.session_state["preprocessor"] = results["Preprocessor"]
                    st.session_state["preprocessing_summary"] = {
                        "problem_type": results["Problem Type"],
                        "split_ratio": (
                            f"{len(results['X_train']) / sample_count:.0%} / "
                            f"{len(results['X_test']) / sample_count:.0%}"
                        ),
                        "training_shape": results["X_train_transformed"].shape,
                        "testing_shape": results["X_test_transformed"].shape,
                        "numerical_features": len(get_numerical_columns(original_features)),
                        "categorical_features": len(get_categorical_columns(original_features)),
                        "encoded_features": results["X_train_transformed"].shape[1],
                        "scaling_method": SCALING_METHOD,
                        "encoding_method": ENCODING_METHOD,
                    }
                    invalidate_downstream_from("preprocessing")
                    mark_step_completed("preprocessing")
                    progress.progress(100, text="Preprocessing complete")
                st.rerun()
            except (ValueError, TypeError) as error:
                progress.empty()
                st.error(f"Preprocessing failed: {error}", icon=":material/error:")

    results = st.session_state.get("preprocessing_results")
    if results is not None:
        with st.container(border=True, key="card_prep_results"):
            render_card_header(
                ":material/check_circle:",
                "Preprocessing Output",
                "Feature matrix dimensions and split details ready for model training.",
            )
            st.success("Train-test split and feature transformations are complete.", icon=":material/check_circle:")
            metrics = st.columns(4, gap="medium")
            metrics[0].metric(
                "Problem Type",
                results["Problem Type"],
                icon=":material/auto_awesome:",
                border=True,
                height="stretch",
            )
            metrics[1].metric(
                "Training Shape",
                f"{len(results['X_train']):,} × {results['X_train'].shape[1]:,}",
                icon=":material/model_training:",
                border=True,
                height="stretch",
            )
            metrics[2].metric(
                "Testing Shape",
                f"{len(results['X_test']):,} × {results['X_test'].shape[1]:,}",
                icon=":material/fact_check:",
                border=True,
                height="stretch",
            )
            metrics[3].metric(
                "Encoded Features",
                f"{results['X_train_transformed'].shape[1]:,}",
                icon=":material/grid_on:",
                border=True,
                height="stretch",
            )
            st.space("xsmall")
            btn_col, _ = st.columns([1, 2])
            with btn_col:
                st.button(
                    "Continue to Model Training",
                    key="btn_prep_continue",
                    type="primary",
                    icon=":material/arrow_forward:",
                    width="stretch",
                    on_click=complete_step,
                    args=("preprocessing", 5),
                )


def render_training_step() -> None:
    """Render Step 5: Model Training."""
    results = st.session_state["preprocessing_results"]
    trainer = ModelTraining(
        results["X_train_transformed"],
        results["X_test_transformed"],
        results["y_train"],
        results["y_test"],
        results["Problem Type"],
    )
    model_names = trainer.get_available_models()

    with st.container(border=True, key="card_train_select"):
        render_card_header(
            ":material/smart_toy:",
            f"Select & Train {results['Problem Type']} Model",
            "Choose an algorithm and train a baseline estimator on the preprocessed training split.",
        )

        saved_model = st.session_state.get("saved_selected_model_name")
        default_idx = model_names.index(saved_model) if saved_model in model_names else 0
        selected_model = st.selectbox(
            "Algorithm",
            options=model_names,
            index=default_idx,
            format_func=lambda name: MODEL_DISPLAY_NAMES.get(name, name),
            key="selected_model_name",
        )
        st.session_state["saved_selected_model_name"] = selected_model

        btn_col, _ = st.columns([1, 2])
        with btn_col:
            train_clicked = st.button(
                "Train Model",
                key="btn_train_model",
                type="primary",
                icon=":material/model_training:",
                width="stretch",
            )

        if train_clicked:
            progress = st.progress(0, text="Starting model training")
            try:
                with st.spinner(f"Training {MODEL_DISPLAY_NAMES.get(selected_model, selected_model)}..."):
                    progress.progress(35, text="Fitting estimator on training data")
                    output = trainer.train_model(selected_model)
                    progress.progress(75, text="Computing baseline test metrics")
                    baseline_metrics = ModelEvaluation(
                        results["Problem Type"],
                        results["y_test"],
                        output["Predictions"],
                    ).evaluate()

                    st.session_state["trained_model"] = output["Model"]
                    st.session_state["training_predictions"] = output["Predictions"]
                    st.session_state["baseline_evaluation"] = baseline_metrics
                    st.session_state["model_name"] = output["Model Name"]
                    st.session_state["model_info"] = {
                        "model_name": output["Model Name"],
                        "training_status": "Complete",
                        "training_samples": len(results["X_train"]),
                        "testing_samples": len(results["X_test"]),
                    }
                    invalidate_downstream_from("training")
                    mark_step_completed("training")
                    progress.progress(100, text="Training complete")
                st.rerun()
            except (ValueError, TypeError, ImportError) as error:
                progress.empty()
                st.error(f"Model training failed: {error}", icon=":material/error:")

    if "trained_model" in st.session_state:
        with st.container(border=True, key="card_train_status"):
            render_card_header(
                ":material/verified:",
                "Baseline Training Summary",
                "Model training finished and baseline test metrics are recorded for optimization comparison.",
            )
            display_name = MODEL_DISPLAY_NAMES.get(
                st.session_state["model_name"],
                st.session_state["model_name"],
            )
            st.success(
                f"Training complete — {display_name}",
                icon=":material/check_circle:",
            )
            baseline = st.session_state.get("baseline_evaluation")
            if baseline is not None:
                render_evaluation_metric_row(results["Problem Type"], baseline)
            st.space("xsmall")
            btn_col, _ = st.columns([1, 2])
            with btn_col:
                st.button(
                    "Continue to Model Optimization",
                    key="btn_training_continue",
                    type="primary",
                    icon=":material/arrow_forward:",
                    width="stretch",
                    on_click=complete_step,
                    args=("training", 6),
                )


def render_optimization_step() -> None:
    """Render Step 6: Model Optimization with Before vs. After comparison."""
    results = st.session_state["preprocessing_results"]
    model_name = st.session_state["model_name"]
    display_name = MODEL_DISPLAY_NAMES.get(model_name, model_name)

    with st.container(border=True, key="card_opt_config"):
        render_card_header(
            ":material/rocket_launch:",
            "Hyperparameter Optimization",
            f"Tune {display_name} ({st.session_state['problem_type']}) or select None to keep baseline weights.",
        )

        saved_method = st.session_state.get(
            "saved_optimization_method",
            DEFAULT_OPTIMIZATION_METHOD,
        )
        default_idx = (
            OPTIMIZATION_METHODS.index(saved_method)
            if saved_method in OPTIMIZATION_METHODS
            else 0
        )
        method = st.selectbox(
            "Optimization technique",
            OPTIMIZATION_METHODS,
            index=default_idx,
            key="optimization_method",
        )
        st.session_state["saved_optimization_method"] = method

        btn_col, _ = st.columns([1, 2])
        with btn_col:
            optimize_clicked = st.button(
                "Optimize Model",
                key="btn_optimize_model",
                type="primary",
                icon=":material/rocket_launch:",
                width="stretch",
            )

        if optimize_clicked:
            progress = st.progress(0, text="Preparing optimization")
            try:
                optimizer = ModelOptimization(
                    st.session_state["trained_model"],
                    model_name,
                    results["X_train_transformed"],
                    results["y_train"],
                    results["Problem Type"],
                )
                with st.spinner(f"Running {method}..."):
                    progress.progress(20, text="Searching hyperparameter space")
                    output = optimizer.optimize_model(method=method)
                    progress.progress(75, text="Evaluating tuned model on test split")

                    if method == DEFAULT_OPTIMIZATION_METHOD:
                        after_metrics = st.session_state.get("baseline_evaluation")
                        if after_metrics is None:
                            after_preds = Prediction(
                                output["Model"],
                                st.session_state["preprocessor"],
                            ).predict(results["X_test"])["Prediction"].to_numpy()
                            after_metrics = ModelEvaluation(
                                results["Problem Type"],
                                results["y_test"],
                                after_preds,
                            ).evaluate()
                    else:
                        after_preds = Prediction(
                            output["Model"],
                            st.session_state["preprocessor"],
                        ).predict(results["X_test"])["Prediction"].to_numpy()
                        after_metrics = ModelEvaluation(
                            results["Problem Type"],
                            results["y_test"],
                            after_preds,
                        ).evaluate()

                    st.session_state["optimization_results"] = output
                    st.session_state["optimized_model"] = output["Model"]
                    st.session_state["optimization_method_used"] = method
                    st.session_state["optimized_evaluation"] = after_metrics
                    invalidate_downstream_from("optimization")
                    mark_step_completed("optimization")
                    progress.progress(100, text="Optimization complete")
                st.rerun()
            except (ValueError, TypeError, ImportError) as error:
                progress.empty()
                st.error(f"Model optimization failed: {error}", icon=":material/error:")

    output = st.session_state.get("optimization_results")
    if output is not None:
        with st.container(border=True, key="card_opt_compare"):
            render_card_header(
                ":material/compare_arrows:",
                "Before vs. After Optimization",
                "Side-by-side comparison on the held-out test split.",
            )

            before_metrics = st.session_state.get("baseline_evaluation")
            after_metrics = st.session_state.get("optimized_evaluation")

            before_col, after_col = st.columns(2, gap="large")
            with before_col:
                if before_metrics is not None:
                    render_optimization_comparison_panel(
                        title="Before Optimization",
                        tag_text="Baseline",
                        tag_variant="before",
                        problem_type=results["Problem Type"],
                        metrics=before_metrics,
                    )
            with after_col:
                if after_metrics is not None:
                    method_label = st.session_state.get(
                        "optimization_method_used",
                        DEFAULT_OPTIMIZATION_METHOD,
                    )
                    render_optimization_comparison_panel(
                        title="After Optimization",
                        tag_text=method_label,
                        tag_variant="after",
                        problem_type=results["Problem Type"],
                        metrics=after_metrics,
                        baseline_metrics=before_metrics,
                    )

            st.space("small")
            if output.get("Best Parameters"):
                param_col, score_col = st.columns([1.6, 1], gap="medium")
                with param_col:
                    st.markdown("**Best Hyperparameters**")
                    st.json(output["Best Parameters"])
                with score_col:
                    score = output.get("Best Score")
                    st.metric(
                        "Best Cross-Validation Score",
                        f"{score:.4f}" if score is not None else "N/A",
                        icon=":material/emoji_events:",
                        border=True,
                    )
            else:
                st.info(
                    "Optimization skipped (None). The baseline trained model is retained.",
                    icon=":material/info:",
                )

            st.space("xsmall")
            btn_col, _ = st.columns([1, 2])
            with btn_col:
                st.button(
                    "Continue to Model Evaluation",
                    key="btn_opt_continue",
                    type="primary",
                    icon=":material/arrow_forward:",
                    width="stretch",
                    on_click=complete_step,
                    args=("optimization", 7),
                )


def _build_regression_diagnostic_figures(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray,
) -> tuple[plt.Figure, plt.Figure]:
    """Create Actual vs. Predicted and Residual Distribution plots for regression evaluation."""
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)
    residuals = y_true_arr - y_pred_arr

    scatter_fig, ax1 = plt.subplots()
    ax1.scatter(y_true_arr, y_pred_arr, color="#3B82F6", alpha=0.75, edgecolors="#93C5FD", linewidth=0.5)
    min_val = float(min(y_true_arr.min(), y_pred_arr.min()))
    max_val = float(max(y_true_arr.max(), y_pred_arr.max()))
    ax1.plot([min_val, max_val], [min_val, max_val], color="#22C55E", linestyle="--", linewidth=1.6, label="Ideal Fit")
    ax1.set_xlabel("Actual")
    ax1.set_ylabel("Predicted")
    ax1.set_title("Actual vs. Predicted")
    ax1.legend()

    resid_fig, ax2 = plt.subplots()
    ax2.hist(residuals, bins=20, color="#3B82F6", alpha=0.8, edgecolor="#1A1D24")
    ax2.axvline(0.0, color="#F59E0B", linestyle="--", linewidth=1.6, label="Zero Error")
    ax2.set_xlabel("Residual (Actual - Predicted)")
    ax2.set_ylabel("Count")
    ax2.set_title("Residual Error Distribution")
    ax2.legend()

    return scatter_fig, resid_fig


def render_evaluation_step() -> None:
    """Render Step 7: Model Evaluation."""
    results = st.session_state["preprocessing_results"]
    display_name = MODEL_DISPLAY_NAMES.get(
        st.session_state["model_name"],
        st.session_state["model_name"],
    )
    opt_method = st.session_state.get(
        "optimization_method_used",
        DEFAULT_OPTIMIZATION_METHOD,
    )

    with st.container(border=True, key="card_eval_action"):
        render_card_header(
            ":material/assessment:",
            "Evaluate Final Model",
            f"Run final test-set evaluation for {display_name} (Optimization: {opt_method}).",
        )
        btn_col, _ = st.columns([1, 2])
        with btn_col:
            evaluate_clicked = st.button(
                "Evaluate Model",
                key="btn_evaluate_model",
                type="primary",
                icon=":material/analytics:",
                width="stretch",
            )

        if evaluate_clicked:
            try:
                with st.spinner("Evaluating the final model on test data..."):
                    predictor = Prediction(
                        st.session_state["optimized_model"],
                        st.session_state["preprocessor"],
                    )
                    prediction_frame = predictor.predict(results["X_test"])
                    predictions = prediction_frame["Prediction"].to_numpy()
                    metrics = ModelEvaluation(
                        results["Problem Type"],
                        results["y_test"],
                        predictions,
                    ).evaluate()
                    st.session_state["evaluation_results"] = metrics
                    st.session_state["evaluation_predictions"] = predictions
                    mark_step_completed("evaluation")
                st.rerun()
            except (ValueError, TypeError, KeyError) as error:
                st.error(f"Evaluation failed: {error}", icon=":material/error:")

    metrics = st.session_state.get("evaluation_results")
    if metrics is not None:
        with st.container(border=True, key="card_eval_metrics"):
            render_card_header(
                ":material/leaderboard:",
                "Evaluation Metrics",
                f"{st.session_state['problem_type']} performance on {len(results['X_test']):,} held-out test samples.",
            )
            st.success("Model evaluation completed.", icon=":material/check_circle:")
            render_evaluation_metric_row(
                st.session_state["problem_type"],
                metrics,
            )

        if st.session_state["problem_type"] == CLASSIFICATION:
            cm_col, report_col = st.columns([1, 1.35], gap="medium")
            with cm_col:
                with st.container(border=True, key="card_eval_cm"):
                    render_card_header(
                        ":material/grid_on:",
                        "Confusion Matrix",
                        "Predicted vs. true class counts.",
                    )
                    st.dataframe(
                        pd.DataFrame(metrics["Confusion Matrix"]),
                        width="stretch",
                        alt="Model confusion matrix",
                    )
            with report_col:
                with st.container(border=True, key="card_eval_report"):
                    render_card_header(
                        ":material/subject:",
                        "Classification Report",
                        "Per-class precision, recall, and F1 summary.",
                    )
                    report = metrics["Classification Report"]
                    if isinstance(report, str):
                        st.code(report, language="text")
                    else:
                        st.json(report)
        else:
            preds = st.session_state.get("evaluation_predictions")
            if preds is not None:
                scatter_fig, resid_fig = _build_regression_diagnostic_figures(
                    results["y_test"],
                    preds,
                )
                left_chart, right_chart = st.columns(2, gap="medium")
                with left_chart:
                    with st.container(border=True, key="card_eval_reg_scatter"):
                        render_card_header(
                            ":material/scatter_plot:",
                            "Actual vs. Predicted",
                            "Alignment of predictions against ground-truth target values.",
                        )
                        show_figure(scatter_fig, "Actual versus predicted scatter plot")
                with right_chart:
                    with st.container(border=True, key="card_eval_reg_resid"):
                        render_card_header(
                            ":material/bar_chart:",
                            "Residual Distribution",
                            "Distribution of prediction errors centered around zero.",
                        )
                        show_figure(resid_fig, "Residual error distribution histogram")

        with st.container(border=True, key="card_eval_next"):
            render_card_header(
                ":material/arrow_forward:",
                "Next Steps",
                "Proceed to batch prediction or jump directly to the PDF report generator.",
            )
            btn1, btn2, _ = st.columns([1, 1, 1], gap="medium")
            with btn1:
                st.button(
                    "Continue to Prediction",
                    key="btn_eval_to_pred",
                    type="primary",
                    icon=":material/online_prediction:",
                    width="stretch",
                    on_click=complete_step,
                    args=("evaluation", 8),
                )
            with btn2:
                st.button(
                    "Open Report Generator",
                    key="btn_eval_to_report",
                    type="secondary",
                    icon=":material/description:",
                    width="stretch",
                    on_click=complete_step,
                    args=("evaluation", 9),
                )


def render_prediction_step() -> None:
    """Render Step 8: Prediction."""
    with st.container(border=True, key="card_pred_upload"):
        render_card_header(
            ":material/online_prediction:",
            "Batch Inference",
            "Upload a CSV containing the feature columns used during training (the target column is optional and ignored).",
        )
        new_file = st.file_uploader(
            "Upload new CSV for prediction",
            type=SUPPORTED_FILE_TYPES,
            key="prediction_upload",
        )

        new_data: pd.DataFrame | None = None
        if new_file is not None:
            try:
                new_data = pd.read_csv(new_file)
                if st.session_state["target_column"] in new_data.columns:
                    new_data = new_data.drop(columns=st.session_state["target_column"])
            except (pd.errors.ParserError, UnicodeDecodeError, ValueError) as error:
                st.error(f"Could not read uploaded CSV: {error}", icon=":material/error:")
                new_data = None

        btn1, btn2, _ = st.columns([1, 1, 1], gap="medium")
        with btn1:
            predict_clicked = st.button(
                "Generate Predictions",
                key="btn_generate_predictions",
                type="primary",
                icon=":material/online_prediction:",
                disabled=new_data is None,
                width="stretch",
            )
        with btn2:
            st.button(
                "Continue to Report Generator",
                key="btn_pred_continue",
                type="secondary",
                icon=":material/arrow_forward:",
                width="stretch",
                on_click=complete_step,
                args=("prediction", 9),
            )

        if predict_clicked and new_data is not None:
            try:
                with st.spinner("Generating predictions..."):
                    predictor = Prediction(
                        st.session_state["optimized_model"],
                        st.session_state["preprocessor"],
                    )
                    prediction_frame = predictor.predict(new_data)
                    st.session_state["prediction_source"] = new_data.copy()
                    st.session_state["new_predictions"] = prediction_frame
                    mark_step_completed("prediction")
                st.rerun()
            except (ValueError, TypeError, KeyError) as error:
                st.error(f"Prediction failed: {error}", icon=":material/error:")

    prediction_frame = st.session_state.get("new_predictions")
    if prediction_frame is not None:
        with st.container(border=True, key="card_pred_results"):
            render_card_header(
                ":material/table_view:",
                "Prediction Results",
                f"Generated predictions for {len(prediction_frame):,} rows (showing top 20).",
            )
            st.success("Predictions generated successfully.", icon=":material/check_circle:")
            combined = pd.concat(
                [
                    st.session_state["prediction_source"].reset_index(drop=True),
                    prediction_frame.reset_index(drop=True),
                ],
                axis=1,
            )
            st.dataframe(
                combined.head(20),
                hide_index=True,
                width="stretch",
                alt="Preview of input rows and generated predictions",
            )
            btn_col, _ = st.columns([1, 2])
            with btn_col:
                st.download_button(
                    "Download Predictions CSV",
                    data=combined.to_csv(index=False).encode("utf-8"),
                    file_name="ml_pipeline_predictions.csv",
                    mime="text/csv",
                    icon=":material/download:",
                    type="primary",
                    width="stretch",
                )


def render_report_step() -> None:
    """Render Step 9: Report Generator."""
    metrics = st.session_state["evaluation_results"]
    with st.container(border=True, key="card_report_generate"):
        render_card_header(
            ":material/description:",
            "Pipeline Report Generator",
            "Compile a formatted PDF report containing dataset overview, cleaning logs, EDA charts, preprocessing details, model tuning, and evaluation metrics.",
        )

        summary_cols = st.columns(4, gap="medium")
        summary_cols[0].metric(
            "Dataset",
            st.session_state.get("candidate_name", "Dataset"),
            icon=":material/dataset:",
            border=True,
            height="stretch",
        )
        summary_cols[1].metric(
            "Problem Type",
            st.session_state["problem_type"],
            icon=":material/auto_awesome:",
            border=True,
            height="stretch",
        )
        summary_cols[2].metric(
            "Model",
            MODEL_DISPLAY_NAMES.get(
                st.session_state["model_name"],
                st.session_state["model_name"],
            ),
            icon=":material/smart_toy:",
            border=True,
            height="stretch",
        )
        summary_cols[3].metric(
            "Optimization",
            st.session_state.get("optimization_method_used", DEFAULT_OPTIMIZATION_METHOD),
            icon=":material/rocket_launch:",
            border=True,
            height="stretch",
        )

        st.space("xsmall")
        btn_col, _ = st.columns([1, 2])
        with btn_col:
            generate_clicked = st.button(
                "Generate Report",
                key="btn_generate_report",
                type="primary",
                icon=":material/picture_as_pdf:",
                width="stretch",
            )

        if generate_clicked:
            try:
                with st.spinner("Compiling PDF pipeline report..."):
                    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
                    report_generator = ReportGenerator(
                        dataset_info=st.session_state["overview_results"],
                        eda_figures=st.session_state.get("eda_figures", {}),
                        cleaning_summary=st.session_state["cleaning_summary"],
                        preprocessing_summary=st.session_state["preprocessing_summary"],
                        model_info=st.session_state["model_info"],
                        optimization_results=st.session_state["optimization_results"],
                        evaluation_metrics=metrics,
                        problem_type=st.session_state["problem_type"],
                        target_column=st.session_state["target_column"],
                        optimization_method=st.session_state.get(
                            "optimization_method_used",
                            DEFAULT_OPTIMIZATION_METHOD,
                        ),
                        project_title=REPORT_TITLE,
                    )
                    report_generator.generate_report(output_path=REPORT_FILE_PATH)
                    if not REPORT_FILE_PATH.is_file():
                        raise FileNotFoundError(
                            f"Generated PDF was not found at {REPORT_FILE_PATH}."
                        )
                    if REPORT_FILE_PATH.stat().st_size <= 0:
                        raise ValueError("The generated PDF is empty.")
                    pdf_bytes = REPORT_FILE_PATH.read_bytes()
                    _validate_pdf_bytes(pdf_bytes)
                    st.session_state["report_pdf"] = pdf_bytes
                    st.session_state["report_generated_at"] = datetime.fromtimestamp(
                        REPORT_FILE_PATH.stat().st_mtime
                    ).astimezone()
                    mark_step_completed("report")
                st.rerun()
            except (OSError, ValueError, TypeError) as error:
                st.error(f"Could not generate the PDF report: {error}", icon=":material/error:")

    report_pdf = st.session_state.get("report_pdf")
    if report_pdf is not None:
        with st.container(border=True, key="card_report_preview"):
            render_card_header(
                ":material/picture_as_pdf:",
                "Report Preview",
                "Review the generated report summary and download the PDF when ready.",
            )
            st.success(
                "Report Generated Successfully",
                icon=":material/check_circle:",
            )

            generated_at = st.session_state.get("report_generated_at")
            generated_at_text = (
                generated_at.strftime("%B %d, %Y at %I:%M %p %Z")
                if isinstance(generated_at, datetime)
                else "Not available"
            )
            report_metadata = (
                ("Report Title", REPORT_TITLE, ":material/description:"),
                ("Date & Time Generated", generated_at_text, ":material/schedule:"),
                (
                    "Dataset Name",
                    st.session_state.get("candidate_name", "Dataset"),
                    ":material/dataset:",
                ),
                (
                    "Problem Type",
                    st.session_state["problem_type"],
                    ":material/auto_awesome:",
                ),
                (
                    "Selected Model",
                    MODEL_DISPLAY_NAMES.get(
                        st.session_state["model_name"],
                        st.session_state["model_name"],
                    ),
                    ":material/smart_toy:",
                ),
                (
                    "Optimization Method",
                    st.session_state.get(
                        "optimization_method_used",
                        DEFAULT_OPTIMIZATION_METHOD,
                    ),
                    ":material/rocket_launch:",
                ),
            )
            for start in range(0, len(report_metadata), 3):
                metadata_cols = st.columns(3, gap="medium")
                for col, (label, value, icon) in zip(
                    metadata_cols,
                    report_metadata[start : start + 3],
                ):
                    col.metric(
                        label,
                        value,
                        icon=icon,
                        border=True,
                        height="stretch",
                    )

        overview = st.session_state["overview_results"]
        dataset_details = overview.get("Dataset Info", {})
        dataset_shape = overview.get("Shape", (0, 0))
        missing_values = overview.get("Missing Values", {})
        missing_count = (
            sum(missing_values.values())
            if isinstance(missing_values, dict)
            else missing_values
        )
        preprocessing_summary = st.session_state["preprocessing_summary"]
        with st.container(border=True, key="card_report_dataset_summary"):
            render_card_header(
                ":material/analytics:",
                "Dataset Summary",
                "Key profile and train/test split details from the generated report.",
            )
            dataset_cols = st.columns(5, gap="medium")
            dataset_cols[0].metric(
                "Rows",
                f"{dataset_details.get('Rows', dataset_shape[0]):,}",
                icon=":material/table_rows:",
                border=True,
                height="stretch",
            )
            dataset_cols[1].metric(
                "Columns",
                f"{dataset_details.get('Columns', dataset_shape[1]):,}",
                icon=":material/view_column:",
                border=True,
                height="stretch",
            )
            dataset_cols[2].metric(
                "Missing Values",
                f"{int(missing_count):,}",
                icon=":material/warning:",
                border=True,
                height="stretch",
            )
            dataset_cols[3].metric(
                "Duplicate Rows",
                f"{int(overview.get('Duplicate Rows', 0)):,}",
                icon=":material/content_copy:",
                border=True,
                height="stretch",
            )
            dataset_cols[4].metric(
                "Train/Test Split",
                preprocessing_summary.get("split_ratio", "Not available"),
                icon=":material/call_split:",
                border=True,
                height="stretch",
            )

        model_info = st.session_state["model_info"]
        model_name = MODEL_DISPLAY_NAMES.get(
            model_info.get("model_name", st.session_state["model_name"]),
            model_info.get("model_name", st.session_state["model_name"]),
        )
        optimization_method = st.session_state.get(
            "optimization_method_used",
            DEFAULT_OPTIMIZATION_METHOD,
        )
        with st.container(border=True, key="card_report_model_summary"):
            render_card_header(
                ":material/smart_toy:",
                "Model Summary",
                "The selected model and training configuration.",
            )
            model_cols = st.columns(4, gap="medium")
            model_cols[0].metric(
                "Model Name",
                model_name,
                icon=":material/model_training:",
                border=True,
                height="stretch",
            )
            model_cols[1].metric(
                "Problem Type",
                st.session_state["problem_type"],
                icon=":material/auto_awesome:",
                border=True,
                height="stretch",
            )
            model_cols[2].metric(
                "Optimization Used",
                optimization_method,
                icon=":material/rocket_launch:",
                border=True,
                height="stretch",
            )
            model_cols[3].metric(
                "Training Status",
                model_info.get("training_status", "Not available"),
                icon=":material/check_circle:",
                border=True,
                height="stretch",
            )

        metrics = st.session_state["evaluation_results"]
        with st.container(border=True, key="card_report_performance"):
            render_card_header(
                ":material/leaderboard:",
                "Performance Summary",
                "Evaluation metrics from the held-out test data.",
            )
            if st.session_state["problem_type"] == CLASSIFICATION:
                metrics_tab, diagnostics_tab = st.tabs(
                    ["Performance Metrics", "Classification Diagnostics"]
                )
                with metrics_tab:
                    metric_cols = st.columns(4, gap="medium")
                    for col, (label, key, icon, _higher_is_better) in zip(
                        metric_cols,
                        _get_evaluation_metric_spec(CLASSIFICATION),
                    ):
                        col.metric(
                            label,
                            _format_report_metric(metrics.get(key)),
                            icon=icon,
                            border=True,
                            height="stretch",
                        )
                with diagnostics_tab:
                    confusion_matrix = metrics.get("Confusion Matrix")
                    classification_report = metrics.get("Classification Report")
                    cm_col, report_col = st.columns([1, 1.4], gap="medium")
                    with cm_col:
                        st.markdown("**Confusion Matrix**")
                        if confusion_matrix is not None:
                            if hasattr(confusion_matrix, "tolist"):
                                confusion_matrix = confusion_matrix.tolist()
                            st.dataframe(
                                pd.DataFrame(confusion_matrix),
                                width="stretch",
                                alt="Model confusion matrix",
                            )
                    with report_col:
                        st.markdown("**Classification Report**")
                        if isinstance(classification_report, dict):
                            report_frame = pd.DataFrame(classification_report).T
                        elif isinstance(classification_report, str):
                            report_frame = pd.read_fwf(
                                StringIO(classification_report),
                                index_col=0,
                            )
                        else:
                            report_frame = pd.DataFrame()
                        if report_frame.empty:
                            st.info("Classification report is unavailable.")
                        else:
                            st.dataframe(
                                report_frame,
                                width="stretch",
                                alt="Per-class precision, recall, F1 score, and support",
                            )
            else:
                metric_cols = st.columns(4, gap="medium")
                for col, (label, key, icon, _higher_is_better) in zip(
                    metric_cols,
                    _get_evaluation_metric_spec(st.session_state["problem_type"]),
                ):
                    col.metric(
                        label,
                        _format_report_metric(metrics.get(key)),
                        icon=icon,
                        border=True,
                        height="stretch",
                    )

        optimization_results = st.session_state.get("optimization_results", {})
        with st.container(border=True, key="card_report_optimization"):
            render_card_header(
                ":material/rocket_launch:",
                "Optimization Summary",
                "Hyperparameter search results, when optimization was performed.",
            )
            if optimization_method == DEFAULT_OPTIMIZATION_METHOD:
                st.info("No optimization was performed.", icon=":material/info:")
            else:
                score = optimization_results.get("Best Score")
                optimization_cols = st.columns([1, 1.5, 1], gap="medium")
                optimization_cols[0].metric(
                    "Optimization Method",
                    optimization_method,
                    icon=":material/tune:",
                    border=True,
                    height="stretch",
                )
                optimization_cols[2].metric(
                    "Best Cross Validation Score",
                    _format_report_metric(score),
                    icon=":material/emoji_events:",
                    border=True,
                    height="stretch",
                )
                with optimization_cols[1]:
                    with st.expander("Best Parameters", expanded=True):
                        best_parameters = optimization_results.get("Best Parameters")
                        if best_parameters:
                            st.json(best_parameters)
                        else:
                            st.caption("No best parameters were recorded.")

        prediction_frame = st.session_state.get("new_predictions")
        if prediction_frame is not None:
            with st.container(border=True, key="card_report_predictions"):
                render_card_header(
                    ":material/online_prediction:",
                    "Prediction Summary",
                    "Batch prediction results saved in this session.",
                )
                st.metric(
                    "Number of Predictions",
                    f"{len(prediction_frame):,}",
                    icon=":material/format_list_numbered:",
                    border=True,
                )
                prediction_source = st.session_state.get("prediction_source")
                prediction_preview = (
                    pd.concat(
                        [
                            prediction_source.reset_index(drop=True),
                            prediction_frame.reset_index(drop=True),
                        ],
                        axis=1,
                    )
                    if prediction_source is not None
                    else prediction_frame
                )
                st.dataframe(
                    prediction_preview.head(10),
                    hide_index=True,
                    width="stretch",
                    alt="Preview of the first 10 prediction results",
                )
                st.download_button(
                    "Download Predictions",
                    data=prediction_preview.to_csv(index=False).encode("utf-8"),
                    file_name="ml_pipeline_predictions.csv",
                    mime="text/csv",
                    icon=":material/download:",
                    type="secondary",
                    width="content",
                )

        with st.container(border=True, key="card_report_information"):
            render_card_header(
                ":material/info:",
                "Report Information",
                "Sections represented in the generated report and preview.",
            )
            st.markdown(
                "- Dataset Summary\n"
                "- Cleaning Summary\n"
                "- EDA Summary\n"
                "- Preprocessing Summary\n"
                "- Model Information\n"
                "- Optimization Results\n"
                "- Evaluation Metrics\n"
                "- Prediction Summary"
            )
            st.caption(
                "Prediction results appear in this dashboard when available; "
                "they are not part of the current PDF report."
            )

        with st.container(border=True, key="card_report_download"):
            render_card_header(
                ":material/download:",
                "Download Report",
                "Download the PDF created by Generate Report.",
            )
            st.download_button(
                "Download PDF Report",
                data=report_pdf,
                file_name="ml_pipeline_report.pdf",
                mime="application/pdf",
                type="primary",
                icon=":material/download:",
                width="stretch",
            )


def main() -> None:
    initialize_session_state()
    inject_custom_css()

    active_step = int(st.session_state.get("active_step", 0))
    if not is_step_unlocked(active_step):
        active_step = 0
        st.session_state["active_step"] = 0

    render_sidebar(active_step)
    render_header(active_step)

    step_renderers = {
        0: render_upload_step,
        1: render_overview_step,
        2: render_eda_step,
        3: render_cleaning_step,
        4: render_preprocessing_step,
        5: render_training_step,
        6: render_optimization_step,
        7: render_evaluation_step,
        8: render_prediction_step,
        9: render_report_step,
    }
    step_renderers[active_step]()


main()
