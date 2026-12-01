from datetime import datetime
from io import BytesIO
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    Preformatted,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from ml_pipeline.config import (
    CLASSIFICATION,
    DEFAULT_OPTIMIZATION_METHOD,
    ENCODING_METHOD,
    REPORT_TITLE,
    SCALING_METHOD,
    TEST_SIZE,
)


class ReportGenerator:
    def __init__(
        self,
        dataset_info,
        eda_figures,
        cleaning_summary,
        preprocessing_summary,
        model_info,
        optimization_results,
        evaluation_metrics,
        problem_type,
        target_column,
        optimization_method=DEFAULT_OPTIMIZATION_METHOD,
        project_title=REPORT_TITLE,
    ):
        self.dataset_info = dataset_info
        self.eda_figures = eda_figures
        self.cleaning_summary = cleaning_summary
        self.preprocessing_summary = preprocessing_summary
        self.model_info = model_info
        self.optimization_results = optimization_results
        self.evaluation_metrics = evaluation_metrics
        self.problem_type = problem_type
        self.target_column = target_column
        self.optimization_method = optimization_method
        self.project_title = project_title
        self.styles = getSampleStyleSheet()
        self.styles.add(
            ParagraphStyle(
                name="ReportCoverTitle",
                parent=self.styles["Title"],
                alignment=TA_CENTER,
                textColor=colors.HexColor("#183153"),
                spaceAfter=18,
            )
        )
        self.styles.add(
            ParagraphStyle(
                name="SectionHeading",
                parent=self.styles["Heading1"],
                textColor=colors.HexColor("#183153"),
                spaceBefore=10,
                spaceAfter=8,
            )
        )
        self.styles.add(
            ParagraphStyle(
                name="TableHeader",
                parent=self.styles["BodyText"],
                textColor=colors.white,
                fontName="Helvetica-Bold",
            )
        )

    def _paragraph(self, value, style="BodyText"):
        return Paragraph(escape(str(value)), self.styles[style])

    def _table(self, rows):
        paragraph_rows = []
        for row_index, row in enumerate(rows):
            style = "TableHeader" if row_index == 0 else "BodyText"
            paragraph_rows.append(
                [self._paragraph(value, style) for value in row]
            )
        column_width = (A4[0] - 1.4 * inch) / len(rows[0])
        table = Table(
            paragraph_rows,
            colWidths=[column_width] * len(rows[0]),
            hAlign="LEFT",
            repeatRows=1,
        )
        table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#183153")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#D7DFEA")),
                    (
                        "ROWBACKGROUNDS",
                        (0, 1),
                        (-1, -1),
                        [colors.white, colors.HexColor("#F3F6FA")],
                    ),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 8),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                    ("TOPPADDING", (0, 0), (-1, -1), 7),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                ]
            )
        )
        return table

    def _add_cover_page(self, story):
        story.extend([Spacer(1, 1.5 * inch)])
        story.append(self._paragraph(self.project_title, "ReportCoverTitle"))
        story.append(
            self._paragraph(
                "End-to-end machine learning pipeline summary",
                "Heading2",
            )
        )
        story.extend([Spacer(1, 0.35 * inch)])
        cover_rows = [
            ["Project detail", "Value"],
            [
                "Generated",
                datetime.now().astimezone().strftime("%Y-%m-%d %H:%M %Z"),
            ],
            ["Problem type", self.problem_type],
        ]
        story.append(self._table(cover_rows))
        story.append(PageBreak())

    def _add_dataset_overview(self, story):
        overview = self.dataset_info
        dataset_details = overview.get("Dataset Info", {})
        shape = overview.get("Shape", (0, 0))
        missing_values = overview.get("Missing Values", {})
        if isinstance(missing_values, dict):
            missing_count = sum(missing_values.values())
        else:
            missing_count = missing_values

        rows = [
            ["Dataset detail", "Value"],
            ["Number of rows", dataset_details.get("Rows", shape[0])],
            ["Number of columns", dataset_details.get("Columns", shape[1])],
            ["Target column", self.target_column],
            ["Missing values", missing_count],
            ["Duplicate rows", overview.get("Duplicate Rows", 0)],
            ["Dataset shape", f"{shape[0]} × {shape[1]}"],
        ]
        story.extend(
            [
                self._paragraph("Dataset overview", "SectionHeading"),
                self._table(rows),
                Spacer(1, 12),
            ]
        )

    def _add_cleaning_summary(self, story):
        summary = self.cleaning_summary
        rows = [
            ["Cleaning operation", "Summary"],
            ["Duplicate rows removed", summary.get("duplicate_rows_removed", 0)],
            [
                "Missing values handled",
                summary.get("missing_values_handled", "No"),
            ],
            ["Outliers removed using IQR", summary.get("outliers_removed", 0)],
            [
                "Columns removed",
                ", ".join(summary.get("columns_removed", [])) or "None",
            ],
            ["Final dataset shape", summary.get("final_shape", "Not available")],
        ]
        story.extend(
            [
                self._paragraph("Data cleaning summary", "SectionHeading"),
                self._table(rows),
                Spacer(1, 12),
            ]
        )

    def _add_eda(self, story):
        story.append(self._paragraph("Exploratory data analysis", "SectionHeading"))
        if not self.eda_figures:
            story.append(self._paragraph("No EDA figures were provided."))
            return

        for title, figure in self.eda_figures.items():
            image_buffer = BytesIO()
            figure.savefig(image_buffer, format="png", dpi=150, bbox_inches="tight")
            image_buffer.seek(0)
            story.append(
                KeepTogether(
                    [
                        Image(
                            image_buffer,
                            width=6.4 * inch,
                            height=3.7 * inch,
                            kind="proportional",
                        ),
                        self._paragraph(title, "Italic"),
                    ]
                )
            )
            story.append(Spacer(1, 10))

    def _add_preprocessing_summary(self, story):
        summary = self.preprocessing_summary
        rows = [
            ["Preprocessing detail", "Value"],
            ["Problem type", summary.get("problem_type", self.problem_type)],
            [
                "Train/test split ratio",
                summary.get(
                    "split_ratio",
                    f"{1 - TEST_SIZE:.0%} / {TEST_SIZE:.0%}",
                ),
            ],
            [
                "Training dataset shape",
                summary.get("training_shape", "Not available"),
            ],
            [
                "Testing dataset shape",
                summary.get("testing_shape", "Not available"),
            ],
            [
                "Numerical features",
                summary.get("numerical_features", "Not available"),
            ],
            [
                "Categorical features",
                summary.get("categorical_features", "Not available"),
            ],
            [
                "Features after OneHotEncoding",
                summary.get("encoded_features", "Not available"),
            ],
            ["Scaling method", summary.get("scaling_method", SCALING_METHOD)],
            ["Encoding method", summary.get("encoding_method", ENCODING_METHOD)],
        ]
        story.extend(
            [
                self._paragraph("Preprocessing summary", "SectionHeading"),
                self._table(rows),
                Spacer(1, 12),
            ]
        )

    def _add_model_training(self, story):
        rows = [
            ["Training detail", "Value"],
            ["Selected model", self.model_info.get("model_name", "Not available")],
            ["Training status", self.model_info.get("training_status", "Complete")],
            [
                "Training samples",
                self.model_info.get("training_samples", "Not available"),
            ],
            [
                "Testing samples",
                self.model_info.get("testing_samples", "Not available"),
            ],
        ]
        story.extend(
            [
                self._paragraph("Model training", "SectionHeading"),
                self._table(rows),
                Spacer(1, 12),
            ]
        )

    def _add_model_optimization(self, story):
        story.append(self._paragraph("Model optimization", "SectionHeading"))
        if self.optimization_method == DEFAULT_OPTIMIZATION_METHOD:
            story.append(
                self._paragraph("No Hyperparameter Optimization Performed")
            )
        else:
            results = self.optimization_results or {}
            rows = [
                ["Optimization detail", "Value"],
                ["Method", self.optimization_method],
                [
                    "Best parameters",
                    results.get("Best Parameters", "Not available"),
                ],
                [
                    "Best cross-validation score",
                    results.get("Best Score", "Not available"),
                ],
            ]
            story.append(self._table(rows))
        story.append(Spacer(1, 12))

    def _add_model_evaluation(self, story):
        story.append(self._paragraph("Model evaluation", "SectionHeading"))
        metrics = self.evaluation_metrics
        if self.problem_type == CLASSIFICATION:
            rows = [
                ["Metric", "Value"],
                ["Accuracy", metrics.get("Accuracy", "Not available")],
                ["Precision", metrics.get("Precision", "Not available")],
                ["Recall", metrics.get("Recall", "Not available")],
                ["F1 Score", metrics.get("F1 Score", "Not available")],
            ]
            story.append(self._table(rows))
            story.append(Spacer(1, 10))
            if "Confusion Matrix" in metrics:
                matrix = metrics["Confusion Matrix"]
                if hasattr(matrix, "tolist"):
                    matrix = matrix.tolist()
                story.append(self._paragraph("Confusion matrix", "Heading2"))
                matrix_rows = [[""] + list(range(len(matrix)))]
                matrix_rows.extend(
                    [index] + list(row) for index, row in enumerate(matrix)
                )
                story.append(self._table(matrix_rows))
            if metrics.get("Classification Report"):
                story.append(Spacer(1, 10))
                story.append(self._paragraph("Classification report", "Heading2"))
                story.append(
                    Preformatted(
                        escape(str(metrics["Classification Report"])),
                        self.styles["Code"],
                    )
                )
        else:
            rows = [
                ["Metric", "Value"],
                ["MAE", metrics.get("MAE", "Not available")],
                ["MSE", metrics.get("MSE", "Not available")],
                ["RMSE", metrics.get("RMSE", "Not available")],
                ["R² Score", metrics.get("R2 Score", "Not available")],
            ]
            story.append(self._table(rows))
        story.append(Spacer(1, 12))

    def _add_conclusion(self, story):
        metrics = self.evaluation_metrics
        final_score_name = (
            "Accuracy" if self.problem_type == CLASSIFICATION else "R2 Score"
        )
        final_score = metrics.get(final_score_name, "Not available")
        dataset_shape = self.dataset_info.get(
            "Shape",
            ("Not available", "Not available"),
        )
        optimization_summary = (
            "No Hyperparameter Optimization Performed"
            if self.optimization_method == DEFAULT_OPTIMIZATION_METHOD
            else self.optimization_method
        )
        conclusion_rows = [
            ["Conclusion detail", "Value"],
            ["Problem type", self.problem_type],
            [
                "Dataset size",
                f"{dataset_shape[0]} rows × {dataset_shape[1]} columns",
            ],
            ["Selected model", self.model_info.get("model_name", "Not available")],
            ["Optimization", optimization_summary],
            [final_score_name, final_score],
        ]
        story.extend(
            [
                self._paragraph("Conclusion", "SectionHeading"),
                self._table(conclusion_rows),
                Spacer(1, 12),
                self._paragraph(
                    "The machine learning pipeline completed successfully."
                ),
            ]
        )

    def generate_report(self, output_path=None):
        """Build and return the PDF bytes, optionally saving them to a file."""
        output = BytesIO()
        document = SimpleDocTemplate(
            output,
            pagesize=A4,
            rightMargin=0.7 * inch,
            leftMargin=0.7 * inch,
            topMargin=0.65 * inch,
            bottomMargin=0.65 * inch,
            title=self.project_title,
        )
        story = []
        self._add_cover_page(story)
        self._add_dataset_overview(story)
        self._add_cleaning_summary(story)
        self._add_eda(story)
        self._add_preprocessing_summary(story)
        self._add_model_training(story)
        self._add_model_optimization(story)
        self._add_model_evaluation(story)
        self._add_conclusion(story)
        document.build(story)
        pdf = output.getvalue()
        if output_path is not None:
            with open(output_path, "wb") as file:
                file.write(pdf)
        return pdf