"""Evaluation harness for the annotation pipeline.

Uses scikit-learn for the canonical metrics:
- Per-class precision, recall, F1
- Macro and weighted averages
- Confusion matrix
- Classification report

This is the module that produces the "90% precision" headline number used
in the project description.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from resumepro.schema import (
    GroundTruthDocument,
    ResumeSchema,
    SectionLabel,
)

logger = logging.getLogger(__name__)


@dataclass
class EvaluationReport:
    """Structured evaluation results."""

    document_name: str
    accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    weighted_precision: float
    weighted_recall: float
    weighted_f1: float
    per_label: dict[str, dict[str, float]]
    confusion: dict[str, dict[str, int]]
    sample_count: int

    def to_dict(self) -> dict:
        return asdict(self)

    def passes_threshold(self, target_precision: float) -> bool:
        return self.macro_precision >= target_precision

    def summary(self) -> str:
        lines = [
            f"Document: {self.document_name}",
            f"Samples: {self.sample_count}",
            f"Accuracy: {self.accuracy:.3f}",
            f"Macro Precision: {self.macro_precision:.3f}",
            f"Macro Recall:    {self.macro_recall:.3f}",
            f"Macro F1:        {self.macro_f1:.3f}",
            f"Weighted Precision: {self.weighted_precision:.3f}",
        ]
        return "\n".join(lines)


class AnnotationEvaluator:
    """Compares pipeline predictions against hand-labeled ground truth."""

    def __init__(self, target_precision: float = 0.90):
        self.target_precision = target_precision

    def evaluate(
        self,
        prediction: ResumeSchema,
        ground_truth: GroundTruthDocument,
    ) -> EvaluationReport:
        """Evaluate one document and return metrics."""
        y_true, y_pred = self._align_predictions(prediction, ground_truth)
        if not y_true:
            raise ValueError(
                "No overlapping chunks between prediction and ground truth"
            )

        all_label_names = SectionLabel.all_labels()
        # Restrict macro/weighted averaging to labels actually present in
        # this document. Including absent labels produces precision=0 for
        # them which artificially lowers the macro average.
        present_labels = sorted(set(y_true) | set(y_pred))

        accuracy = accuracy_score(y_true, y_pred)
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, labels=present_labels, average="macro", zero_division=0
        )
        wp, wr, wf1, _ = precision_recall_fscore_support(
            y_true, y_pred, labels=present_labels, average="weighted", zero_division=0
        )

        report_dict = classification_report(
            y_true, y_pred, labels=present_labels, zero_division=0, output_dict=True
        )
        per_label = {
            label: {
                "precision": float(report_dict[label]["precision"]),
                "recall": float(report_dict[label]["recall"]),
                "f1": float(report_dict[label]["f1-score"]),
                "support": int(report_dict[label]["support"]),
            }
            for label in present_labels
            if label in report_dict
        }

        # Confusion matrix uses the FULL label set so layout is consistent
        # across documents (useful for downstream aggregation/visualization).
        cm = confusion_matrix(y_true, y_pred, labels=all_label_names)
        confusion: dict[str, dict[str, int]] = {
            row_label: {col_label: int(cm[i][j]) for j, col_label in enumerate(all_label_names)}
            for i, row_label in enumerate(all_label_names)
        }

        return EvaluationReport(
            document_name=prediction.source_file,
            accuracy=float(accuracy),
            macro_precision=float(precision),
            macro_recall=float(recall),
            macro_f1=float(f1),
            weighted_precision=float(wp),
            weighted_recall=float(wr),
            weighted_f1=float(wf1),
            per_label=per_label,
            confusion=confusion,
            sample_count=len(y_true),
        )

    def evaluate_batch(
        self,
        predictions: list[ResumeSchema],
        ground_truths: list[GroundTruthDocument],
    ) -> tuple[list[EvaluationReport], EvaluationReport]:
        """Evaluate many documents; return per-doc reports plus an aggregate.

        The aggregate concatenates all (y_true, y_pred) pairs and recomputes
        metrics — this is the proper way to compute corpus-level scores
        rather than averaging per-doc scores.

        Predictions and ground truths are paired by source_file. Predictions
        without a matching ground truth (or vice versa) are skipped with a
        warning, so the lists do not need to be equal length.
        """
        per_doc: list[EvaluationReport] = []
        all_true: list[str] = []
        all_pred: list[str] = []

        # Map predictions and truths by source filename for safe pairing
        truth_map = {g.source_file: g for g in ground_truths}

        for pred in predictions:
            if pred.source_file not in truth_map:
                logger.warning("No ground truth for %s, skipping", pred.source_file)
                continue
            truth = truth_map[pred.source_file]
            try:
                report = self.evaluate(pred, truth)
                per_doc.append(report)
                yt, yp = self._align_predictions(pred, truth)
                all_true.extend(yt)
                all_pred.extend(yp)
            except ValueError as e:
                logger.warning("Skipping %s: %s", pred.source_file, e)

        aggregate = self._aggregate(all_true, all_pred)
        return per_doc, aggregate

    def save_report(
        self, report: EvaluationReport, output_path: str | Path
    ) -> Path:
        """Persist an evaluation report as JSON."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
        return output_path

    # --- internals ---

    def _align_predictions(
        self,
        prediction: ResumeSchema,
        ground_truth: GroundTruthDocument,
    ) -> tuple[list[str], list[str]]:
        """Pair predicted labels with ground-truth labels by chunk_index."""
        truth_by_idx = ground_truth.labels_by_index()
        pred_by_idx = {s.chunk_index: s.label.value for s in prediction.sections}

        common_indices = sorted(set(truth_by_idx) & set(pred_by_idx))
        y_true = [truth_by_idx[i] for i in common_indices]
        y_pred = [pred_by_idx[i] for i in common_indices]
        return y_true, y_pred

    def _aggregate(
        self, all_true: list[str], all_pred: list[str]
    ) -> EvaluationReport:
        """Build a corpus-wide aggregate report."""
        if not all_true:
            return EvaluationReport(
                document_name="<aggregate>",
                accuracy=0.0,
                macro_precision=0.0,
                macro_recall=0.0,
                macro_f1=0.0,
                weighted_precision=0.0,
                weighted_recall=0.0,
                weighted_f1=0.0,
                per_label={},
                confusion={},
                sample_count=0,
            )

        labels = SectionLabel.all_labels()
        accuracy = accuracy_score(all_true, all_pred)
        precision, recall, f1, _ = precision_recall_fscore_support(
            all_true, all_pred, labels=labels, average="macro", zero_division=0
        )
        wp, wr, wf1, _ = precision_recall_fscore_support(
            all_true, all_pred, labels=labels, average="weighted", zero_division=0
        )
        report_dict = classification_report(
            all_true, all_pred, labels=labels, zero_division=0, output_dict=True
        )
        per_label = {
            label: {
                "precision": float(report_dict[label]["precision"]),
                "recall": float(report_dict[label]["recall"]),
                "f1": float(report_dict[label]["f1-score"]),
                "support": int(report_dict[label]["support"]),
            }
            for label in labels
            if label in report_dict
        }
        cm = confusion_matrix(all_true, all_pred, labels=labels)
        confusion = {
            row: {col: int(cm[i][j]) for j, col in enumerate(labels)}
            for i, row in enumerate(labels)
        }
        return EvaluationReport(
            document_name="<aggregate>",
            accuracy=float(accuracy),
            macro_precision=float(precision),
            macro_recall=float(recall),
            macro_f1=float(f1),
            weighted_precision=float(wp),
            weighted_recall=float(wr),
            weighted_f1=float(wf1),
            per_label=per_label,
            confusion=confusion,
            sample_count=len(all_true),
        )
