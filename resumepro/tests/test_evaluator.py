"""Tests for the AnnotationEvaluator."""

import pytest

from resumepro.evaluator import AnnotationEvaluator
from resumepro.schema import (
    GroundTruthAnnotation,
    GroundTruthDocument,
    ResumeSchema,
    ResumeSection,
    SectionLabel,
)


def make_prediction(label_pairs, source="test.txt"):
    """label_pairs is list of (chunk_index, SectionLabel)."""
    return ResumeSchema(
        source_file=source,
        model_used="mock",
        sections=[
            ResumeSection(label=lbl, text="x", chunk_index=i)
            for i, lbl in label_pairs
        ],
    )


def make_truth(label_pairs, source="test.txt"):
    return GroundTruthDocument(
        source_file=source,
        annotations=[
            GroundTruthAnnotation(chunk_index=i, text="x", label=lbl)
            for i, lbl in label_pairs
        ],
    )


class TestEvaluator:
    def test_perfect_match_gives_100_percent(self):
        ev = AnnotationEvaluator()
        pairs = [(0, SectionLabel.HEADER), (1, SectionLabel.SKILLS), (2, SectionLabel.EXPERIENCE)]
        report = ev.evaluate(make_prediction(pairs), make_truth(pairs))
        assert report.accuracy == 1.0
        assert report.macro_precision == pytest.approx(1.0)

    def test_all_wrong_gives_zero(self):
        ev = AnnotationEvaluator()
        pred = [(0, SectionLabel.HEADER), (1, SectionLabel.SKILLS)]
        truth = [(0, SectionLabel.EXPERIENCE), (1, SectionLabel.EDUCATION)]
        report = ev.evaluate(make_prediction(pred), make_truth(truth))
        assert report.accuracy == 0.0

    def test_partial_match(self):
        ev = AnnotationEvaluator()
        pred = [(0, SectionLabel.HEADER), (1, SectionLabel.SKILLS), (2, SectionLabel.OTHER)]
        truth = [(0, SectionLabel.HEADER), (1, SectionLabel.SKILLS), (2, SectionLabel.EXPERIENCE)]
        report = ev.evaluate(make_prediction(pred), make_truth(truth))
        assert report.accuracy == pytest.approx(2 / 3)

    def test_no_overlap_raises(self):
        ev = AnnotationEvaluator()
        pred = [(0, SectionLabel.HEADER)]
        truth = [(99, SectionLabel.HEADER)]
        with pytest.raises(ValueError):
            ev.evaluate(make_prediction(pred), make_truth(truth))

    def test_threshold_check(self):
        ev = AnnotationEvaluator(target_precision=0.9)
        pairs = [(0, SectionLabel.HEADER), (1, SectionLabel.SKILLS)]
        report = ev.evaluate(make_prediction(pairs), make_truth(pairs))
        assert report.passes_threshold(0.9) is True
        assert report.passes_threshold(0.99) is True  # 1.0 passes 0.99
        assert report.passes_threshold(1.01) is False  # impossible threshold

    def test_batch_evaluation(self):
        ev = AnnotationEvaluator()
        preds = [
            make_prediction([(0, SectionLabel.HEADER)], source="a.txt"),
            make_prediction([(0, SectionLabel.SKILLS)], source="b.txt"),
        ]
        truths = [
            make_truth([(0, SectionLabel.HEADER)], source="a.txt"),
            make_truth([(0, SectionLabel.SKILLS)], source="b.txt"),
        ]
        per_doc, aggregate = ev.evaluate_batch(preds, truths)
        assert len(per_doc) == 2
        assert aggregate.sample_count == 2
        assert aggregate.accuracy == 1.0

    def test_batch_with_missing_truth(self):
        """Predictions without a matching ground truth are skipped, not an error."""
        ev = AnnotationEvaluator()
        preds = [
            make_prediction([(0, SectionLabel.HEADER)], source="a.txt"),
            make_prediction([(0, SectionLabel.SKILLS)], source="missing.txt"),
        ]
        truths = [make_truth([(0, SectionLabel.HEADER)], source="a.txt")]
        per_doc, aggregate = ev.evaluate_batch(preds, truths)
        # Only the prediction with a matching truth is evaluated
        assert len(per_doc) == 1
        assert per_doc[0].document_name == "a.txt"
        assert aggregate.sample_count == 1
