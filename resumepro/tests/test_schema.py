"""Tests for Pydantic schemas."""

import pytest
from pydantic import ValidationError

from resumepro.schema import (
    Entity,
    GroundTruthAnnotation,
    GroundTruthDocument,
    ResumeSchema,
    ResumeSection,
    SectionLabel,
)


class TestSectionLabel:
    def test_all_labels_returns_list(self):
        labels = SectionLabel.all_labels()
        assert isinstance(labels, list)
        assert "experience" in labels
        assert "skills" in labels

    def test_invalid_label_raises(self):
        with pytest.raises(ValueError):
            SectionLabel("not_a_real_label")


class TestEntity:
    def test_basic_entity(self):
        e = Entity(type="company", value="Google")
        assert e.type == "company"
        assert e.value == "Google"

    def test_normalizes_type(self):
        e = Entity(type="  Job Title  ", value="Engineer")
        assert e.type == "job_title"


class TestResumeSection:
    def test_basic_section(self):
        s = ResumeSection(
            label=SectionLabel.SKILLS,
            text="Python, Go, Rust",
            confidence=0.95,
            chunk_index=3,
        )
        assert s.label == SectionLabel.SKILLS
        assert s.confidence == 0.95
        assert s.entities == []

    def test_empty_text_rejected(self):
        with pytest.raises(ValidationError):
            ResumeSection(label=SectionLabel.SKILLS, text="")

    def test_confidence_clamped(self):
        with pytest.raises(ValidationError):
            ResumeSection(label=SectionLabel.SKILLS, text="x", confidence=1.5)


class TestResumeSchema:
    def test_section_count(self):
        schema = ResumeSchema(
            source_file="test.txt",
            sections=[
                ResumeSection(label=SectionLabel.HEADER, text="x", chunk_index=0),
                ResumeSection(label=SectionLabel.SKILLS, text="y", chunk_index=1),
            ],
            model_used="test",
        )
        assert schema.section_count() == 2
        assert schema.labels() == ["header", "skills"]


class TestGroundTruth:
    def test_labels_by_index(self):
        gt = GroundTruthDocument(
            source_file="test.txt",
            annotations=[
                GroundTruthAnnotation(chunk_index=0, text="x", label=SectionLabel.HEADER),
                GroundTruthAnnotation(chunk_index=1, text="y", label=SectionLabel.SKILLS),
            ],
        )
        assert gt.labels_by_index() == {0: "header", 1: "skills"}
