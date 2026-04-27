"""Pydantic schemas for resume annotation outputs.

Using Pydantic v2 for runtime validation — critical for an LLM pipeline
where the model can return malformed JSON.
"""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field, field_validator


class SectionLabel(str, Enum):
    """Canonical resume section labels.

    Kept intentionally small — the larger the label space, the more the LLM
    drifts. These 8 cover ~95% of resumes seen in benchmarks.
    """

    HEADER = "header"
    SUMMARY = "summary"
    EDUCATION = "education"
    EXPERIENCE = "experience"
    PROJECTS = "projects"
    SKILLS = "skills"
    CERTIFICATIONS = "certifications"
    OTHER = "other"

    @classmethod
    def all_labels(cls) -> list[str]:
        return [label.value for label in cls]


class Entity(BaseModel):
    """A typed entity extracted from inside a section."""

    type: str = Field(..., description="Entity type, e.g. 'company', 'job_title', 'date_range'")
    value: str = Field(..., description="The literal extracted text")
    span_start: int | None = Field(default=None, description="Char offset in original doc")
    span_end: int | None = Field(default=None, description="Char offset in original doc")

    @field_validator("type")
    @classmethod
    def normalize_type(cls, v: str) -> str:
        return v.strip().lower().replace(" ", "_")


class ResumeSection(BaseModel):
    """A labeled chunk of resume text."""

    label: SectionLabel
    text: str = Field(..., min_length=1)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    entities: list[Entity] = Field(default_factory=list)
    chunk_index: int = Field(default=0)

    def __str__(self) -> str:
        preview = self.text[:80].replace("\n", " ")
        return f"[{self.label.value}] ({self.confidence:.2f}) {preview}..."


class ResumeSchema(BaseModel):
    """The full annotated resume — output of the pipeline."""

    source_file: str
    sections: list[ResumeSection]
    model_used: str
    pipeline_version: str = "0.1.0"

    def section_count(self) -> int:
        return len(self.sections)

    def labels(self) -> list[str]:
        return [s.label.value for s in self.sections]

    def to_flat_predictions(self) -> list[tuple[int, str]]:
        """Flatten to (chunk_index, label) pairs for evaluation."""
        return [(s.chunk_index, s.label.value) for s in self.sections]


class GroundTruthAnnotation(BaseModel):
    """Hand-labeled ground truth for evaluation."""

    chunk_index: int
    text: str
    label: SectionLabel


class GroundTruthDocument(BaseModel):
    """A full ground-truth annotated document."""

    source_file: str
    annotations: list[GroundTruthAnnotation]

    def labels_by_index(self) -> dict[int, str]:
        return {a.chunk_index: a.label.value for a in self.annotations}
