"""End-to-end pipeline tests using the offline MockLLM."""


import pytest

from resumepro.config import PipelineConfig
from resumepro.pipeline import ResumeAnnotationPipeline
from resumepro.schema import ResumeSchema, SectionLabel


@pytest.fixture
def mock_pipeline():
    config = PipelineConfig(use_mock_llm=True)
    return ResumeAnnotationPipeline(config=config)


@pytest.fixture
def sample_resume(tmp_path):
    text = """John Doe
john.doe@gmail.com
+1 (555) 555-5555
linkedin.com/in/johndoe



EDUCATION
Bachelor of Science, Computer Science
Stanford University
Sep 2018 - May 2022
GPA: 3.9 / 4.0

Master of Science, Artificial Intelligence
Carnegie Mellon University
Sep 2022 - May 2024
GPA: 3.95 / 4.0



EXPERIENCE
Software Engineer at Google
Mountain View, CA
Jun 2024 - Present
- Developed scalable backend services serving 50M+ daily users
- Led team of 4 engineers on cross-functional ML infrastructure project
- Reduced latency by 35% through database query optimization



Software Engineer Intern at Meta
Menlo Park, CA
Jun 2023 - Aug 2023
- Built React dashboard for ad performance analytics
- Migrated legacy services to gRPC architecture



SKILLS
Programming Languages: Python, Go, Java, TypeScript, Rust
Frameworks: React, Django, FastAPI, Spring Boot, Node.js
Databases: PostgreSQL, MongoDB, Redis, BigQuery
Cloud: AWS, GCP, Azure, Kubernetes, Docker
"""
    f = tmp_path / "r.txt"
    f.write_text(text)
    return f


class TestPipelineEndToEnd:
    def test_returns_resume_schema(self, mock_pipeline, sample_resume):
        result = mock_pipeline.annotate(sample_resume)
        assert isinstance(result, ResumeSchema)
        assert result.source_file == "r.txt"

    def test_produces_multiple_sections(self, mock_pipeline, sample_resume):
        result = mock_pipeline.annotate(sample_resume)
        assert result.section_count() >= 2

    def test_save_creates_file(self, mock_pipeline, sample_resume, tmp_path):
        result = mock_pipeline.annotate(sample_resume)
        out = tmp_path / "out.json"
        path = mock_pipeline.save(result, out)
        assert path.exists()
        assert path.stat().st_size > 0

    def test_chunks_have_indices(self, mock_pipeline, sample_resume):
        result = mock_pipeline.annotate(sample_resume)
        indices = [s.chunk_index for s in result.sections]
        assert indices == sorted(indices)
        assert all(isinstance(i, int) for i in indices)

    def test_each_section_has_valid_label(self, mock_pipeline, sample_resume):
        result = mock_pipeline.annotate(sample_resume)
        for section in result.sections:
            assert isinstance(section.label, SectionLabel)
            assert 0.0 <= section.confidence <= 1.0
