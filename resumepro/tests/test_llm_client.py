"""Tests for the MockLLM keyword classifier."""

import json

from resumepro.llm_client import MockLLM
from resumepro.prompts import build_classification_prompt, build_entity_prompt


class TestMockLLMClassification:
    def setup_method(self):
        self.llm = MockLLM()

    def test_classifies_skills_chunk(self):
        chunk = "Programming Languages: Python, Java, Go\nFrameworks: React, Django"
        raw = self.llm.invoke(build_classification_prompt(chunk))
        result = json.loads(raw)
        assert result["label"] == "skills"
        assert 0.0 <= result["confidence"] <= 1.0

    def test_classifies_experience_chunk(self):
        chunk = "Software Engineer at Google\nDeveloped distributed systems\nLed team of 4"
        raw = self.llm.invoke(build_classification_prompt(chunk))
        result = json.loads(raw)
        assert result["label"] == "experience"

    def test_classifies_education_chunk(self):
        chunk = "Bachelor of Science, Computer Science\nStanford University\nGPA: 3.9"
        raw = self.llm.invoke(build_classification_prompt(chunk))
        result = json.loads(raw)
        assert result["label"] == "education"

    def test_classifies_header_chunk(self):
        chunk = "John Doe\njohn.doe@gmail.com\n+1 (555) 123-4567\nlinkedin.com/in/johndoe"
        raw = self.llm.invoke(build_classification_prompt(chunk))
        result = json.loads(raw)
        assert result["label"] == "header"

    def test_unknown_falls_to_other(self):
        chunk = "This is just random prose with no signal at all xyz"
        raw = self.llm.invoke(build_classification_prompt(chunk))
        result = json.loads(raw)
        assert result["label"] == "other"


class TestMockLLMEntityExtraction:
    def setup_method(self):
        self.llm = MockLLM()

    def test_extracts_email(self):
        chunk = "Contact: jane.smith@example.com for more info"
        raw = self.llm.invoke(build_entity_prompt(chunk, "header"))
        result = json.loads(raw)
        emails = [e for e in result if e["type"] == "email"]
        assert len(emails) == 1
        assert emails[0]["value"] == "jane.smith@example.com"

    def test_extracts_gpa(self):
        chunk = "Bachelor's degree, GPA: 3.85"
        raw = self.llm.invoke(build_entity_prompt(chunk, "education"))
        result = json.loads(raw)
        gpas = [e for e in result if e["type"] == "gpa"]
        assert len(gpas) == 1

    def test_no_entities_returns_empty_array(self):
        chunk = "xyz"
        raw = self.llm.invoke(build_entity_prompt(chunk, "other"))
        result = json.loads(raw)
        assert result == []
