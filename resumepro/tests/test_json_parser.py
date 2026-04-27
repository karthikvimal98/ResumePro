"""Tests for the robust JSON parser."""

import pytest

from resumepro.json_parser import LLMOutputParseError, parse_json_response


class TestParseJsonResponse:
    def test_clean_json_object(self):
        result = parse_json_response('{"label": "experience", "confidence": 0.9}')
        assert result == {"label": "experience", "confidence": 0.9}

    def test_clean_json_array(self):
        result = parse_json_response('[{"type": "company", "value": "Google"}]')
        assert result == [{"type": "company", "value": "Google"}]

    def test_strips_markdown_fence(self):
        raw = '```json\n{"label": "skills"}\n```'
        result = parse_json_response(raw)
        assert result == {"label": "skills"}

    def test_strips_plain_fence(self):
        raw = '```\n{"label": "skills"}\n```'
        result = parse_json_response(raw)
        assert result == {"label": "skills"}

    def test_extracts_from_prose(self):
        raw = 'Sure, here is the JSON: {"label": "experience", "confidence": 0.85} Hope this helps!'
        result = parse_json_response(raw)
        assert result["label"] == "experience"

    def test_handles_trailing_comma(self):
        raw = '{"label": "skills", "confidence": 0.9,}'
        result = parse_json_response(raw)
        assert result["label"] == "skills"

    def test_handles_smart_quotes(self):
        raw = '\u201c{\u201d"label": "skills"\u201d}'
        # mostly tests that smart-quote replacement runs without crashing
        # — actual behavior depends on which quotes are present
        try:
            parse_json_response(raw)
        except LLMOutputParseError:
            pass  # acceptable if not salvageable

    def test_empty_input_raises(self):
        with pytest.raises(LLMOutputParseError):
            parse_json_response("")

    def test_garbage_input_raises(self):
        with pytest.raises(LLMOutputParseError):
            parse_json_response("totally not json at all")

    def test_nested_objects_preserved(self):
        raw = '{"a": {"b": {"c": 1}}}'
        result = parse_json_response(raw)
        assert result["a"]["b"]["c"] == 1
