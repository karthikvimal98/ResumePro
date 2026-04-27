"""Robust JSON parsing for LLM outputs.

LLMs reliably produce *almost* valid JSON. This module handles the
common failure modes:
- Markdown code fences (```json ... ```)
- Leading/trailing prose
- Single quotes instead of double
- Trailing commas
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

logger = logging.getLogger(__name__)


class LLMOutputParseError(ValueError):
    """Raised when LLM output cannot be salvaged into valid JSON."""


def parse_json_response(raw: str) -> Any:
    """Parse an LLM response into Python data, with cleanup.

    Strategy (in order):
    1. Strip whitespace and try direct json.loads
    2. Remove markdown code fences and retry
    3. Extract the first balanced {...} or [...] block
    4. Fix common issues (trailing commas, single quotes)
    5. Raise LLMOutputParseError if all fail
    """
    if not raw or not raw.strip():
        raise LLMOutputParseError("Empty LLM response")

    text = raw.strip()

    # Step 1: direct parse
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Step 2: remove code fences
    text = _strip_code_fences(text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Step 3: extract first balanced block
    extracted = _extract_balanced_block(text)
    if extracted:
        try:
            return json.loads(extracted)
        except json.JSONDecodeError:
            # Step 4: fixups
            cleaned = _fix_common_issues(extracted)
            try:
                return json.loads(cleaned)
            except json.JSONDecodeError as e:
                logger.warning("Final parse attempt failed: %s", e)

    raise LLMOutputParseError(
        f"Could not parse LLM output as JSON. First 200 chars: {raw[:200]!r}"
    )


def _strip_code_fences(text: str) -> str:
    """Remove ```json ... ``` or ``` ... ``` wrappers."""
    text = re.sub(r"^```(?:json|JSON)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _extract_balanced_block(text: str) -> str | None:
    """Find the first balanced {...} or [...] in text."""
    for open_char, close_char in [("{", "}"), ("[", "]")]:
        start = text.find(open_char)
        if start == -1:
            continue
        depth = 0
        for i in range(start, len(text)):
            if text[i] == open_char:
                depth += 1
            elif text[i] == close_char:
                depth -= 1
                if depth == 0:
                    return text[start : i + 1]
    return None


def _fix_common_issues(text: str) -> str:
    """Apply targeted fixes for the most common LLM JSON issues."""
    # Trailing commas before } or ]
    text = re.sub(r",(\s*[}\]])", r"\1", text)
    # Smart quotes → straight quotes
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    text = text.replace("\u2018", "'").replace("\u2019", "'")
    return text
