"""LLM client abstraction.

Production path: LangChain ChatOllama against a local Ollama server.
Offline / CI path: a deterministic MockLLM that uses keyword heuristics.

The MockLLM is critical — it lets unit tests and GitHub Actions run without
a live Ollama instance, which would be impossible in CI.
"""

from __future__ import annotations

import json
import logging
import re
from abc import ABC, abstractmethod
from typing import Any

from resumepro.config import PipelineConfig
from resumepro.schema import SectionLabel

logger = logging.getLogger(__name__)


class LLMClient(ABC):
    """Abstract LLM client for swappable backends."""

    @abstractmethod
    def invoke(self, prompt: str) -> str:
        """Run a prompt, return raw text response."""


class OllamaClient(LLMClient):
    """LangChain-based Ollama client."""

    def __init__(self, config: PipelineConfig):
        try:
            from langchain_ollama import ChatOllama
        except ImportError as e:  # pragma: no cover
            raise ImportError(
                "langchain_ollama is required. Install with: "
                "pip install langchain-ollama"
            ) from e

        self.config = config
        self._llm = ChatOllama(
            model=config.model_name,
            base_url=config.ollama_base_url,
            temperature=config.temperature,
            timeout=config.request_timeout_seconds,
        )

    def invoke(self, prompt: str) -> str:
        from langchain_core.messages import HumanMessage

        response = self._llm.invoke([HumanMessage(content=prompt)])
        return response.content if hasattr(response, "content") else str(response)


class MockLLM(LLMClient):
    """Deterministic keyword-based fallback for offline runs and tests.

    Not as accurate as the real model, but reliably produces well-formed JSON
    that the pipeline can parse end-to-end. Used for:
    - GitHub Actions CI (no Ollama server available)
    - Unit tests that need predictable outputs
    - Local smoke testing without GPU/CPU cost
    """

    # Keyword heuristics — ordered so more-specific matches win
    KEYWORD_RULES: list[tuple[SectionLabel, list[str]]] = [
        (SectionLabel.HEADER, ["@gmail.com", "@yahoo.com", "linkedin.com/in", "+1 ("]),
        (SectionLabel.EDUCATION, ["bachelor", "master", "ph.d", "gpa", "university", "college"]),
        (SectionLabel.EXPERIENCE, [
            "software engineer", "engineer at", "developer at", "intern at",
            "developed", "engineered", "implemented", "built backend", "led team",
        ]),
        (SectionLabel.PROJECTS, ["project:", "github.com/", "personal project", "side project"]),
        (SectionLabel.SKILLS, [
            "programming languages:", "frameworks:", "tools:", "technologies:",
            "databases:", "cloud:", "languages:",
        ]),
        (SectionLabel.CERTIFICATIONS, ["aws certified", "azure certified", "pmp", "cissp"]),
        (SectionLabel.SUMMARY, ["passionate", "results-driven", "seeking opportunities"]),
    ]

    def invoke(self, prompt: str) -> str:
        # Detect which prompt type we're handling
        if "JSON ARRAY:" in prompt:
            return self._mock_entity_extraction(prompt)
        return self._mock_classification(prompt)

    def _mock_classification(self, prompt: str) -> str:
        # Pull the chunk back out of the prompt (between triple quotes)
        match = re.search(r'"""\s*(.*?)\s*"""', prompt, re.DOTALL)
        chunk = match.group(1) if match else ""
        chunk_lower = chunk.lower()

        scores: dict[SectionLabel, int] = {label: 0 for label in SectionLabel}
        for label, keywords in self.KEYWORD_RULES:
            for kw in keywords:
                if kw in chunk_lower:
                    scores[label] += 1

        best = max(scores.items(), key=lambda kv: kv[1])
        if best[1] == 0:
            chosen = SectionLabel.OTHER
            confidence = 0.4
        else:
            chosen = best[0]
            confidence = min(0.6 + 0.1 * best[1], 0.95)

        return json.dumps({
            "label": chosen.value,
            "confidence": round(confidence, 2),
            "reasoning": f"Mock LLM matched {best[1]} keyword(s) for {chosen.value}",
        })

    def _mock_entity_extraction(self, prompt: str) -> str:
        match = re.search(r'"""\s*(.*?)\s*"""', prompt, re.DOTALL)
        chunk = match.group(1) if match else ""
        entities: list[dict[str, Any]] = []

        # Email
        for m in re.finditer(r"[\w.+-]+@[\w-]+\.[\w.-]+", chunk):
            entities.append({"type": "email", "value": m.group(0)})
        # Phone
        for m in re.finditer(r"\+?\d[\d\s\-().]{8,}\d", chunk):
            entities.append({"type": "phone", "value": m.group(0).strip()})
        # GPA
        for m in re.finditer(r"GPA[:\s]+([\d.]+)", chunk, re.IGNORECASE):
            entities.append({"type": "gpa", "value": m.group(1)})

        return json.dumps(entities)


def build_llm_client(config: PipelineConfig) -> LLMClient:
    """Factory: returns the right backend based on config."""
    if config.use_mock_llm:
        logger.info("Using MockLLM (offline mode)")
        return MockLLM()
    logger.info("Using OllamaClient with model=%s", config.model_name)
    return OllamaClient(config)
