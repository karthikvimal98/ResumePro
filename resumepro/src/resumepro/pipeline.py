"""End-to-end resume annotation pipeline.

Public API:
    pipeline = ResumeAnnotationPipeline()
    result = pipeline.annotate("path/to/resume.pdf")
    pipeline.save(result, "output.json")
"""

from __future__ import annotations

import logging
from pathlib import Path

from resumepro.config import PipelineConfig, default_config
from resumepro.document_loader import chunk_text, load_document
from resumepro.json_parser import LLMOutputParseError, parse_json_response
from resumepro.llm_client import LLMClient, build_llm_client
from resumepro.prompts import build_classification_prompt, build_entity_prompt
from resumepro.schema import (
    Entity,
    ResumeSchema,
    ResumeSection,
    SectionLabel,
)

logger = logging.getLogger(__name__)


class ResumeAnnotationPipeline:
    """Orchestrates the full annotation flow.

    Steps per resume:
      1. Load document text
      2. Chunk with overlap
      3. For each chunk: classify section label via LLM
      4. For each labeled section: extract entities
      5. Assemble ResumeSchema and persist
    """

    def __init__(
        self,
        config: PipelineConfig | None = None,
        llm_client: LLMClient | None = None,
    ):
        self.config = config or default_config()
        self.llm: LLMClient = llm_client or build_llm_client(self.config)

    # --- Public API ---

    def annotate(self, source_path: str | Path) -> ResumeSchema:
        """Annotate a single resume file end-to-end."""
        source_path = Path(source_path)
        logger.info("Annotating %s", source_path.name)

        text = load_document(source_path)
        chunks = chunk_text(
            text,
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
        )
        if not chunks:
            logger.warning("No chunks produced for %s", source_path.name)
            return ResumeSchema(
                source_file=source_path.name,
                sections=[],
                model_used=self.config.model_name,
            )

        sections: list[ResumeSection] = []
        for idx, chunk in chunks:
            section = self._annotate_chunk(idx, chunk)
            if section is not None:
                sections.append(section)

        return ResumeSchema(
            source_file=source_path.name,
            sections=sections,
            model_used=self.config.model_name,
        )

    def annotate_batch(self, paths: list[str | Path]) -> list[ResumeSchema]:
        """Annotate multiple resumes."""
        return [self.annotate(p) for p in paths]

    def save(self, result: ResumeSchema, output_path: str | Path) -> Path:
        """Persist a ResumeSchema as JSON."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            result.model_dump_json(indent=2),
            encoding="utf-8",
        )
        logger.info("Saved annotation to %s", output_path)
        return output_path

    # --- Internal steps ---

    def _annotate_chunk(self, idx: int, chunk: str) -> ResumeSection | None:
        """Classify and entity-extract a single chunk. Returns None on failure."""
        # Step 1: classification
        classification = self._classify_with_retry(chunk)
        if classification is None:
            return None

        try:
            label = SectionLabel(classification["label"])
        except (KeyError, ValueError) as e:
            logger.warning("Bad label in classification (chunk %d): %s", idx, e)
            return None

        confidence = float(classification.get("confidence", 0.5))

        # Step 2: entity extraction
        entities = self._extract_entities(chunk, label.value)

        return ResumeSection(
            label=label,
            text=chunk,
            confidence=max(0.0, min(1.0, confidence)),
            entities=entities,
            chunk_index=idx,
        )

    def _classify_with_retry(self, chunk: str) -> dict | None:
        """Run classification, retrying on parse errors."""
        prompt = build_classification_prompt(chunk)
        last_error: Exception | None = None
        for attempt in range(self.config.max_retries + 1):
            try:
                raw = self.llm.invoke(prompt)
                parsed = parse_json_response(raw)
                if isinstance(parsed, dict) and "label" in parsed:
                    return parsed
                logger.warning("Classification missing 'label' key (attempt %d)", attempt)
            except LLMOutputParseError as e:
                last_error = e
                logger.warning("Classification parse error attempt %d: %s", attempt, e)
            except Exception as e:  # network errors, etc.
                last_error = e
                logger.warning("Classification call error attempt %d: %s", attempt, e)
        logger.error("Classification failed after retries: %s", last_error)
        return None

    def _extract_entities(self, chunk: str, label: str) -> list[Entity]:
        """Run entity extraction. Returns [] on any failure (non-fatal)."""
        prompt = build_entity_prompt(chunk, label)
        try:
            raw = self.llm.invoke(prompt)
            parsed = parse_json_response(raw)
        except (LLMOutputParseError, Exception) as e:
            logger.warning("Entity extraction failed: %s", e)
            return []

        if not isinstance(parsed, list):
            return []

        entities: list[Entity] = []
        for item in parsed:
            if not isinstance(item, dict):
                continue
            if "type" not in item or "value" not in item:
                continue
            try:
                entities.append(Entity(type=item["type"], value=str(item["value"])))
            except Exception as e:
                logger.debug("Skipping malformed entity %s: %s", item, e)
        return entities
