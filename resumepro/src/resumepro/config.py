"""Centralized configuration for the ResumePro pipeline."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
GROUND_TRUTH_DIR = DATA_DIR / "ground_truth"
OUTPUT_DIR = DATA_DIR / "output"


@dataclass
class PipelineConfig:
    """Runtime configuration for the annotation pipeline.

    Defaults are tuned for local Ollama development. Override via env vars
    or by passing a custom instance to ResumeAnnotationPipeline.
    """

    # --- LLM settings ---
    model_name: str = field(
        default_factory=lambda: os.getenv("RESUMEPRO_MODEL", "llama3.2:3b")
    )
    ollama_base_url: str = field(
        default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    )
    temperature: float = 0.1  # low temp = deterministic labeling
    request_timeout_seconds: int = 120

    # --- Pipeline behavior ---
    chunk_size: int = 400
    chunk_overlap: int = 50
    max_retries: int = 2

    # --- Evaluation thresholds ---
    target_precision: float = 0.90  # the 90% headline number
    target_recall: float = 0.85

    # --- Paths ---
    output_dir: Path = field(default_factory=lambda: OUTPUT_DIR)
    cache_enabled: bool = True

    # --- Optional offline / mock mode for CI ---
    use_mock_llm: bool = field(
        default_factory=lambda: os.getenv("RESUMEPRO_MOCK", "0") == "1"
    )

    def __post_init__(self) -> None:
        self.output_dir = Path(self.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)


def default_config() -> PipelineConfig:
    """Return a sensible default config for local runs."""
    return PipelineConfig()
