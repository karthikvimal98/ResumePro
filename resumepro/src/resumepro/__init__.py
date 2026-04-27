"""
ResumePro — LLM-powered resume annotation and NLP labeling pipeline.

Provides:
- Document ingestion (PDF, TXT)
- LangChain + Ollama-driven section segmentation
- Structured entity extraction
- scikit-learn-based precision/recall/F1 evaluation
"""

__version__ = "0.1.0"
__author__ = "Karthikvimal Renganathan"

from resumepro.evaluator import AnnotationEvaluator
from resumepro.pipeline import ResumeAnnotationPipeline
from resumepro.schema import ResumeSchema, ResumeSection, SectionLabel

__all__ = [
    "ResumeAnnotationPipeline",
    "ResumeSchema",
    "ResumeSection",
    "SectionLabel",
    "AnnotationEvaluator",
]
