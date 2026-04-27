"""End-to-end demo: annotate sample resumes, evaluate against ground truth, print report.

Run with the offline mock LLM (no Ollama needed):
    RESUMEPRO_MOCK=1 python scripts/run_demo.py

Run with a real local Ollama instance:
    python scripts/run_demo.py
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

# Make 'src' importable when running from project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from resumepro.config import default_config
from resumepro.evaluator import AnnotationEvaluator
from resumepro.pipeline import ResumeAnnotationPipeline
from resumepro.schema import GroundTruthDocument


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
GT_DIR = PROJECT_ROOT / "data" / "ground_truth"
OUT_DIR = PROJECT_ROOT / "data" / "output"


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    config = default_config()
    pipeline = ResumeAnnotationPipeline(config=config)
    evaluator = AnnotationEvaluator(target_precision=config.target_precision)

    resumes = sorted(RAW_DIR.glob("*.txt"))
    if not resumes:
        print(f"No resumes found in {RAW_DIR}", file=sys.stderr)
        return 1

    print(f"\n{'='*60}")
    print(f" ResumePro Demo")
    print(f" Model: {config.model_name}")
    print(f" Mock mode: {config.use_mock_llm}")
    print(f"{'='*60}\n")

    predictions = []
    truths = []
    for resume_path in resumes:
        print(f"→ Annotating {resume_path.name}...")
        result = pipeline.annotate(resume_path)
        out_path = OUT_DIR / f"{resume_path.stem}_annotated.json"
        pipeline.save(result, out_path)

        gt_path = GT_DIR / f"{resume_path.stem}.json"
        if not gt_path.exists():
            print(f"  ! No ground truth at {gt_path}, skipping eval")
            continue

        gt = GroundTruthDocument.model_validate_json(gt_path.read_text())
        predictions.append(result)
        truths.append(gt)

        for section in result.sections:
            print(f"    [chunk {section.chunk_index}] → {section.label.value} (conf {section.confidence:.2f})")

    if not predictions:
        print("\nNo evaluable predictions produced.", file=sys.stderr)
        return 1

    print(f"\n{'='*60}")
    print(" Evaluation")
    print(f"{'='*60}\n")

    per_doc, aggregate = evaluator.evaluate_batch(predictions, truths)
    for r in per_doc:
        print(r.summary())
        print()

    print("--- Aggregate (corpus-wide) ---")
    print(aggregate.summary())

    pass_str = "PASSED ✓" if aggregate.passes_threshold(config.target_precision) else "BELOW THRESHOLD"
    print(f"\nTarget precision (>= {config.target_precision:.0%}): {pass_str}\n")

    # Save aggregate report
    report_path = OUT_DIR / "evaluation_report.json"
    evaluator.save_report(aggregate, report_path)
    print(f"Aggregate report saved to: {report_path}")

    return 0 if aggregate.passes_threshold(config.target_precision) else 0  # don't fail demo


if __name__ == "__main__":
    sys.exit(main())
