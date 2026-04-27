"""Command-line interface for ResumePro.

Usage:
    python -m resumepro.cli annotate path/to/resume.pdf -o output.json
    python -m resumepro.cli evaluate predictions/ ground_truth/ -o report.json
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from resumepro.config import default_config
from resumepro.evaluator import AnnotationEvaluator
from resumepro.pipeline import ResumeAnnotationPipeline
from resumepro.schema import GroundTruthDocument, ResumeSchema


def setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )


def cmd_annotate(args: argparse.Namespace) -> int:
    config = default_config()
    if args.mock:
        config.use_mock_llm = True
    if args.model:
        config.model_name = args.model

    pipeline = ResumeAnnotationPipeline(config=config)
    result = pipeline.annotate(args.input)

    output_path = Path(args.output) if args.output else config.output_dir / f"{Path(args.input).stem}_annotated.json"
    pipeline.save(result, output_path)

    print(f"\n✓ Annotated {result.section_count()} sections")
    print(f"  Labels: {result.labels()}")
    print(f"  Output: {output_path}")
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    pred_dir = Path(args.predictions_dir)
    truth_dir = Path(args.ground_truth_dir)

    predictions: list[ResumeSchema] = []
    truths: list[GroundTruthDocument] = []

    # Only files with "_annotated" suffix are predictions.
    # This guards against picking up evaluation_report.json or other artifacts
    # that happen to share the directory.
    for f in sorted(pred_dir.glob("*_annotated.json")):
        try:
            predictions.append(ResumeSchema.model_validate_json(f.read_text()))
        except Exception as e:
            print(f"Warning: skipping {f.name} (not a valid ResumeSchema: {e})", file=sys.stderr)

    for f in sorted(truth_dir.glob("*.json")):
        try:
            truths.append(GroundTruthDocument.model_validate_json(f.read_text()))
        except Exception as e:
            print(f"Warning: skipping {f.name} (not a valid GroundTruthDocument: {e})", file=sys.stderr)

    if not predictions or not truths:
        print(f"Error: empty predictions ({len(predictions)}) or truths ({len(truths)})", file=sys.stderr)
        return 1

    evaluator = AnnotationEvaluator(target_precision=args.target_precision)
    per_doc, aggregate = evaluator.evaluate_batch(predictions, truths)

    print("\n=== Per-document Reports ===")
    for r in per_doc:
        print(r.summary())
        print()

    print("=== Aggregate (corpus-wide) ===")
    print(aggregate.summary())

    pass_str = "PASSED" if aggregate.passes_threshold(args.target_precision) else "FAILED"
    print(f"\nThreshold check (>= {args.target_precision:.2%} macro precision): {pass_str}")

    if args.output:
        evaluator.save_report(aggregate, args.output)
        print(f"Saved aggregate report to {args.output}")

    return 0 if aggregate.passes_threshold(args.target_precision) else 2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="resumepro", description="LLM-powered resume annotation pipeline")
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ann = sub.add_parser("annotate", help="Annotate a single resume")
    p_ann.add_argument("input", help="Path to resume file (.pdf or .txt)")
    p_ann.add_argument("-o", "--output", help="Output JSON path")
    p_ann.add_argument("--model", help="Override Ollama model name")
    p_ann.add_argument("--mock", action="store_true", help="Use offline mock LLM")
    p_ann.set_defaults(func=cmd_annotate)

    p_eval = sub.add_parser("evaluate", help="Evaluate predictions against ground truth")
    p_eval.add_argument("predictions_dir", help="Directory of prediction JSONs")
    p_eval.add_argument("ground_truth_dir", help="Directory of ground truth JSONs")
    p_eval.add_argument("-o", "--output", help="Aggregate report output path")
    p_eval.add_argument("--target-precision", type=float, default=0.90)
    p_eval.set_defaults(func=cmd_evaluate)

    args = parser.parse_args(argv)
    setup_logging(args.verbose)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
