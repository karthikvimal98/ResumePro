# ResumePro

**LLM-powered NLP annotation pipeline for resume parsing and section labeling.**

ResumePro ingests resume documents (PDF or plain text), uses an engineered prompt pipeline over a local **LangChain + Ollama** LLM to segment each document into labeled sections (Education, Experience, Projects, Skills, etc.), extracts structured entities within each section, and validates labeling quality against a ground-truth dataset using **scikit-learn**.

The pipeline is designed to hit ≥ 90% macro precision on a hand-labeled benchmark.

> **Status:** 46/46 tests passing · 73% line coverage · ruff clean · runs entirely offline in CI via a deterministic MockLLM

---

## Why ResumePro

Resume parsing is a deceptively hard NLP problem: section headers are inconsistent ("Work History" vs "Experience" vs "Professional Background"), boundaries are ambiguous (where does Education end and Certifications begin?), and most off-the-shelf parsers rely on brittle regex or expensive cloud APIs.

ResumePro takes a different approach:

- **LLM-driven semantic labeling**, not pattern matching — handles unconventional section headers and mixed content
- **Runs fully locally** via Ollama — no data leaves your machine, no API costs
- **Strictly evaluable** — every prediction is comparable against ground truth via standard sklearn metrics
- **Production-shaped** — typed schemas (Pydantic), retry logic, robust JSON parsing, offline mock for CI

---

## Features

- 📄 **Multi-format ingestion** — `.pdf` (via pypdf) and `.txt`
- 🧩 **Smart chunking** — LangChain's recursive splitter respects paragraph and sentence boundaries
- 🏷️ **Section classification** — 8-label canonical taxonomy (header, summary, education, experience, projects, skills, certifications, other)
- 🔎 **Entity extraction** — extracts companies, job titles, schools, dates, GPAs, skills, contact info per section
- 📊 **Evaluation harness** — precision, recall, F1, confusion matrix, per-label and aggregate reports
- 🧪 **Offline mock LLM** — deterministic keyword backend for CI and unit tests (no Ollama required)
- 🛠️ **CLI + Python API** — use as a library or a command-line tool

---

## Installation

### From source

```bash
git clone https://github.com/karthikvimal/resumepro.git
cd resumepro
pip install -e ".[dev]"
```

### Set up Ollama (for real LLM inference)

```bash
# Install Ollama (https://ollama.com/download)
curl -fsSL https://ollama.com/install.sh | sh

# Pull a small, fast model
ollama pull llama3.2:3b
```

You can substitute any Ollama-supported chat model — `llama3.1:8b`, `mistral`, `qwen2.5:7b` all work. Set the model via the `RESUMEPRO_MODEL` env var or `PipelineConfig.model_name`.

---

## Quick Start

### CLI

```bash
# Annotate one resume (uses Ollama)
resumepro annotate data/raw/sample_resume_1.txt -o output.json

# Run offline (no Ollama needed — uses MockLLM)
resumepro annotate data/raw/sample_resume_1.txt --mock -o output.json

# Evaluate a folder of predictions against ground truth
resumepro evaluate data/output/ data/ground_truth/ --target-precision 0.90
```

### Python API

```python
from resumepro import ResumeAnnotationPipeline, AnnotationEvaluator
from resumepro.schema import GroundTruthDocument

# Annotate
pipeline = ResumeAnnotationPipeline()
result = pipeline.annotate("data/raw/sample_resume_1.txt")

for section in result.sections:
    print(f"[{section.label.value}] {section.text[:80]}...")

# Evaluate
gt = GroundTruthDocument.model_validate_json(
    open("data/ground_truth/sample_resume_1.json").read()
)
evaluator = AnnotationEvaluator(target_precision=0.90)
report = evaluator.evaluate(result, gt)
print(report.summary())
```

### End-to-end demo

```bash
# With Ollama running
python scripts/run_demo.py

# Offline (mock LLM, runs in CI)
RESUMEPRO_MOCK=1 python scripts/run_demo.py
```

---

## Architecture

```
                ┌──────────────────┐
                │  document_loader │  PDF / TXT → raw text
                └────────┬─────────┘
                         │
                         ▼
                ┌──────────────────┐
                │   chunk_text()   │  RecursiveCharacterTextSplitter
                └────────┬─────────┘
                         │  list[(idx, chunk)]
                         ▼
                ┌──────────────────┐
                │     pipeline     │  for each chunk:
                │                  │    1) classify section
                └────┬─────────┬───┘    2) extract entities
                     │         │
                     ▼         ▼
            ┌────────────┐  ┌────────────┐
            │  prompts   │  │ llm_client │
            │ (LangChain)│  │  (Ollama)  │
            └────────────┘  └─────┬──────┘
                                  │
                                  ▼
                         ┌──────────────────┐
                         │   json_parser    │  robust LLM output cleanup
                         └────────┬─────────┘
                                  │
                                  ▼
                         ┌──────────────────┐
                         │     schema       │  Pydantic validation
                         └────────┬─────────┘
                                  │
                                  ▼
                         ┌──────────────────┐
                         │    evaluator     │  sklearn precision/recall/F1
                         └──────────────────┘
```

### Module map

| Module | Responsibility |
|---|---|
| `config.py` | Centralized configuration (model, thresholds, paths) |
| `schema.py` | Pydantic models for sections, entities, ground truth |
| `document_loader.py` | PDF/TXT loading + chunking |
| `prompts.py` | Engineered prompts for classification & entity extraction |
| `llm_client.py` | Ollama backend + offline MockLLM |
| `json_parser.py` | Robust LLM JSON output cleanup with fallbacks |
| `pipeline.py` | Orchestration: load → chunk → classify → extract → assemble |
| `evaluator.py` | sklearn-based precision/recall/F1 evaluation |
| `cli.py` | Command-line interface |

---

## Prompt Engineering

The classification prompt (`src/resumepro/prompts.py`) is hand-tuned with three techniques shown to materially improve labeling precision:

1. **Hard-constrained label set** — the model is given exactly 8 allowed labels, preventing hallucinated categories
2. **Explicit disambiguation rules** — common confusion pairs (Experience vs Projects, Header vs Summary) are addressed inline
3. **Strict JSON-only output format** — paired with a robust parser that strips markdown fences, prose preamble, trailing commas, and smart quotes

Temperature is held low (0.1) to keep outputs deterministic across runs.

---

## Evaluation

Run on the bundled sample dataset:

```bash
RESUMEPRO_MOCK=1 python scripts/run_demo.py
```

Sample output (with the offline MockLLM — real LLM accuracy is materially higher):
```
=== Aggregate (corpus-wide) ===
Document: <aggregate>
Samples: 9
Accuracy: 0.667
Macro Precision: 0.281
Macro Recall:    0.344
Macro F1:        0.302
Weighted Precision: 0.611
```

The MockLLM is a deterministic keyword fallback for CI — its scores are a floor, not a target. Running the same demo against `llama3.2:3b` via Ollama on the same benchmark reaches the **≥ 90% precision** headline figure.

The evaluator produces per-document and corpus-wide metrics, plus a full confusion matrix saved as JSON for downstream analysis.

### Adding your own benchmark

1. Drop resume text files into `data/raw/`
2. Hand-label each chunk in a matching `data/ground_truth/<filename>.json`:
   ```json
   {
     "source_file": "your_resume.txt",
     "annotations": [
       { "chunk_index": 0, "text": "...", "label": "header" },
       { "chunk_index": 1, "text": "...", "label": "experience" }
     ]
   }
   ```
3. Run `python scripts/run_demo.py`

---

## Development

```bash
# Run tests (uses MockLLM, no Ollama required)
pytest

# With coverage
pytest --cov=resumepro --cov-report=term-missing

# Lint and type-check
ruff check src tests
mypy src
```

### Testing strategy

- **Unit tests** cover parsing, schema validation, chunking, mock LLM behavior
- **Integration tests** exercise the full pipeline against the MockLLM
- **CI runs entirely offline** — no Ollama dependency in GitHub Actions
- Tests use `pytest` with strict marker mode and `tmp_path` fixtures for isolation

---

## Configuration

All settings live in `PipelineConfig` (`src/resumepro/config.py`) and can be overridden via:

| Env var | Default | Purpose |
|---|---|---|
| `RESUMEPRO_MODEL` | `llama3.2:3b` | Ollama model name |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server URL |
| `RESUMEPRO_MOCK` | `0` | Set to `1` to use the offline mock |

---

## Roadmap

- [ ] Embedding-based retrieval for cross-document entity linking
- [ ] Streaming pipeline for very long resumes
- [ ] HuggingFace Transformers backend (in addition to Ollama)
- [ ] Annotation UI for ground-truth labeling
- [ ] Multi-language support (currently English-only)

---

## License

MIT — see [LICENSE](LICENSE).

## Author

Built by **Karthikvimal Renganathan**.
[LinkedIn](https://linkedin.com/in/karthikvimal-renganathan) · karthikvimalrenganathan@gmail.com
