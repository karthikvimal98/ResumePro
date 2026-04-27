# ResumePro Architecture

## Design goals

1. **Locally runnable** — no cloud dependencies, no API keys, no data egress
2. **Deterministic where possible** — low LLM temperature, retry logic, robust parsing
3. **Strictly evaluable** — every prediction is comparable against ground truth using sklearn metrics
4. **Production-shaped** — typed schemas, configurable, tested, CI-ready
5. **CI-friendly** — full test suite runs offline via a mock LLM backend

## Pipeline stages

### 1. Document loading (`document_loader.py`)
- Single entry point: `load_document(path)`
- Dispatches on file extension (`.pdf` → pypdf, `.txt` → direct read)
- Raises explicit errors for unsupported types and missing files

### 2. Chunking (`document_loader.chunk_text`)
- Uses LangChain's `RecursiveCharacterTextSplitter`
- Separators ordered to prefer paragraph breaks over sentence breaks over spaces
- Returns `(chunk_index, chunk_text)` tuples for stable downstream alignment with ground truth
- Default chunk size: 400 chars with 50-char overlap (tuned for resume granularity)

### 3. Section classification (`pipeline._classify_with_retry`)
- Renders a hand-engineered prompt against the chunk
- Calls the LLM via `LLMClient.invoke`
- Parses output through `parse_json_response` (handles markdown fences, prose preamble, trailing commas, smart quotes)
- Retries up to `max_retries` times on parse errors
- Returns `None` on terminal failure (chunk dropped from output, not a fatal pipeline error)

### 4. Entity extraction (`pipeline._extract_entities`)
- Runs a second LLM call per labeled chunk
- Failure is non-fatal: returns empty entity list and logs a warning
- All extracted entities pass through Pydantic validation (`Entity` model) before inclusion

### 5. Output assembly
- Each chunk produces a `ResumeSection` with label, confidence, entities, and chunk index
- The full output is a `ResumeSchema` with source filename, model name, version, and section list
- Saved as indented JSON for human inspection

### 6. Evaluation (`evaluator.py`)
- Aligns predictions to ground truth by `chunk_index`
- Uses `sklearn.metrics.precision_recall_fscore_support` with `average='macro'` and `'weighted'`
- Produces `EvaluationReport` with per-label and aggregate metrics, plus full confusion matrix
- Batch evaluation concatenates `(y_true, y_pred)` pairs across documents before computing metrics — proper corpus-level scoring rather than per-doc averaging

## Why a Mock LLM?

The `MockLLM` class in `llm_client.py` is a deterministic keyword-based classifier that produces well-formed JSON matching the same schema as the real LLM output.

This is critical because:

1. **GitHub Actions cannot run Ollama** — no GPU, model download would exceed time/storage budgets
2. **Unit tests need predictable outputs** — flaky LLM responses break test reliability
3. **Local smoke testing** doesn't always need full LLM accuracy

The mock is **not** a stub — it produces real classifications using the same keyword heuristics a baseline parser would use, which makes pipeline integration tests meaningful.

## Failure modes and mitigations

| Failure | Mitigation |
|---|---|
| LLM returns malformed JSON | `json_parser.py` strips fences, extracts balanced blocks, fixes common issues; pipeline retries up to 2 times |
| LLM invents a non-canonical label | Schema validation rejects unknown labels; chunk dropped from output |
| Empty PDF text extraction | Logged as warning; pipeline returns empty `ResumeSchema` |
| Network/timeout to Ollama | Caught, logged, retried; fallback to next chunk |
| Mismatched chunk indices in evaluation | Evaluator aligns by intersection of indices, raises if no overlap |

## Extension points

- **New LLM backends** — implement `LLMClient` interface (OpenAI, Anthropic, HF Transformers)
- **New label taxonomy** — extend `SectionLabel` enum and update prompt
- **New entity types** — extend prompts in `prompts.py`; the schema accepts any string `type`
- **Different chunkers** — swap the splitter in `chunk_text` while keeping the `(idx, text)` tuple contract
