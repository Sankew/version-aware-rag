# Version-aware RAG

[![Checks](https://github.com/Sankew/version-aware-rag/actions/workflows/checks.yml/badge.svg?branch=p1-version-aware)](https://github.com/Sankew/version-aware-rag/actions?query=branch%3Ap1-version-aware)

Company policies change. An answer about today's vacation allowance and an answer about the allowance in 2024 may need different versions of the same handbook. This project keeps document versions, retrieves the passages in effect on the date a question asks about, and returns their version and effective dates with the answer.

It also produces section-by-section change logs and checks for contradictions between documents that are still in effect. The corpus belongs to a fictional company, Brackwater Robotics, which reduces the chance of answering from prior knowledge. It does not prevent a model from guessing.

**Status:** the implementation, data validation and automated tests pass CI. Full QA, retrieval and contradiction evaluations were run on 2026-12-09 with open models on Google Colab (see [Results](#results)). All judged numbers are **judge unvalidated** until manual review of `results/labels/p1_modes_sheet.csv` is completed.

## How it works

```mermaid
flowchart LR
    Q[Question] --> D[Parse the as-of date]
    Q --> E[Embed the question]
    D --> F[Filter versions by effective dates]
    E --> S[Exact cosine search in pgvector]
    F --> S
    S --> C[Top 5 passages with version metadata]
    C --> G[Generate an answer with citations]
    G --> A[Answer and sources]
```

- **Version storage:** each version has an effective date range. Adding a later version closes the previous range and preserves its contents. Versions must be inserted in order. The `index` command is a full rebuild from the corpus manifest and resets the project's tables.
- **Date selection:** the parser recognises explicit dates (`20 February 2026`, `02/20/2026`, `2026-02-20`), full and abbreviated months (`June 2025`, `Sept 2025`), quarters (`Q2 2025`), years (`in 2024`), and `before <date>` (day before that date's start). A month, quarter or year means its last day, capped at the current date used by the caller; numbers followed by currency or unit words (such as `for 2000 dollars`) are ignored. Without a match, it defaults to that date. Evaluation freezes this clock at **1 October 2026**; the API uses the actual day.
- **Retrieval:** `aware` filters by effective dates before searching. This handles cases where a document was uploaded before it took effect. The API also accepts an explicit `as_of` override.
- **Citations:** retrieved passages carry the document, section, version and effective dates. Citation labels that do not belong to a retrieved passage are removed from the answer and counted. This checks citation membership, not whether a passage supports every claim.
- **Change logs:** sections are aligned by heading, then compared with `difflib` to show additions, removals and edits.
- **Contradiction detection:** similar chunks from different documents in effect on the evaluation date become candidates. The three most similar sentence pairs are scored in both directions by `cross-encoder/nli-deberta-v3-base`. Titles and section headings preserve context; document stamps such as edit dates are excluded. The report separates candidate recall, NLI recall among surfaced pairs, and end-to-end recall.

## Setup

Use Python 3.12, uv and Docker. Run commands from the repository root.

```bash
uv sync --locked --group models --group dev
docker compose up -d --wait db
docker compose exec db createdb -U postgres version_rag
export DATABASE_URL="postgresql://postgres:postgres@localhost:5432/version_rag"
```

Create `version_rag` once. The Compose service binds to local port 5432. If another project already runs pgvector on that port, reuse that server and create this project's separate database there.

Real answer generation and judging use the Anthropic SDK, the Gemini API for model IDs that start with `gemini` (set `GEMINI_API_KEY` instead; effort becomes Gemini's thinking level), or any OpenAI-compatible server (such as vLLM) when `OPENAI_BASE_URL` is set (see [`colab/README.md`](colab/README.md)). Set credentials or `OPENAI_BASE_URL` and actual model IDs that support structured JSON output. Replace the placeholders before running the evaluation:

```bash
export ANTHROPIC_API_KEY="your-api-key"
export GENERATOR_MODEL="your-generation-model-id"
export JUDGE_MODEL="your-judging-model-id"
uv run --locked --group models python -m rag.pipeline index
```

Local embedding and NLI models are downloaded on first use. Before reporting cost, set `GENERATOR_INPUT_USD_PER_MILLION` and `GENERATOR_OUTPUT_USD_PER_MILLION` to numeric rates for the chosen generation model. Their defaults, 0.10 and 0.50, are illustrative.

### Run the API and change log

```bash
uv run --locked --group models uvicorn rag.api:app
```

In another terminal, with the same environment configured:

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"How many vacation days were available in 2024?","mode":"aware"}'
uv run --locked python versioning.py changelog employee-handbook
```

`POST /ask` accepts `question`, `mode` and an optional ISO date in `as_of`. The response includes the answer, citations, source versions, the date applied to retrieval (`as_of`), and where it came from (`as_of_source`: `"question"`, `"default"`, or `"request"`). Both are null for `all` and `current`, which ignore the date. Model failures return 502; an unavailable database or incompatible index returns 503.

## Evaluation

The same questions run through six retrieval modes:

| Mode | Documents searched | Purpose |
|---|---|---|
| `all` | Every version (unversioned prompt) | Measure interference from old versions |
| `all_versioned` | Every version (versioned prompt & labels, no date filter) | Fair baseline isolating date filtering from versioned prompting |
| `current` | The latest stored version of each document | Compare against keeping only the latest version |
| `aware` | Versions in effect on the parsed date | Evaluate date parsing and version filtering together |
| `labelled` | Versions in effect on the reference date | Isolate retrieval from date-parsing errors |
| `lexical` | Postgres full-text search over versions in effect on the parsed date | Compare with a lexical baseline |

Compare `aware` with `all_versioned` to isolate the gain from date filtering under the same versioned prompt. Compare `aware` with `labelled` to assess the effect of date parsing. Compare `labelled` with `current` to assess date-based version selection without parsing errors.

### Data

The corpus contains **62 files covering 47 documents**, including 14 documents with multiple versions and 15 superseded versions. Markdown, HTML and PDF sources include tables, duplicate content, stale policy summaries and upload dates that differ from effective dates.

| Evaluation file | Contents |
|---|---|
| `eval/step0.jsonl` | 97 baseline questions about one source, multiple sources or undocumented facts |
| `eval/p1.jsonl` | 67 version questions: 33 about changed answers at the evaluation date, 24 historical, 6 unchanged and 4 unanswerable |
| `eval/contradictions.jsonl` | 12 planted contradictions and 9 consistent pairs with similar wording or different scope |
| [`eval/human/`](eval/human/README.md) | Optional independently written questions; none are included yet |

The validator checks the manifest, source references and whether numbers in reference answers appear in the listed source documents. These checks do not establish that every reference answer is correct.

```bash
uv run --locked python -m eval.validate
uv run --locked --group models python -m eval.score qa --set p1 --modes all all_versioned current aware labelled
uv run --locked --group models python -m eval.score qa --set step0 --modes aware lexical
uv run --locked --group models python -m eval.score contradictions
```

#### Effort sweep

`GENERATOR_EFFORT` (default `low`) and `JUDGE_EFFORT` (default `high`) set the Anthropic effort level: `low`, `medium`, `high`, `xhigh` or `max`. Both are recorded in each run's provenance. Effort is part of the cache key, so each level makes its own calls. Finish the hand review of `results/labels/p1_modes_sheet.csv` first: until it's done the judge is unvalidated, and so is any sweep it scores.

```bash
unset OPENAI_BASE_URL   # otherwise the generator goes to the OpenAI-compatible server too
# Keep the judge you hand-checked: same JUDGE_MODEL, served at JUDGE_OPENAI_BASE_URL if it runs on vLLM.
export GENERATOR_MODEL=claude-haiku-5-5 JUDGE_MODEL="your-hand-checked-judge-id"
export GENERATOR_INPUT_USD_PER_MILLION=0.10 GENERATOR_OUTPUT_USD_PER_MILLION=0.50   # Haiku 5.5, prompts up to 100K tokens
for e in low medium high; do
  GENERATOR_EFFORT=$e uv run --locked --group models python -m eval.score qa --set p1 --modes all_versioned aware --out-dir results/sweep-generator-$e
done
```

Compare judged correctness, with its Wilson intervals, and cost per correct answer across the three summary files. Re-running a level reuses its cached answers, so it doesn't measure run-to-run spread.

### Metrics and review

Reports include judged answer correctness, retrieval hit rate, top-1 and all-source recall, stale-chunk fraction, date extraction accuracy, version attribution, unsupported citation counts and estimated generation cost. Retrieval is scored on **document and version together**.

Proportions include counts and 95% Wilson intervals. Differences between modes use paired bootstrap intervals that resample whole question groups, keeping related paraphrases together. Wilson intervals assume independent questions, so they can understate uncertainty when questions share a fact.

Check the judge by sampling answers across modes without its verdict (judged numbers are **judge unvalidated** until hand labels are scored):

```bash
uv run --locked python -m eval.score labelsheet results/p1_all_k5.csv results/p1_all_versioned_k5.csv results/p1_current_k5.csv results/p1_aware_k5.csv results/p1_labelled_k5.csv
# Fill human_correct with 1 or 0 in the generated sheet, then:
uv run --locked python -m eval.score agreement results/labels/p1_modes_sheet.csv
```

The sample contains up to 50 answers stratified across the given runs. Agreement and Cohen's kappa compare the completed sheet with the judge's verdicts. Sampling refuses to overwrite a sheet that already has review marks.

QA runs write per-mode CSV files (each with a `*.meta.json` provenance sidecar) and a summary JSON file in `results/`. Contradiction runs write a report (with 95% Wilson intervals), all candidate pairs, and `results/flagged_unlabelled_pairs.jsonl` for hand review. Fake runs have `_fake` in their filenames and are excluded from version control.

### Results

Measured on 2026-12-09 on Google Colab (NVIDIA A100-SXM4-40GB, vLLM 0.35.0 in its own venv, Postgres 16 + pgvector 0.6.0, code at commit `4ca1a82`) with `BAAI/bge-small-en-v1.5` embeddings, exact pgvector search (top 5), `cross-encoder/nli-deberta-v3-base` for NLI, `Qwen/Qwen3-4B-Instruct-2507-FP8` (revision `8591804019c8b22094c3b5b4454e0edc05dffc98`) as generator, and `openai/gpt-oss-20b` (revision `6cee5e81ee83917806bbde320786a8fb61efebee`) as judge. The judge is a larger model from a different family served by vLLM; the code's `effort` setting is not sent to vLLM, so `gpt-oss` ran at its default reasoning level. Reproduce with `colab/run.sh` (see [`colab/README.md`](colab/README.md)). Raw outputs: `results/p1_summary_k5.json`, `results/p1_adversarial_summary_k5.json`, `results/step0_summary_k5.json`, `results/contradictions_t0.7.json`, and per-mode `results/*_k5.csv` with `*.meta.json`.

**All judged QA numbers below are judge unvalidated:** the owner has not yet hand-labelled `results/labels/p1_modes_sheet.csv`. A known judge strictness inconsistency to check during hand labelling: on `aware`, `p1-017` was marked wrong for omitting a "$50 per page" extra (between midnight and 6:00), whereas `p1-006` was marked right without mentioning Founders' Day.

**Version QA and retrieval** (`eval/p1.jsonl`, `n=67`; retrieval and version attribution over `n=63` questions with a source; **judge unvalidated**). Top-1 counts questions whose highest-ranked chunk comes from the correct document *version*. Stale fraction is the share of retrieved chunks from versions not in effect on the question's date.

| Mode | Correct, all (`n=67`) | Correct, historical (`n=24`) | Correct, changed now (`n=33`) | Top-1 gold (`n=63`) | Stale fraction (`n=67`; `aware` 65) |
|---|---|---|---|---|---|
| `all` | 45/67 (0.672, 0.553–0.772) | 13/24 (0.542, 0.351–0.721) | 23/33 (0.697, 0.527–0.826) | 33/63 (0.524, 0.403–0.642) | 0.490 (0.442–0.537) |
| `all_versioned` | 60/67 (0.896, 0.800–0.948) | 21/24 (0.875, 0.690–0.957) | 30/33 (0.909, 0.764–0.969) | 33/63 (0.524, 0.403–0.642) | 0.490 (0.442–0.537) |
| `current` | 43/67 (0.642, 0.522–0.746) | **5/24** (0.208, 0.092–0.405) | 29/33 (0.879, 0.727–0.952) | 39/63 (0.619, 0.496–0.729) | 0.275 (0.191–0.367) |
| `aware` / `labelled` | **63/67** (0.940, 0.856–0.977) | **24/24** (1.000, 0.862–1.000) | 29/33 (0.879, 0.727–0.952) | **60/63** (0.952, 0.869–0.984) | **0.000** (0.000–0.000) |

Ranges are 95% Wilson intervals for proportions and 95% bootstrap intervals for stale fraction. Date extraction read all 67 questions correctly (28/28 dated, 0.879–1.000; 39/39 undated, 0.910–1.000), so `labelled` matched `aware`. Version attribution on sourced questions (`n=63`) was 54/63 (0.857, 0.750–0.923) for `all_versioned` and 50/63 (0.794, 0.678–0.875) for `aware`/`labelled`. Attribution is a text heuristic: a "version N" counts only for the document mentioned nearest before it (or, if none precedes it, the next one), by citation or exact title, so the right number tied to another document scores 0; it also misses paraphrased titles (e.g. "the warranty policy version 2" for *Hardware Warranty*) and has not been hand-checked; unsupported citations removed totalled 0 (`all`), 16 (`all_versioned`), 1 (`current`) and 2 (`aware`/`labelled`), with 0 error rows.

Paired group-bootstrap deltas on judged correctness (`n=67`, 36 groups; **judge unvalidated**):
- `aware - all`: **+0.269** (95% CI 0.125 to 0.403); historical (`n=24`, 21 groups): **+0.458** (0.238 to 0.652); changed now (`n=33`, 29 groups): +0.182 (0.000 to 0.375).
- `aware - current`: **+0.299** (95% CI 0.203 to 0.385); historical: **+0.792** (0.625 to 0.927); changed now: 0.000 (-0.086 to 0.088).
- `aware - all_versioned`: +0.045 (95% CI -0.049 to 0.145); historical: +0.125 (0.000 to 0.286); changed now: -0.030 (-0.133 to 0.062).

Keeping only the latest version (`current`) fails on historical questions: 5/24 judged correct (0.208, 0.092–0.405) and 2/24 top-1 gold (0.083, 0.023–0.258). Searching every version without version labels (`all`) hit the right version in the top five for all 63 sourced questions (1.000, 0.943–1.000), but 49.0% of retrieved chunks were stale and judged correctness dropped to 45/67. Adding versioned prompts alone (`all_versioned - all`: +0.224, 95% CI 0.119 to 0.338) recovered most of that gap; date filtering (`aware`) eliminated stale chunks (0.000), raised top-1 gold from 33/63 to 60/63, and reached 24/24 on historical questions, though the overall `aware - all_versioned` correctness delta CI crosses zero.

**Adversarial version set** (`results/p1_adversarial_summary_k5.json`, `n=18`, 10 groups; **judge unvalidated**). Small sample with wide intervals; date extraction was 18/18 (12/12 dated, 0.757–1.000; 6/6 undated, 0.610–1.000), so `labelled` matched `aware`.

| Mode | Correct, all (`n=18`) | Correct, historical (`n=12`) | Correct, changed now (`n=6`) | Top-1 gold (`n=18`) | Stale fraction (`n=18`) |
|---|---|---|---|---|---|
| `all` | 11/18 (0.611, 0.386–0.797) | 7/12 (0.583, 0.320–0.807) | 4/6 (0.667, 0.300–0.903) | 12/18 (0.667, 0.437–0.837) | 0.422 (0.355–0.500) |
| `all_versioned` | 15/18 (0.833, 0.608–0.942) | 12/12 (1.000, 0.757–1.000) | 3/6 (0.500, 0.188–0.812) | 12/18 (0.667, 0.437–0.837) | 0.422 (0.355–0.500) |
| `current` | 7/18 (0.389, 0.203–0.614) | 2/12 (0.167, 0.047–0.448) | 5/6 (0.833, 0.436–0.970) | 6/18 (0.333, 0.163–0.563) | 0.356 (0.178–0.533) |
| `aware` / `labelled` | 16/18 (0.889, 0.672–0.969) | 12/12 (1.000, 0.757–1.000) | 4/6 (0.667, 0.300–0.903) | 16/18 (0.889, 0.672–0.969) | 0.000 (0.000–0.000) |

Paired group-bootstrap deltas on judged correctness (`n=18`, 10 groups; **judge unvalidated**): `aware - all` +0.278 (0.000 to 0.538), `aware - current` +0.500 (0.250 to 0.778), `aware - all_versioned` +0.056 (0.000 to 0.188).

**Baseline questions** (`eval/step0.jsonl`, `n=97`, 85 answerable, 12 unanswerable; **judge unvalidated**). With the date filter, `aware` scored 87/97 judged correct (0.897, 0.821–0.943), retrieval hit 82/85 (0.965, 0.901–0.988), top-1 71/85 (0.835, 0.742–0.899), all-sources 81/85 (0.953, 0.885–0.982) and version attribution 42/85 (0.494, 0.390–0.598). `lexical` scored 88/97 judged correct (0.907, 0.833–0.950), hit 84/85 (0.988, 0.936–0.998), top-1 75/85 (0.882, 0.797–0.935), all-sources 80/85 (0.941, 0.870–0.975) and version attribution 44/85 (0.518, 0.413–0.621). Both answered 12/12 unanswerable questions correctly (1.000, 0.757–1.000). The `lexical - aware` correctness difference is within noise (paired group-bootstrap delta +0.010, 95% CI -0.033 to 0.056, `n=97`, 60 groups), and the synthetic questions share wording with the documents, which favours full-text search. Date extraction got 96/97 undated questions right (0.990, 0.944–0.998), missing `s0-085` ("Which office opened in 2025?").

**Contradictions** (`results/contradictions_t0.7.json`, 12 planted contradictions, 9 consistent pairs; NLI only, no LLM judge). At cosine similarity 0.7 the candidate filter kept 145 chunk pairs and surfaced 10/12 contradictions (candidate recall 0.833, 95% CI 0.552–0.953); NLI flagged all 10/10 surfaced contradictions (1.000, 0.722–1.000), giving end-to-end recall 10/12 (0.833, 0.552–0.953). Precision on labelled pairs was 10/14 (0.714, 0.454–0.883), with 4 false positives on consistent pairs. All 8/8 numeric contradictions were caught; 2/4 policy contradictions were not surfaced as candidates. NLI also flagged 96 unlabelled pairs that have not been reviewed. At threshold 0.6 the filter surfaces 12/12 (1.000) across 1,062 candidate pairs.

## Checks without model calls

These commands require pgvector but no API key or model downloads. Use a separate database because the first run builds an index with the hashing embedder:

```bash
uv sync --locked --group dev
docker compose exec db createdb -U postgres version_rag_smoke
DATABASE_URL="postgresql://postgres:postgres@localhost:5432/version_rag_smoke" \
  uv run --locked python -m eval.score qa --set p1 --modes all current aware lexical --retrieval-only --fake
DATABASE_URL="postgresql://postgres:postgres@localhost:5432/version_rag_smoke" \
  uv run --locked python -m eval.score contradictions --fake --threshold 0.5
```

For the full test suite, create a dedicated test database once. Database tests rebuild its tables:

```bash
docker compose exec db createdb -U postgres version_rag_test
TEST_DATABASE_URL="postgresql://postgres:postgres@localhost:5432/version_rag_test" \
  uv run --locked --group dev pytest -q
```

## Caching and limitations

- Evaluation rebuilds the index when the corpus or chunking fingerprint changes. Switching embedders requires a separate database or `--reindex`; the explicit `index` command always rebuilds.
- Complete model responses are cached in `.cache/llm/` by the full request. Matching requests reuse responses; new or failed requests can still incur charges. Reported cost estimates retain the original token counts and exclude judging, so they are not the bill for a rerun.
- `qa` answers and judges four questions at a time. Use `--workers 1` for one at a time, for example on an API account with a low rate limit. The published results were run one at a time.
- Refused or truncated answers are scored as wrong. Failed judge calls and transient API errors become error rows, excluded from metrics and retried on the next run. Invalid credentials or model IDs stop the run.
- The corpus, questions and reference answers are synthetic. Shared wording can favour lexical retrieval, and shared mistakes can affect judging. Independently written questions and manual review are still needed.
- The date parser cannot reliably distinguish an event date from the date a policy should be evaluated on. For example, a question about an office opened in 2025 may incorrectly exclude a history page published in 2026.
- Exact vector search has no ANN index. Performance at larger document counts has not been measured.
- NLI may miss numeric disagreements or misread scope. On the planted set at cosine similarity 0.7, the candidate filter missed 2 of 4 policy contradictions and NLI flagged 4 of 9 consistent pairs; 96 unlabelled flagged pairs remain unreviewed.
