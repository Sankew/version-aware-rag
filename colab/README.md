# Running Evaluation on Google Colab

`colab/run.sh` runs the full `version-aware-rag` evaluation on a fresh Colab GPU runtime using local open-weight models served by vLLM, with no paid API keys.

## What `colab/run.sh` does

1. **Google Drive persistence:** if `/content/drive/MyDrive` is mounted, symlinks `.cache/llm/` and `results/` to `/content/drive/MyDrive/rag-projects/version-aware-rag/`. If Colab disconnects mid-run, re-running resumes from cached model responses at zero extra compute.
2. **PostgreSQL 16 + pgvector:** installs `postgresql-16` and `postgresql-16-pgvector` via `apt` (falling back to building `pgvector` from source if the apt package is unavailable), starts cluster `16/main`, creates `version_rag`, and always sets `DATABASE_URL` to the local Postgres DSN.
3. **Environment sync:** installs `uv` if needed and runs `uv sync --locked --group models --group dev`.
4. **Local vLLM server(s):** installs `VLLM_SPEC` (defaults to `vllm==0.35.0`) into its own Python 3.12 virtualenv at `/content/vllm-venv` (override with `VLLM_VENV`; skipped if `/content/vllm-venv/bin/vllm` already exists) so it does not conflict with Colab's preinstalled PyTorch, automatically passes `--dtype half` when `nvidia-smi` reports a T4 or V100 (override with `VLLM_DTYPE`), starts `/content/vllm-venv/bin/vllm serve "$GEN_MODEL"` on port 8000 (and a second server on port 8001 for `"$JUDGE_MODEL"` when it differs) with `--gpu-memory-utilization`, `--max-model-len` (`GEN_MAX_MODEL_LEN` default `16384` for two servers / `32768` for one; `JUDGE_MAX_MODEL_LEN` default `32768`), and optional `--revision` (`GEN_REVISION` / `JUDGE_REVISION`), verifies the child process stays alive and `/v1/models` serves the requested model ID, and sets `OPENAI_BASE_URL` (and `JUDGE_OPENAI_BASE_URL` when two servers are used).
5. **Evaluation:** indexes the corpus and runs:
   - With `--smoke N` (writes to `results/smoke/` so full results are never overwritten):
     - `python -m eval.score qa --set p1 --modes all all_versioned current aware labelled --limit N --out-dir results/smoke`
     - `python -m eval.score qa --set p1_adversarial --modes all all_versioned current aware labelled --limit N --out-dir results/smoke`
     - `python -m eval.score contradictions --out-dir results/smoke`
   - Full run:
     - `python -m eval.score qa --set p1 --modes all all_versioned current aware labelled`
     - `python -m eval.score qa --set p1_adversarial --modes all all_versioned current aware labelled`
     - `python -m eval.score qa --set step0 --modes aware lexical`
     - `python -m eval.score contradictions`
     - `python -m eval.score labelsheet results/p1_*_k5.csv`

## Choosing models

Model IDs are read from environment variables (`GEN_MODEL` / `GENERATOR_MODEL` and `JUDGE_MODEL`) and are never hardcoded.

- **Use different model families for generator and judge:** avoids self-preference bias when grading generated answers.
- **Make the judge the stronger model:** judging subtle version conflicts and abstentions needs stronger reasoning than extraction.
- **Size models to your GPU VRAM:** run `nvidia-smi` first and pick parameter counts / quantizations that leave headroom for KV cache plus the local embedder (`BAAI/bge-small-en-v1.5`) and NLI cross-encoder (`cross-encoder/nli-deberta-v3-base`). Default split on a 40 GB A100 is `GEN_GPU_UTIL=0.25` and `JUDGE_GPU_UTIL=0.50` (`GEN_GPU_UTIL=0.85` when running one server), with `GEN_MAX_MODEL_LEN=16384` and `JUDGE_MAX_MODEL_LEN=32768` (`32768` for a single server). Override any of these via env vars if needed.
- **Pin Hugging Face revisions:** set `GEN_REVISION` and `JUDGE_REVISION` to exact commit SHAs so both `vllm serve --revision` and `.cache/llm` keys are reproducible.
- **JSON-schema guided decoding:** the judge uses `response_format: {"type": "json_schema", ...}` to return structured verdicts. vLLM supports guided JSON decoding out of the box.

## Usage in a Colab cell

```bash
# 1. Mount Google Drive in a Python cell first:
#    from google.colab import drive; drive.mount('/content/drive')

# 2. Check GPU VRAM:
nvidia-smi

# 3. Smoke test end-to-end on 3 questions first:
export GEN_MODEL="<generator-hf-model-id>"
export JUDGE_MODEL="<judge-hf-model-id>"
export GEN_REVISION="<pinned-sha>"      # optional, recommended
export JUDGE_REVISION="<pinned-sha>"    # optional, recommended
bash colab/run.sh --smoke 3

# 4. Run the full evaluation (resumes from .cache/llm):
bash colab/run.sh
```

> **Note:** All judged QA numbers are **judge unvalidated** until you fill `human_correct` in `results/labels/p1_modes_sheet.csv` and run `uv run --locked python -m eval.score agreement results/labels/p1_modes_sheet.csv`.
