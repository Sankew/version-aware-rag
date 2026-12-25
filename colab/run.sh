#!/usr/bin/env bash
set -euo pipefail

# Run the full version-aware-rag evaluation on a fresh Colab GPU runtime using local vLLM servers.
# Usage:
#   GEN_MODEL="org/gen-model" JUDGE_MODEL="org/judge-model" bash colab/run.sh [--smoke N]

SMOKE_N=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --smoke)
      SMOKE_N="${2:-}"
      if [[ -z "$SMOKE_N" || ! "$SMOKE_N" =~ ^[0-9]+$ || "$SMOKE_N" -lt 1 ]]; then
        echo "error: --smoke requires a positive integer" >&2
        exit 2
      fi
      shift 2
      ;;
    -h|--help)
      echo "Usage: GEN_MODEL=<hf-id> JUDGE_MODEL=<hf-id> bash colab/run.sh [--smoke N]"
      exit 0
      ;;
    *)
      echo "error: unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

GENERATOR_MODEL="${GENERATOR_MODEL:-${GEN_MODEL:-}}"
JUDGE_MODEL="${JUDGE_MODEL:-}"
if [[ -z "$GENERATOR_MODEL" || -z "$JUDGE_MODEL" ]]; then
  echo "error: set GEN_MODEL (or GENERATOR_MODEL) and JUDGE_MODEL before running" >&2
  exit 1
fi
export GENERATOR_MODEL JUDGE_MODEL

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO_NAME="$(basename "$REPO_ROOT")"
cd "$REPO_ROOT"

VLLM_DTYPE="${VLLM_DTYPE:-}"
if command -v nvidia-smi >/dev/null 2>&1; then
  GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1 | xargs)"
  export GPU_NAME
  echo "Detected GPU: $GPU_NAME"
  if [[ -z "$VLLM_DTYPE" && "$GPU_NAME" =~ (T4|V100) ]]; then
    VLLM_DTYPE="half"
    echo "Using --dtype half for ${GPU_NAME} (no native BF16 support)"
  fi
fi

# 1. Persist .cache/llm and results/ on Google Drive when mounted so disconnects resume from cache.
link_drive_dir() {
  local local_path="$1"
  local drive_path="$2"
  mkdir -p "$drive_path"
  if [[ -d "$local_path" && ! -L "$local_path" ]]; then
    local kept_drive=0
    while IFS= read -r -d '' src; do
      local rel="${src#${local_path}/}"
      local dst="${drive_path}/${rel}"
      if [[ -e "$dst" || -L "$dst" ]]; then
        # Drive's copy is from an earlier run: keep it; the clone's copy is set aside below
        cmp -s "$src" "$dst" 2>/dev/null || kept_drive=1
        continue
      fi
      mkdir -p "$(dirname "$dst")"
      cp -Pp "$src" "$dst"
    done < <(find "$local_path" \( -type f -o -type l \) -print0)
    if (( kept_drive )); then
      local backup="${local_path}.bak.$$"
      mv "$local_path" "$backup"
      echo "Kept Drive copies where they differed from this clone; the clone's versions are in ${backup}" >&2
    else
      rm -rf "$local_path"
    fi
  fi
  ln -sfn "$drive_path" "$local_path"
}

DRIVE_BASE="/content/drive/MyDrive/rag-projects/${REPO_NAME}"
if [[ -d "/content/drive/MyDrive" ]]; then
  mkdir -p "${REPO_ROOT}/.cache"
  link_drive_dir "${REPO_ROOT}/.cache/llm" "${DRIVE_BASE}/.cache/llm"
  link_drive_dir "${REPO_ROOT}/results" "${DRIVE_BASE}/results"
  echo "Linked .cache/llm and results/ to ${DRIVE_BASE}"
fi

# 2. Install PostgreSQL 16 + pgvector (fallback to building pgvector from source if apt package is missing).
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq postgresql-16 postgresql-contrib
if ! apt-get install -y -qq postgresql-16-pgvector; then
  echo "postgresql-16-pgvector not found via apt; building pgvector from source..."
  apt-get install -y -qq build-essential git postgresql-server-dev-16
  PGVEC_DIR="$(mktemp -d)"
  git clone --depth 1 https://github.com/pgvector/pgvector.git "$PGVEC_DIR"
  make -C "$PGVEC_DIR"
  make -C "$PGVEC_DIR" install
  rm -rf "$PGVEC_DIR"
fi

pg_ctlcluster 16 main start || service postgresql start
su - postgres -c "psql --cluster 16/main -v ON_ERROR_STOP=1 -c \"ALTER USER postgres WITH PASSWORD 'postgres';\""
if ! su - postgres -c "psql --cluster 16/main -tAc \"SELECT 1 FROM pg_database WHERE datname='version_rag'\"" | grep -q 1; then
  su - postgres -c "createdb --cluster 16/main version_rag"
fi
export DATABASE_URL="postgresql://postgres:postgres@localhost:5432/version_rag"

# 3. Install uv and sync project dependencies.
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="${HOME}/.local/bin:${PATH}"
fi
uv sync --locked --group models --group dev

# 4. Install vLLM into its own Python 3.12 venv (avoid fighting Colab's preinstalled torch) and start server(s).
VLLM_VENV="${VLLM_VENV:-/content/vllm-venv}"
VLLM_BIN="${VLLM_VENV}/bin/vllm"
VLLM_SPEC="${VLLM_SPEC:-vllm==0.35.0}"
VLLM_WANT="${VLLM_SPEC#vllm==}"  # equals VLLM_SPEC when the spec isn't an exact pin
VLLM_HAVE="$("${VLLM_VENV}/bin/python" -c 'import vllm; print(vllm.__version__)' 2>/dev/null || true)"
if [[ ! -x "$VLLM_BIN" || ( "$VLLM_WANT" != "$VLLM_SPEC" && "$VLLM_HAVE" != "$VLLM_WANT" ) ]]; then
  uv venv "$VLLM_VENV" --python 3.12 --allow-existing
  VIRTUAL_ENV="$VLLM_VENV" uv pip install "$VLLM_SPEC"
fi

PIDS=()
cleanup() {
  for pid in "${PIDS[@]}"; do
    kill "$pid" 2>/dev/null || true
  done
}
trap cleanup EXIT

wait_for_vllm() {
  local port="$1"
  local pid="$2"
  local expected_model="$3"
  local log_file="$4"
  local url="http://127.0.0.1:${port}/v1/models"
  echo "Waiting for vLLM (${expected_model}) on port ${port} (pid ${pid})..."
  for _ in $(seq 1 180); do
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "error: vLLM process ${pid} on port ${port} exited before becoming ready" >&2
      echo "--- tail ${log_file} ---" >&2
      tail -n 50 "$log_file" >&2 || true
      return 1
    fi
    local resp=""
    if resp="$(curl -fsS --connect-timeout 2 --max-time 5 "$url" 2>/dev/null)"; then
      if python3 -c 'import json, sys; data = json.load(sys.stdin); sys.exit(0 if any(m.get("id") == sys.argv[1] for m in data.get("data", [])) else 1)' "$expected_model" <<<"$resp" 2>/dev/null; then
        echo "vLLM ready on port ${port} (${expected_model})"
        return 0
      fi
    fi
    sleep 2
  done
  echo "error: vLLM (${expected_model}) on port ${port} did not become ready in time" >&2
  echo "--- tail ${log_file} ---" >&2
  tail -n 50 "$log_file" >&2 || true
  return 1
}

GEN_PORT="${GEN_PORT:-8000}"
JUDGE_PORT="${JUDGE_PORT:-8001}"

unset JUDGE_OPENAI_BASE_URL  # set below only when a separate judge server starts; never inherit an old one
if [[ "$GENERATOR_MODEL" == "$JUDGE_MODEL" && "${GEN_REVISION:-}" != "${JUDGE_REVISION:-}" ]]; then
  echo "error: generator and judge are the same model but GEN_REVISION and JUDGE_REVISION differ; one server can't serve two revisions" >&2
  exit 1
fi
if [[ "$GENERATOR_MODEL" == "$JUDGE_MODEL" ]]; then
  GEN_GPU_UTIL="${GEN_GPU_UTIL:-0.85}"
  GEN_MAX_MODEL_LEN="${GEN_MAX_MODEL_LEN:-32768}"
else
  GEN_GPU_UTIL="${GEN_GPU_UTIL:-0.25}"
  JUDGE_GPU_UTIL="${JUDGE_GPU_UTIL:-0.50}"
  GEN_MAX_MODEL_LEN="${GEN_MAX_MODEL_LEN:-16384}"
  JUDGE_MAX_MODEL_LEN="${JUDGE_MAX_MODEL_LEN:-32768}"
fi

GEN_ARGS=(serve "$GENERATOR_MODEL" --host 127.0.0.1 --port "$GEN_PORT" --gpu-memory-utilization "$GEN_GPU_UTIL" --max-model-len "$GEN_MAX_MODEL_LEN")
if [[ -n "$VLLM_DTYPE" ]]; then
  GEN_ARGS+=(--dtype "$VLLM_DTYPE")
fi
if [[ -n "${GEN_REVISION:-}" ]]; then
  export GEN_REVISION
  GEN_ARGS+=(--revision "$GEN_REVISION")
fi
"$VLLM_BIN" "${GEN_ARGS[@]}" >/tmp/vllm_gen.log 2>&1 &
GEN_PID=$!
PIDS+=("$GEN_PID")
wait_for_vllm "$GEN_PORT" "$GEN_PID" "$GENERATOR_MODEL" /tmp/vllm_gen.log
export OPENAI_BASE_URL="http://127.0.0.1:${GEN_PORT}/v1"

if [[ "$GENERATOR_MODEL" != "$JUDGE_MODEL" ]]; then
  JUDGE_ARGS=(serve "$JUDGE_MODEL" --host 127.0.0.1 --port "$JUDGE_PORT" --gpu-memory-utilization "$JUDGE_GPU_UTIL" --max-model-len "$JUDGE_MAX_MODEL_LEN")
  if [[ -n "$VLLM_DTYPE" ]]; then
    JUDGE_ARGS+=(--dtype "$VLLM_DTYPE")
  fi
  if [[ -n "${JUDGE_REVISION:-}" ]]; then
    export JUDGE_REVISION
    JUDGE_ARGS+=(--revision "$JUDGE_REVISION")
  fi
  "$VLLM_BIN" "${JUDGE_ARGS[@]}" >/tmp/vllm_judge.log 2>&1 &
  JUDGE_PID=$!
  PIDS+=("$JUDGE_PID")
  wait_for_vllm "$JUDGE_PORT" "$JUDGE_PID" "$JUDGE_MODEL" /tmp/vllm_judge.log
  export JUDGE_OPENAI_BASE_URL="http://127.0.0.1:${JUDGE_PORT}/v1"
fi

# 5. Run the real evaluation pipeline.
uv run --locked --group models python -m rag.pipeline index
if [[ -n "$SMOKE_N" ]]; then
  echo "Running in --smoke ${SMOKE_N} mode (output: ${REPO_ROOT}/results/smoke)..."
  uv run --locked --group models python -m eval.score qa --set p1 --modes all all_versioned current aware labelled --limit "$SMOKE_N" --out-dir results/smoke
  uv run --locked --group models python -m eval.score qa --set p1_adversarial --modes all all_versioned current aware labelled --limit "$SMOKE_N" --out-dir results/smoke
  uv run --locked --group models python -m eval.score contradictions --out-dir results/smoke
  echo "Smoke test complete. Results written to ${REPO_ROOT}/results/smoke"
else
  uv run --locked --group models python -m eval.score qa --set p1 --modes all all_versioned current aware labelled
  uv run --locked --group models python -m eval.score qa --set p1_adversarial --modes all all_versioned current aware labelled
  uv run --locked --group models python -m eval.score qa --set step0 --modes aware lexical
  uv run --locked --group models python -m eval.score contradictions
  uv run --locked python -m eval.score labelsheet \
    results/p1_all_k5.csv \
    results/p1_all_versioned_k5.csv \
    results/p1_current_k5.csv \
    results/p1_aware_k5.csv \
    results/p1_labelled_k5.csv
  echo "Evaluation complete. Results written to ${REPO_ROOT}/results (judge unvalidated until hand labels are scored)."
fi
