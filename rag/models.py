"""Embedder, NLI model and model client, each with a deterministic fake for tests and offline runs."""
import hashlib
import http.client
import json
import os
import re
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

from .ingest import ROOT, words
from .store import DIM

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
NLI_MODEL = "cross-encoder/nli-deberta-v3-base"
GENERATOR = os.environ.get("GENERATOR_MODEL", "test-generator")
JUDGE = os.environ.get("JUDGE_MODEL", "test-judge")
EFFORTS = ("low", "medium", "high", "xhigh", "max")
# Set per run for an effort sweep; effort is part of the cache key, so each level gets its own cached calls.
GENERATOR_EFFORT = os.environ.get("GENERATOR_EFFORT", "").strip() or "low"
JUDGE_EFFORT = os.environ.get("JUDGE_EFFORT", "").strip() or "high"
for _name, _value in (("GENERATOR_EFFORT", GENERATOR_EFFORT), ("JUDGE_EFFORT", JUDGE_EFFORT)):
    if _value not in EFFORTS:
        raise ValueError(f"{_name} must be one of {', '.join(EFFORTS)}, not {_value!r}")
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "  # bge v1.5 query instruction


class Embedder:
    name = EMBED_MODEL

    def __init__(self) -> None:
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(EMBED_MODEL)

    def embed(self, texts: list[str], query: bool = False) -> np.ndarray:
        texts = [QUERY_PREFIX + t for t in texts] if query else texts
        return self.model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)

    def count(self, text: str) -> int:
        return len(self.model.tokenizer(text, add_special_tokens=True)["input_ids"])


class FakeEmbedder:
    """Hashed bag of words, unit length. Lexical, not semantic: enough to exercise the pipeline."""

    name = "fake-hashing"

    def embed(self, texts: list[str], query: bool = False) -> np.ndarray:
        out = np.zeros((len(texts), DIM), np.float32)
        for row, text in zip(out, texts):
            for token in re.findall(r"[a-z0-9]+", text.lower()):
                row[int(hashlib.blake2b(token.encode(), digest_size=4).hexdigest(), 16) % DIM] += 1
        out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)
        return out

    count = staticmethod(words)


class NLI:
    """Contradiction probability from an NLI cross-encoder, label order read from the model config."""

    def __init__(self) -> None:
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(NLI_MODEL)
        labels = {v.lower(): int(k) for k, v in self.model.model.config.id2label.items()}
        self.contradiction = labels["contradiction"]

    def contradiction_prob(self, pairs: list[tuple[str, str]]) -> np.ndarray:
        logits = np.asarray(self.model.predict(pairs, convert_to_numpy=True))
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        return (probs / probs.sum(axis=1, keepdims=True))[:, self.contradiction]


class FakeNLI:
    """Flags a contradiction when the two sentences state different numbers about a shared topic word."""

    def contradiction_prob(self, pairs: list[tuple[str, str]]) -> np.ndarray:
        def numbers(s: str) -> set[str]:
            return set(re.findall(r"\d+(?:\.\d+)?", s.split(":", 1)[-1]))
        return np.array([float(bool(numbers(a)) and bool(numbers(b)) and numbers(a) != numbers(b)) for a, b in pairs])


MAX_RESPONSE_BYTES = 16 * 1024 * 1024  # far above any max_tokens reply; guards against a misbehaving endpoint


class LLMError(RuntimeError):
    """A response that can't be used: refused, cut off at max_tokens, stopped for another reason, or not the
    JSON its schema asked for. Carries the tokens it still cost."""

    def __init__(self, message: str, input_tokens: int = 0, output_tokens: int = 0) -> None:
        super().__init__(message)
        self.input_tokens, self.output_tokens = input_tokens, output_tokens


def _openai_base_url(model: str) -> str:
    judge_url = os.environ.get("JUDGE_OPENAI_BASE_URL", "").strip()
    if judge_url and model == os.environ.get("JUDGE_MODEL", JUDGE):
        return judge_url
    return os.environ.get("OPENAI_BASE_URL", "").strip()


def _normalize_endpoint(base_url: str) -> str:
    parts = urllib.parse.urlsplit(base_url.strip())
    return urllib.parse.urlunsplit((parts.scheme.lower(), parts.netloc.lower(), parts.path.rstrip("/"), parts.query, ""))


def _model_revision(model: str) -> str:
    gen_model = os.environ.get("GENERATOR_MODEL", GENERATOR)
    judge_model = os.environ.get("JUDGE_MODEL", JUDGE)
    if model == judge_model and (model != gen_model or os.environ.get("JUDGE_REVISION", "").strip()):
        return os.environ.get("JUDGE_REVISION", "").strip()
    if model == gen_model:
        return os.environ.get("GEN_REVISION", "").strip()
    return ""


def _validate_schema(parsed: object, schema: dict, model: str, input_tokens: int, output_tokens: int) -> None:
    if schema.get("type") != "object":
        return
    if not isinstance(parsed, dict):
        raise LLMError(f"{model} schema mismatch: expected object", input_tokens, output_tokens)
    missing = [k for k in schema.get("required", ()) if k not in parsed]
    if missing:
        raise LLMError(f"{model} schema mismatch: missing required fields {missing}", input_tokens, output_tokens)
    props = schema.get("properties", {})
    if schema.get("additionalProperties") is False:
        extra = [k for k in parsed if k not in props]
        if extra:
            raise LLMError(f"{model} schema mismatch: unexpected fields {extra}", input_tokens, output_tokens)
    for k, prop in props.items():
        if k not in parsed:
            continue
        v, kind = parsed[k], prop.get("type")
        ok = (
            (kind == "boolean" and isinstance(v, bool))
            or (kind == "string" and isinstance(v, str))
            or (kind == "integer" and isinstance(v, int) and not isinstance(v, bool))
            or (kind == "number" and isinstance(v, (int, float)) and not isinstance(v, bool))
            or kind not in ("boolean", "string", "integer", "number")
        )
        if not ok:
            raise LLMError(f"{model} schema mismatch: field {k!r} expected {kind}", input_tokens, output_tokens)


def backend_info(model: str) -> dict:
    if base_url := _openai_base_url(model):
        return {"provider": "openai-compatible", "host": urllib.parse.urlparse(base_url).netloc or base_url}
    if model.startswith("gemini"):
        return {"provider": "gemini"}
    return {"provider": "anthropic"}


def transient(error: Exception) -> bool:
    """Worth an error row and a retry on the next run: timeouts, rate limits, overload. A 400, 401 or 404
    means a bad key, model or request, and every call would fail the same way."""
    if isinstance(error, urllib.error.HTTPError):
        return error.code in (408, 409, 429) or error.code >= 500
    if isinstance(error, (urllib.error.URLError, http.client.IncompleteRead, TimeoutError, ConnectionError)):
        return True
    import anthropic
    from google.genai import errors as gemini_errors
    if isinstance(error, anthropic.APIConnectionError):
        return True
    if isinstance(error, gemini_errors.APIError):
        if error.code == 429 and "PerDay" in str(error):
            return False  # a daily quota: every call fails until it resets, so stop and rerun later from the cache
        return error.code in (408, 409, 429) or error.code >= 500
    return isinstance(error, anthropic.APIStatusError) and (error.status_code in (408, 409, 429) or error.status_code >= 500)


class LLM:
    """Model calls cached on disk by a hash of the full request, so reruns are free and repeatable.

    When OPENAI_BASE_URL is set, calls go to that OpenAI-compatible server (e.g. vLLM) via stdlib urllib.
    Otherwise, model IDs starting with "gemini" go to the Gemini API (GEMINI_API_KEY) and all others to
    the Anthropic API. Only complete responses (stop_reason end_turn, finish_reason STOP / stop) are cached;
    anything else raises LLMError and is retried next run.
    """

    def __init__(self, client=None, cache_dir: Path = ROOT / ".cache" / "llm", gemini=None) -> None:
        if client is None and gemini is None:
            if not all(os.environ.get(name, "").strip() for name in ("GENERATOR_MODEL", "JUDGE_MODEL")):
                raise ValueError("Set GENERATOR_MODEL and JUDGE_MODEL before making real model calls")
        self.client, self.gemini, self.cache_dir = client, gemini, cache_dir  # created on first use
        self.creating = threading.Lock()  # calls can come from several threads; they must share one client

    def complete(self, model: str, system: str, prompt: str, effort: str, max_tokens: int,
                 schema: dict | None = None) -> dict:
        base_url = _openai_base_url(model)
        if base_url:
            request = {"provider": "openai-compatible", "model": model, "max_tokens": max_tokens,
                       "system": system, "prompt": prompt, "effort": effort, "schema": schema}
            cache_key = {**request, "endpoint": _normalize_endpoint(base_url), "revision": _model_revision(model)}
        elif model.startswith("gemini"):
            request = {"provider": "gemini", "model": model, "max_tokens": max_tokens, "system": system,
                       "prompt": prompt, "effort": effort, "schema": schema}
            cache_key = request
        else:
            output_config: dict = {"effort": effort}
            if schema:
                output_config["format"] = {"type": "json_schema", "schema": schema}
            request = {"model": model, "max_tokens": max_tokens, "system": system,
                       "messages": [{"role": "user", "content": prompt}], "output_config": output_config}
            cache_key = {"provider": "anthropic", **request}
        path = self.cache_dir / f"{hashlib.sha256(json.dumps(cache_key, sort_keys=True).encode()).hexdigest()}.json"
        if path.exists():
            cached = json.loads(path.read_text())
            if cached.get("text", "").strip():  # a blank entry predates the empty-reply check: call again
                return {**cached, "cached": True}
        start = time.perf_counter()
        if base_url:
            result = self._openai_compatible(base_url, request)
        elif cache_key["provider"] == "gemini":
            result = self._gemini(request)
        else:
            result = self._anthropic(request)
        if not result["text"].strip():  # an empty reply is unusable; raising keeps it out of the cache so a rerun retries
            raise LLMError(f"{model} returned an empty response", result["input_tokens"], result["output_tokens"])
        if schema:
            try:
                parsed = json.loads(result["text"])
            except json.JSONDecodeError as e:
                raise LLMError(f"{model} returned invalid JSON: {e}", result["input_tokens"], result["output_tokens"]) from e
            _validate_schema(parsed, schema, model, result["input_tokens"], result["output_tokens"])
        result["latency_s"] = round(time.perf_counter() - start, 3)
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile("w", dir=path.parent, suffix=".tmp", delete=False) as f:
            f.write(json.dumps(result))
        os.replace(f.name, path)  # atomic: an interrupted run never leaves a half-written entry
        return {**result, "cached": False}

    def _openai_compatible(self, base_url: str, request: dict) -> dict:
        body: dict = {
            "model": request["model"],
            "max_tokens": request["max_tokens"],
            "messages": [
                {"role": "system", "content": request["system"]},
                {"role": "user", "content": request["prompt"]},
            ],
        }
        if request["schema"]:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "verdict", "schema": request["schema"], "strict": True},
            }
        headers = {"Content-Type": "application/json"}
        if api_key := os.environ.get("OPENAI_API_KEY", "").strip():
            headers["Authorization"] = f"Bearer {api_key}"
        req = urllib.request.Request(
            f"{base_url.rstrip('/')}/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=600) as resp:
            raw = resp.read(MAX_RESPONSE_BYTES + 1)
        if len(raw) > MAX_RESPONSE_BYTES:
            raise LLMError(f"{request['model']} response exceeded {MAX_RESPONSE_BYTES} bytes")
        raw = raw.decode("utf-8", errors="replace")
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as e:
            raise LLMError(f"{request['model']} returned non-JSON response: {e}") from e
        if not isinstance(data, dict):
            raise LLMError(f"{request['model']} returned non-object response: {type(data).__name__}")
        usage_obj = data.get("usage")
        usage_obj = usage_obj if isinstance(usage_obj, dict) else {}
        try:
            usage = (int(usage_obj.get("prompt_tokens") or 0), int(usage_obj.get("completion_tokens") or 0))
        except (TypeError, ValueError) as e:
            raise LLMError(f"{request['model']} returned invalid usage: {e}") from e
        choices = data.get("choices")
        choice = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else None
        if choice is None:
            raise LLMError(f"{request['model']} returned invalid choices envelope", *usage)
        finish = choice.get("finish_reason")
        if finish != "stop":
            raise LLMError(f"{request['model']} stopped with {finish}", *usage)
        message = choice.get("message")
        if not isinstance(message, dict) or not isinstance(message.get("content"), str):
            raise LLMError(f"{request['model']} returned invalid message content", *usage)
        if not message["content"].strip():  # unusable, and raising keeps it out of the cache so a rerun retries it
            raise LLMError(f"{request['model']} returned an empty response", *usage)
        return {"text": message["content"], "model": data.get("model") or request["model"],
                "input_tokens": usage[0], "output_tokens": usage[1]}

    def _anthropic(self, request: dict) -> dict:
        with self.creating:
            if self.client is None:
                import anthropic
                self.client = anthropic.Anthropic(timeout=600.0, max_retries=2)  # judge calls can run for minutes
        response = self.client.messages.create(**request)
        usage = response.usage.input_tokens, response.usage.output_tokens
        if response.stop_reason != "end_turn":
            raise LLMError(f"{request['model']} stopped with {response.stop_reason}: "
                           f"{getattr(response, 'stop_details', None)}", *usage)
        return {"text": next((b.text for b in response.content if b.type == "text"), ""), "model": response.model,
                "input_tokens": usage[0], "output_tokens": usage[1]}

    def _gemini(self, request: dict) -> dict:
        from google.genai import types
        with self.creating:
            if self.gemini is None:
                from google import genai
                retry = types.HttpRetryOptions(attempts=6, initial_delay=2.0, max_delay=60.0,
                                               http_status_codes=[408, 429, 500, 502, 503, 504])
                self.gemini = genai.Client(http_options=types.HttpOptions(timeout=600_000, retry_options=retry))
        config = types.GenerateContentConfig(
            system_instruction=request["system"], max_output_tokens=request["max_tokens"],
            thinking_config=types.ThinkingConfig(thinking_level=request["effort"].upper()),
            **({"response_mime_type": "application/json", "response_json_schema": request["schema"]}
               if request["schema"] else {}))
        response = self.gemini.models.generate_content(model=request["model"], contents=request["prompt"], config=config)
        meta = response.usage_metadata
        # Thinking tokens are billed as output.
        usage = (meta.prompt_token_count or 0, (meta.candidates_token_count or 0) + (meta.thoughts_token_count or 0))
        candidate = response.candidates[0] if response.candidates else None
        if candidate is None or candidate.finish_reason != types.FinishReason.STOP:
            reason = candidate.finish_reason if candidate else getattr(response.prompt_feedback, "block_reason", None)
            raise LLMError(f"{request['model']} stopped with {reason}", *usage)
        return {"text": response.text or "", "model": response.model_version or request["model"],
                "input_tokens": usage[0], "output_tokens": usage[1]}
