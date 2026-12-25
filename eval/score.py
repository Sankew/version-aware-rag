"""Score retrieval modes on a question set, the judge against hand labels, and the contradiction detector.

    uv run --group models python -m eval.score qa --set p1 --modes all all_versioned current aware labelled
    uv run --group models python -m eval.score qa --set step0 --modes aware lexical
    uv run --group models python -m eval.score contradictions
    uv run python -m eval.score labelsheet results/p1_all_k5.csv results/p1_aware_k5.csv  # sample across modes
    uv run python -m eval.score agreement results/labels/*.csv           # judge vs hand labels, Cohen's kappa
    uv run python -m eval.score qa --set p1 --modes all all_versioned current aware --retrieval-only --fake

Modes: all, current, aware and lexical as in the pipeline, plus `all_versioned` (all versions retrieved,
versioned prompt and labels, no date filter — the fair baseline) and `labelled` (aware retrieval on the
question's labelled as-of date instead of the parsed one, which separates date-extraction errors from
filtering errors).
"""
import argparse
import csv
import functools
import hashlib
import http.client
import json
import os
import random
import re
import subprocess
import threading
import urllib.error
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from datetime import date
from itertools import combinations
from pathlib import Path

import numpy as np

from rag import store
from rag.answer import answer, judge
from rag.ingest import ROOT, manifest
from rag.pipeline import ensure_index, retrieve
from versioning import AS_OF_TODAY, parse_as_of, wilson_ci

PRICE_IN = float(os.environ.get("GENERATOR_INPUT_USD_PER_MILLION", "0.10"))
PRICE_OUT = float(os.environ.get("GENERATOR_OUTPUT_USD_PER_MILLION", "0.50"))
RESULTS = ROOT / "results"
MODES = ("all", "all_versioned", "current", "aware", "lexical", "labelled")
VERSIONED = ("all_versioned", "aware", "lexical", "labelled")  # modes whose excerpts carry version and dates
WORKERS = 4  # questions answered and judged at once; low, because a rate-limited call becomes an error row
BINARY = ("correct", "hit", "all_sources", "top1_is_gold", "attributed")


def _git_commit() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def provenance(embedder_name: str, k: int | None = None, with_llm: bool = False) -> dict:
    """Provenance metadata recorded in every results JSON and CSV sidecar."""
    from rag.models import GENERATOR, GENERATOR_EFFORT, JUDGE, JUDGE_EFFORT, backend_info
    meta: dict = {
        "embedder": embedder_name,
        "corpus_fingerprint": hashlib.sha256((ROOT / "corpus" / "manifest.jsonl").read_bytes()).hexdigest(),
        "git_commit": _git_commit(),
    }
    if k is not None:
        meta["k"] = k
    if with_llm:
        gen = os.environ.get("GENERATOR_MODEL", GENERATOR)
        jdg = os.environ.get("JUDGE_MODEL", JUDGE)
        gen_backend, jdg_backend = backend_info(gen), backend_info(jdg)
        backend = gen_backend if gen_backend == jdg_backend else {**gen_backend, "judge": jdg_backend}
        meta |= {"generator_model": gen, "judge_model": jdg, "generator_effort": GENERATOR_EFFORT,
                 "judge_effort": JUDGE_EFFORT, "backend": backend}
    else:
        meta |= {"generator_model": None, "judge_model": None, "generator_effort": None, "judge_effort": None,
                 "backend": None}
    if gpu := os.environ.get("GPU_NAME", "").strip():
        meta["gpu_name"] = gpu
    return meta


def questions(question_set: str) -> list[dict]:
    """The synthetic set plus any hand-written questions in eval/human/<set>.jsonl."""
    rows = []
    for path in (ROOT / "eval" / f"{question_set}.jsonl", ROOT / "eval" / "human" / f"{question_set}.jsonl"):
        if path.exists():
            rows += [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return rows


def gold_date(q: dict) -> date:
    return date.fromisoformat(q["as_of"]) if q["as_of"] else AS_OF_TODAY


def in_effect(chunk: dict, on: date) -> bool:
    return chunk["effective_from"] <= on and (chunk["effective_to"] is None or chunk["effective_to"] > on)


def retrieval(chunks: list[dict], sources: list[dict], on: date) -> dict:
    """Hit, all-source recall and top-1, counted on (document_id, version), never on document alone.
    stale_frac: share of retrieved chunks from versions not in effect on the labelled date."""
    out = {"stale_frac": sum(not in_effect(c, on) for c in chunks) / len(chunks) if chunks else None}
    if not sources:
        return out | {"hit": None, "all_sources": None, "top1_is_gold": None}
    got = [(c["document_id"], c["version"]) for c in chunks]
    want = {(s["document_id"], s["version"]) for s in sources}
    return out | {"hit": float(bool(set(got) & want)), "all_sources": float(want <= set(got)),
                  "top1_is_gold": float(bool(got) and got[0] in want)}


@functools.cache
def _title_pattern() -> tuple[re.Pattern, dict[str, str]]:
    """Document titles, longest first so "Employee Handbook 2025: Summary Slides" beats "Employee Handbook"."""
    titles = {r["title"].lower(): r["document_id"] for r in manifest()}
    return re.compile("|".join(re.escape(t) for t in sorted(titles, key=len, reverse=True)), re.I), titles


def attributed(text: str, sources: list[dict]) -> float | None:
    """Did the answer name a source's version ("version 3", "v3") for that source's document? Only meaningful for
    version-aware answers. A version mention belongs to the nearest document mentioned before it, by citation
    ("[doc:Section]") or by title ("the Employee Handbook, version 3"), or to the next one if none comes before
    ("Per version 3, ... [doc:Section]"), so the right number tied to another document doesn't count."""
    if not sources:
        return None
    pattern, titles = _title_pattern()
    mentions = sorted([(m.start(), m[1]) for m in re.finditer(r"\[([a-z0-9-]+):[^\]]+\]", text)]
                      + [(m.start(), titles[m[0].lower()]) for m in pattern.finditer(text)])
    for m in re.finditer(r"\b(?:version|v)\.?\s*(\d+)\b", text, re.I):
        before = [doc for pos, doc in mentions if pos < m.start()]
        after = [doc for pos, doc in mentions if pos > m.start()]
        doc = before[-1] if before else after[0] if after else None
        if any(s["document_id"] == doc and s["version"] == int(m[1]) for s in sources):
            return 1.0
    return 0.0


def in_parallel(work, items: list, workers: int) -> list:
    """work(item) for every item, `workers` at a time, results in item order. The first exception stops the
    items that haven't started; the ones in flight finish, so a reply already paid for reaches the cache."""
    failed = threading.Event()

    def run(item):
        if failed.is_set():  # a free worker can take the next item before the main thread cancels it
            return None
        try:
            return work(item)
        except BaseException:
            failed.set()
            raise
    pool = ThreadPoolExecutor(workers)
    try:
        futures = [pool.submit(run, item) for item in items]
        for future in wait(futures, return_when=FIRST_EXCEPTION).done:
            if error := future.exception():
                raise error
        return [future.result() for future in futures]
    finally:
        pool.shutdown(cancel_futures=True)


def qa(question_set: str, modes: list[str], split: str | None, k: int, retrieval_only: bool, fake: bool,
       reindex: bool = False, limit: int | None = None, out_dir: Path | None = None,
       workers: int = WORKERS) -> dict:
    import anthropic
    from google.genai import errors as gemini_errors

    from rag.models import LLM, Embedder, FakeEmbedder, LLMError, transient
    embedder = FakeEmbedder() if fake else Embedder()
    conn = store.connect()
    ensure_index(conn, embedder, reindex)
    llm = None if retrieval_only else LLM()
    qs = [q for q in questions(question_set) if split is None or q["split"] == split]
    if limit is not None:
        qs = qs[:limit]
    out = out_dir or RESULTS
    out.mkdir(parents=True, exist_ok=True)
    meta = provenance(embedder.name, k=k, with_llm=not retrieval_only)
    suffix = f"_k{k}" + (f"_{split}" if split else "") + ("_retrieval" if retrieval_only else "") + ("_fake" if fake else "")
    runs = {}

    def model_calls(job: tuple[dict, list[dict], date | None, date]) -> dict:
        q, chunks, as_of, gold = job
        try:
            return answered(llm, q, chunks, as_of, judge_as_of=gold)
        except (LLMError, anthropic.APIError, gemini_errors.APIError,
                urllib.error.URLError, http.client.HTTPException, TimeoutError, ConnectionError) as e:
            if not (isinstance(e, LLMError) or transient(e)):
                raise  # a bad key or model would fail every call the same way
            return {"error": f"{type(e).__name__}: {e}"}  # left out of the metrics, retried next run

    for mode in modes:  # one mode at a time, so a mode that repeats another's requests finds them in the cache
        rows, jobs = [], []
        retrieve_mode = "aware" if mode == "labelled" else "all" if mode == "all_versioned" else mode
        for q in qs:
            gold, parsed = gold_date(q), parse_as_of(q["question"])
            used = gold if mode == "labelled" else parsed
            row = {"id": q["id"], "type": q["type"], "origin": q["origin"], "split": q["split"], "group": q["group"],
                   "as_of_question": bool(q["as_of"]), "answer_changed": q["answer_changed"],
                   "as_of_gold": gold.isoformat(), "as_of_parsed": parsed.isoformat(), "as_of_used": used.isoformat(),
                   "question": q["question"], "reference_answer": q["reference_answer"]}
            chunks = retrieve(conn, embedder, q["question"], retrieve_mode, used, k)
            row |= retrieval(chunks, q["sources"], gold)
            row["retrieved"] = ";".join(f"{c['document_id']}@v{c['version']}" for c in chunks)
            rows.append(row)
            jobs.append((q, chunks, used if mode in VERSIONED else None, gold))
        if not retrieval_only:
            for row, result in zip(rows, in_parallel(model_calls, jobs, workers), strict=True):
                row |= result
        csv_path = out / f"{question_set}_{mode}{suffix}.csv"
        write_csv(csv_path, rows)
        csv_path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n")
        runs[mode] = rows
    summary = {
        "meta": meta,
        "questions": len(qs),
        "as_of_extraction": extraction(qs),
        "modes": {mode: slices(rows) for mode, rows in runs.items()},
        "deltas": deltas(runs, "hit" if retrieval_only else "correct"),
    }
    (out / f"{question_set}_summary{suffix}.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return summary


def usd(input_tokens: int, output_tokens: int) -> float:
    return (input_tokens * PRICE_IN + output_tokens * PRICE_OUT) / 1e6


def answered(llm, q: dict, chunks: list[dict], as_of: date | None, judge_as_of: date | None = None) -> dict:
    """Answer and judge one question. A refused or truncated answer is a wrong answer, not a skipped one;
    only a failed judge call leaves the question out."""
    from rag.models import LLMError
    try:
        result = answer(llm, q["question"], chunks, as_of)
    except LLMError as e:
        return {"correct": 0.0, "answer": "", "answer_error": str(e), "generation_usd": usd(e.input_tokens, e.output_tokens)}
    if not result["text"].strip():  # an empty answer is wrong; don't let the judge read it as an abstention
        return {"correct": 0.0, "answer": "", "answer_error": "empty answer",
                "generation_usd": usd(result["input_tokens"], result["output_tokens"])}
    verdict = judge(llm, q["question"], q["reference_answer"], result["text"],
                    as_of=judge_as_of if judge_as_of is not None else as_of)
    return {"correct": float(verdict["correct"]), "judge_reason": verdict["reason"],
            "attributed": attributed(result["text"], q["sources"]) if as_of is not None else None,
            "unsupported_citations": len(result["unsupported_citations"]),
            "generation_usd": usd(result["input_tokens"], result["output_tokens"]), "answer": result["text"]}


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=sorted({key for r in rows for key in r}))
        writer.writeheader()
        writer.writerows(rows)


def extraction(qs: list[dict]) -> dict:
    """How often the regex reads the labelled as-of date, on questions with and without one."""
    out = {}
    for name, group in (("dated", [q for q in qs if q["as_of"]]), ("undated", [q for q in qs if not q["as_of"]])):
        if group:
            misses = [q["id"] for q in group if parse_as_of(q["question"]) != gold_date(q)]
            out[name] = proportion(len(group) - len(misses), len(group)) | {"misses": misses}
    return out


wilson = wilson_ci


def proportion(k: int, n: int) -> dict:
    return {"k": k, "n": n, "mean": round(k / n, 3), "ci95": wilson(k, n)}


def bootstrap(values: list[float], n: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Mean and 95% percentile-bootstrap interval, for non-binary metrics."""
    data = np.asarray(values, float)
    means = np.random.default_rng(seed).choice(data, (n, len(data))).mean(axis=1)
    return float(data.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def slices(rows: list[dict]) -> dict:
    """Each metric overall and on the slices P1 reports. Binary metrics get k/n and a Wilson interval,
    which treats questions as independent; deltas between modes resample whole groups instead."""
    groups = {
        "all": rows,
        "changed_answer_now": [r for r in rows if r["answer_changed"] and not r["as_of_question"]],
        "historical": [r for r in rows if r["as_of_question"] and r["type"] != "unanswerable"],
        "unchanged": [r for r in rows if r["answer_changed"] is False],
        "unanswerable": [r for r in rows if r["type"] == "unanswerable"],
        "multi": [r for r in rows if r["type"] == "multi"],
        "origin_synthetic": [r for r in rows if r["origin"] == "synthetic"],
        "origin_human": [r for r in rows if r["origin"] == "human"],
        "split_train": [r for r in rows if r["split"] == "train"],
        "split_test": [r for r in rows if r["split"] == "test"],
    }
    out = {}
    for name, group in groups.items():
        if not group:
            continue
        out[name] = {"n": len(group)}
        for metric in BINARY:
            values = [r[metric] for r in group if r.get(metric) is not None]
            if values:
                out[name][metric] = proportion(int(sum(values)), len(values))
        if stale := [r["stale_frac"] for r in group if r.get("stale_frac") is not None]:
            mean, lo, hi = bootstrap(stale)
            out[name]["stale_frac"] = {"mean": round(mean, 3), "ci95": [round(lo, 3), round(hi, 3)], "n": len(stale)}
        if errors := sum("error" in r for r in group):
            out[name]["errors"] = errors
        if any("generation_usd" in r for r in group):
            out[name]["generation_usd"] = round(sum(r.get("generation_usd", 0.0) for r in group), 5)
    return out


def paired_delta(a: list[dict], b: list[dict], metric: str, n: int = 2000, seed: int = 0) -> dict | None:
    """Mean of b - a over the questions both scored, with a 95% interval from resampling whole groups
    (paraphrases and follow-ups of one fact move together)."""
    by_group: dict[str, list[float]] = {}
    for x, y in zip(a, b, strict=True):
        assert x["id"] == y["id"]
        if x.get(metric) is not None and y.get(metric) is not None:
            by_group.setdefault(x["group"], []).append(y[metric] - x[metric])
    if not by_group:
        return None
    sums = np.array([sum(d) for d in by_group.values()])
    counts = np.array([len(d) for d in by_group.values()])
    picks = np.random.default_rng(seed).integers(0, len(sums), (n, len(sums)))
    means = sums[picks].sum(axis=1) / counts[picks].sum(axis=1)
    return {"delta": round(float(sums.sum() / counts.sum()), 3),
            "ci95": [round(float(np.percentile(means, 2.5)), 3), round(float(np.percentile(means, 97.5)), 3)],
            "n": int(counts.sum()), "groups": len(sums)}


def deltas(runs: dict[str, list[dict]], metric: str) -> dict:
    """Every later mode minus every earlier one, overall and on the historical and changed-now slices."""
    def keep(rows: list[dict], name: str) -> list[dict]:
        if name == "historical":
            return [r for r in rows if r["as_of_question"] and r["type"] != "unanswerable"]
        if name == "changed_answer_now":
            return [r for r in rows if r["answer_changed"] and not r["as_of_question"]]
        return rows
    out = {}
    for first, second in combinations(runs, 2):
        out[f"{second} - {first}"] = {name: paired_delta(keep(runs[first], name), keep(runs[second], name), metric)
                                      for name in ("all", "historical", "changed_answer_now")}
    return {"metric": metric, "pairs": out}


def labelsheet(runs: list[Path] | Path, n: int, seed: int) -> Path:
    """A stratified random sample of answers across one or more runs in results/, without the judge's verdict."""
    run_list = [runs] if isinstance(runs, Path) else list(runs)
    rng = random.Random(seed)
    pools: list[tuple[str, list[dict]]] = []
    for run in run_list:
        rows = [r for r in csv.DictReader(run.open(encoding="utf-8")) if r.get("answer") and not r.get("error")]
        if rows:
            rng.shuffle(rows)
            pools.append((run.name, rows))
    if not pools:
        raise SystemExit(f"{', '.join(str(r) for r in run_list)} has no judged answers (was it a --retrieval-only run?)")
    sample: list[tuple[str, dict]] = []
    quotas = [n // len(pools) + (i < n % len(pools)) for i in range(len(pools))]
    leftovers: list[tuple[str, dict]] = []
    for (run_name, rows), quota in zip(pools, quotas):
        sample.extend((run_name, r) for r in rows[:quota])
        leftovers.extend((run_name, r) for r in rows[quota:])
    if len(sample) < n and leftovers:
        rng.shuffle(leftovers)
        sample.extend(leftovers[:n - len(sample)])
    rng.shuffle(sample)
    stem = run_list[0].stem if len(run_list) == 1 else f"{run_list[0].stem.split('_')[0]}_modes"
    out = RESULTS / "labels" / f"{stem}_sheet.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and any(r.get("human_correct", "").strip() for r in csv.DictReader(out.open(encoding="utf-8"))):
        raise SystemExit(f"{out} already has hand marks; move it aside before sampling again")
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["run", "id", "question", "reference_answer", "answer", "human_correct"])
        for run_name, r in sample:
            writer.writerow([run_name, r["id"], r["question"], r["reference_answer"], r["answer"], ""])
    source_metas = {
        r.name: json.loads(r.with_suffix(".meta.json").read_text(encoding="utf-8"))
        for r in run_list if r.with_suffix(".meta.json").exists()
    }
    sheet_meta = {
        "runs": [r.name for r in run_list],
        "n": len(sample),
        "requested_n": n,
        "seed": seed,
        "corpus_fingerprint": hashlib.sha256((ROOT / "corpus" / "manifest.jsonl").read_bytes()).hexdigest(),
        "git_commit": _git_commit(),
        "sources": source_metas,
    }
    out.with_suffix(".meta.json").write_text(json.dumps(sheet_meta, indent=2) + "\n")
    print(f"wrote {out}: fill human_correct with 1 or 0, then run `python -m eval.score agreement {out}`")
    return out


def kappa(pairs: list[tuple[int, int]]) -> dict:
    """Agreement and Cohen's kappa between judge (first) and human (second) labels."""
    n = len(pairs)
    observed = sum(j == h for j, h in pairs) / n
    p_judge, p_human = sum(j for j, _ in pairs) / n, sum(h for _, h in pairs) / n
    expected = p_judge * p_human + (1 - p_judge) * (1 - p_human)
    return {"n": n, "agreement": round(observed, 3),
            "kappa": round((observed - expected) / (1 - expected), 3) if expected < 1 else None,
            "judge_yes_human_no": sum(j and not h for j, h in pairs), "judge_no_human_yes": sum(h and not j for j, h in pairs)}


def agreement(sheets: list[Path]) -> dict:
    """Judge vs hand labels, per run (one run is one mode on one question set)."""
    by_run: dict[str, list[tuple[int, int]]] = {}
    verdicts: dict[str, dict] = {}
    stale: dict[str, int] = {}
    for sheet in sheets:
        for r in csv.DictReader(sheet.open(encoding="utf-8")):
            if r["human_correct"].strip() not in ("0", "1"):
                continue
            if r["run"] not in verdicts:
                verdicts[r["run"]] = {x["id"]: x for x in csv.DictReader((RESULTS / r["run"]).open(encoding="utf-8"))}
            judged = verdicts[r["run"]].get(r["id"], {})
            if not judged.get("correct") or judged.get("answer") != r["answer"]:
                stale[r["run"]] = stale.get(r["run"], 0) + 1  # the run was redone since the sheet was made
                continue
            by_run.setdefault(r["run"], []).append((int(float(judged["correct"])), int(r["human_correct"])))
    report = {run: kappa(pairs) | {"stale_labels_skipped": stale.get(run, 0)} for run, pairs in sorted(by_run.items())}
    print(json.dumps(report, indent=2))
    return report


def contradictions(threshold: float, nli_threshold: float, fake: bool, reindex: bool = False,
                   out_dir: Path | None = None) -> dict:
    from rag.models import NLI, Embedder, FakeEmbedder, FakeNLI
    from versioning import candidates, contradiction_score, evaluate_contradictions, key
    embedder, nli = (FakeEmbedder(), FakeNLI()) if fake else (Embedder(), NLI())
    conn = store.connect()
    ensure_index(conn, embedder, reindex)
    chunks = store.chunks_of_current_versions(conn, AS_OF_TODAY)
    labels = [json.loads(line) for line in (ROOT / "eval" / "contradictions.jsonl").read_text(encoding="utf-8").splitlines()]
    labelled_keys = {frozenset({key(p["a"]), key(p["b"])}) for p in labels}
    sweep = {}
    for t in (0.5, 0.6, 0.7, 0.8, 0.9):
        surfaced = candidates(chunks, t)
        sweep[t] = {"candidate_pairs": len(surfaced),
                    "candidate_recall": evaluate_contradictions(labels, chunks, {}, surfaced)["candidate_recall"]}
    pairs = candidates(chunks, threshold)
    flagged, evidence, unlabelled = {}, [], []
    for i, j, sim in pairs:
        p, (a, b) = contradiction_score(chunks[i], chunks[j], embedder, nli)
        flagged[(i, j)] = p
        entry = {"a": f"{chunks[i]['document_id']}@v{chunks[i]['version']}:{chunks[i]['section']}",
                 "b": f"{chunks[j]['document_id']}@v{chunks[j]['version']}:{chunks[j]['section']}",
                 "cosine": round(sim, 3), "contradiction": round(p, 3), "sentence_a": a, "sentence_b": b}
        evidence.append(entry)
        if p >= nli_threshold and frozenset({key(chunks[i]), key(chunks[j])}) not in labelled_keys:
            unlabelled.append(entry)
    meta = provenance(embedder.name)
    result = {"meta": meta, "candidate_threshold": threshold, "nli_threshold": nli_threshold,
              "candidate_pairs": len(pairs), "sweep": sweep,
              **evaluate_contradictions(labels, chunks, flagged, pairs, nli_threshold)}
    out = out_dir or RESULTS
    out.mkdir(parents=True, exist_ok=True)
    suffix = f"_t{threshold}" + ("_fake" if fake else "")
    (out / f"contradictions{suffix}.json").write_text(json.dumps(result, indent=2) + "\n")
    pairs_path = out / f"contradiction_pairs{suffix}.jsonl"
    pairs_path.write_text(
        "".join(json.dumps(e) + "\n" for e in sorted(evidence, key=lambda e: -e["contradiction"])))
    pairs_path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    unlabelled_path = out / ("flagged_unlabelled_pairs_fake.jsonl" if fake else "flagged_unlabelled_pairs.jsonl")
    unlabelled_path.write_text(
        "".join(json.dumps(e) + "\n" for e in sorted(unlabelled, key=lambda e: -e["contradiction"])))
    unlabelled_path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    q = sub.add_parser("qa")
    q.add_argument("--set", choices=["step0", "p1", "p1_adversarial"], required=True)
    q.add_argument("--modes", nargs="+", choices=MODES, default=["all", "current", "aware"])
    q.add_argument("--split", choices=["train", "test"])
    q.add_argument("--k", type=int, default=5)
    q.add_argument("--limit", type=int, help="evaluate only the first N questions (for smoke tests)")
    q.add_argument("--workers", type=int, default=WORKERS, help="questions answered and judged at the same time")
    q.add_argument("--out-dir", type=Path, help="output directory (defaults to results/)")
    q.add_argument("--retrieval-only", action="store_true", help="skip generation and judging (no API key needed)")
    q.add_argument("--fake", action="store_true", help="hashing embedder instead of bge-small (no model download)")
    c = sub.add_parser("contradictions")
    c.add_argument("--threshold", type=float, default=0.7, help="cosine similarity for candidate chunk pairs")
    c.add_argument("--nli-threshold", type=float, default=0.5)
    c.add_argument("--out-dir", type=Path, help="output directory (defaults to results/)")
    c.add_argument("--fake", action="store_true", help="hashing embedder and number-mismatch NLI stand-in")
    for sub_parser in (q, c):
        sub_parser.add_argument("--reindex", action="store_true",
                                help="replace an index built with a different embedder (e.g. the API's)")
    s = sub.add_parser("labelsheet")
    s.add_argument("runs", type=Path, nargs="+", help="one or more results/<set>_<mode>_k<k>.csv files from judged runs")
    s.add_argument("--n", type=int, default=50)
    s.add_argument("--seed", type=int, default=0)
    a = sub.add_parser("agreement")
    a.add_argument("sheets", type=Path, nargs="+")
    args = parser.parse_args()
    if args.command == "qa":
        if args.fake and not args.retrieval_only:
            raise SystemExit("--fake only supports --retrieval-only: a fake model can't produce answers worth judging")
        qa(args.set, args.modes, args.split, args.k, args.retrieval_only, args.fake, args.reindex, args.limit, args.out_dir,
           args.workers)
    elif args.command == "contradictions":
        contradictions(args.threshold, args.nli_threshold, args.fake, args.reindex, args.out_dir)
    elif args.command == "labelsheet":
        labelsheet(args.runs, args.n, args.seed)
    else:
        agreement(args.sheets)


if __name__ == "__main__":
    main()
