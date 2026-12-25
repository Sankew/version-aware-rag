import csv
import http.client
import io
import json
import urllib.error
import urllib.request
from datetime import date
from types import SimpleNamespace

from fastapi.testclient import TestClient

import pytest
from google.genai import errors as gemini_errors
from google.genai import types as gemini_types

from eval.score import MODES, VERSIONED, answered, attributed, bootstrap, kappa, paired_delta, provenance, questions, retrieval, wilson
from eval.validate import check
from rag import api
from rag.answer import ABSTAIN, JUDGE_SYSTEM, answer, citations, judge, prompt
from rag.ingest import ROOT, Section, chunk, manifest, parse
from rag.models import LLM, FakeEmbedder, LLMError, transient
from versioning import AS_OF_TODAY, changelog, evaluate_contradictions, parse_as_of, parse_as_of_with_source, sentences, wilson_ci


def row(document_id: str, version: int) -> dict:
    return next(r for r in manifest() if r["document_id"] == document_id and r["version"] == version)


def test_repository_data_is_valid():
    assert check() == []


def test_parse_markdown_html_and_pdf_into_sections():
    v3 = {s.heading: s.text for s in parse(ROOT / row("employee-handbook", 3)["path"], "Employee Handbook")}
    assert "Remote work" not in v3 and "Where you work" in v3 and "Up to 10 unused days" in v3["Vacation"]
    faq = {s.heading: s.text for s in parse(ROOT / row("benefits-faq", 1)["path"], "Benefits FAQ")}
    assert "20 vacation days" in faq["Time off"] and "Intranet home" in faq["Benefits FAQ"]
    calendar = parse(ROOT / row("holiday-calendar-2026", 1)["path"], "2026 Holiday Calendar")
    assert "14 Sep | Founders' Day" in calendar[0].text
    pdf = parse(ROOT / row("tern-datasheet", 2)["path"], "Tern AMR Datasheet")
    assert [s.heading for s in pdf] == ["Tern AMR Datasheet"] and "600 kg" in pdf[0].text


def test_chunks_respect_budget_and_carry_overlap():
    text = "\n".join(f"Line {i} has six words here." for i in range(40))
    chunks = chunk({"document_id": "d", "version": 1, "title": "T"}, [Section("S", text)], budget=40, overlap=10)
    assert len(chunks) > 1
    assert all(len(c.content.split()) <= 40 for c in chunks)
    assert all(c.content.startswith("T, S\n") for c in chunks)
    first, second = chunks[0].content.splitlines(), chunks[1].content.splitlines()
    assert first[-1] == second[1]  # last line of a chunk opens the next one


def test_carried_overlap_never_pushes_a_chunk_over_budget_and_empty_sections_are_skipped():
    lines = ["one two three four five", " ".join("abcdefghijklmnopqrstuvwxyzabcd")]  # 5 and 30 tokens
    chunks = chunk({"document_id": "d", "version": 1, "title": "T"}, [Section("S", "\n".join(lines * 3)), Section("Empty", "")],
                   budget=36, overlap=10)
    assert all(len(c.content.split()) <= 36 for c in chunks) and len(chunks) > 1
    assert {c.section for c in chunks} == {"S"}


def test_html_keeps_text_after_the_last_block_and_rows_without_closing_tags(tmp_path):
    page = tmp_path / "p.html"
    page.write_text("<h1>Title</h1><p>First.</p>Trailing text with no closing tag", encoding="utf-8")
    assert parse(page, "T")[0].text == "First.\nTrailing text with no closing tag"
    page.write_text("<h1>Fees</h1><table><tr><td>A<td>1<tr><td>B<td>2</table><p>After.", encoding="utf-8")
    assert parse(page, "T")[0].text == "A | 1\nB | 2\nAfter."


def test_as_of_dates():
    today = date(2026, 10, 1)
    assert parse_as_of("How many vacation days do we get?") == today
    assert parse_as_of("How many days did we get in 2024?") == date(2024, 12, 31)
    assert parse_as_of("Before 1  March 2026, how many days?") == date(2026, 2, 28)  # doubled space
    assert parse_as_of("As of June 2025, how many office days?") == date(2025, 6, 30)
    assert parse_as_of("As of 20 February 2026, what was the carry-over?") == date(2026, 2, 20)
    assert parse_as_of("What changed on March 1, 2026?") == date(2026, 3, 1)
    assert parse_as_of("What will apply in 2027?") == today  # capped at the eval clock
    assert parse_as_of("As of 2026-01-15, who approved?") == date(2026, 1, 15)


def test_as_of_ignores_impossible_dates_and_numbers_that_are_not_years():
    today = date(2026, 10, 1)
    assert parse_as_of("As of 31 February 2026, what applied?") == date(2026, 2, 28)  # the month's last day
    assert parse_as_of("As of February 31, 2026?") == date(2026, 2, 28)
    assert parse_as_of("As of 2025-02-30?") == date(2025, 2, 28)
    assert parse_as_of("What applied on 2026-13-01?") == today
    assert parse_as_of("Who approves a purchase for 1500 dollars?") == today
    assert parse_as_of("Who approves a purchase for 2000 dollars?") == today
    assert parse_as_of("Does the budget cover a course for $2000?") == today
    assert parse_as_of("Who signs off on an order for 2025 USD?") == today
    assert parse_as_of("Warranty for 1950 robots?") == today
    assert parse_as_of("Quote for 2000 units?") == today
    assert parse_as_of("Catering for 2000 people?") == today
    assert parse_as_of("Traffic spikes by 2000%?") == today
    assert parse_as_of("Is a battery covered for 1200 charge cycles?") == today
    assert parse_as_of("May employees buy their old laptop?") == today


def test_as_of_abbreviated_months_slashes_quarters_before_and_source():
    today = date(2026, 10, 1)
    assert parse_as_of_with_source("How many vacation days do we get?") == (today, "default")
    assert parse_as_of_with_source("As of Feb 2026, what was the carryover?") == (date(2026, 2, 28), "question")
    assert parse_as_of_with_source("As of Sept 2025, what was the stipend?") == (date(2025, 9, 30), "question")
    assert parse_as_of_with_source("As of Jan. 2026, what was the limit?") == (date(2026, 1, 31), "question")
    assert parse_as_of_with_source("On Mar 1, 2026, what applied?") == (date(2026, 3, 1), "question")
    assert parse_as_of_with_source("As of 02/20/2026, what applied?") == (date(2026, 2, 20), "question")
    assert parse_as_of_with_source("As of 13/01/2026, what applied?") == (today, "default")
    assert parse_as_of_with_source("In Q1 2025, what was the hotel cap?") == (date(2025, 3, 31), "question")
    assert parse_as_of_with_source("As of Q4 2025, what was the budget?") == (date(2025, 12, 31), "question")
    assert parse_as_of_with_source("Before 1 March 2026, what applied?") == (date(2026, 2, 28), "question")
    assert parse_as_of_with_source("Before March 2026, what applied?") == (date(2026, 2, 28), "question")
    assert parse_as_of_with_source("Before Q1 2026, what applied?") == (date(2025, 12, 31), "question")
    assert parse_as_of_with_source("Before 2025, what applied?") == (date(2024, 12, 31), "question")
    assert parse_as_of_with_source("Before 03/01/2026, what applied?") == (date(2026, 2, 28), "question")
    assert parse_as_of_with_source("Before 2000 dollars is spent, who approves?") == (today, "default")


def test_adversarial_dated_questions_parse_to_their_gold_dates():
    rows = [json.loads(line) for line in (ROOT / "eval" / "human" / "p1_adversarial.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) >= 15
    for q in rows:
        expected = date.fromisoformat(q["as_of"]) if q["as_of"] else AS_OF_TODAY
        got, source = parse_as_of_with_source(q["question"])
        assert got == expected, q["id"]
        assert source == ("question" if q["as_of"] else "default"), q["id"]


def test_changelog_reports_added_removed_and_changed_sections():
    log = changelog("employee-handbook")
    assert "**Removed** Remote work" in log and "**Added** Where you work" in log
    assert "- Full-time employees receive 20 paid vacation days" in log and "+ Full-time employees receive 25" in log


class FakeClient:
    def __init__(self, text: str, stop_reason: str = "end_turn") -> None:
        self.text, self.stop_reason, self.calls = text, stop_reason, []
        self.messages = self

    def create(self, **request):
        self.calls.append(request)
        return SimpleNamespace(stop_reason=self.stop_reason, model=request["model"],
                               content=[SimpleNamespace(type="text", text=self.text)],
                               usage=SimpleNamespace(input_tokens=100, output_tokens=20))


def test_llm_cache_and_request_shape(tmp_path):
    client = FakeClient(json.dumps({"correct": True, "reason": "same number"}))
    llm = LLM(client, tmp_path)
    first = judge(llm, "Q?", "25 days.", "You get 25 days [employee-handbook:Vacation].")
    second = judge(llm, "Q?", "25 days.", "You get 25 days [employee-handbook:Vacation].")
    assert first["correct"] and not first["cached"] and second["cached"] and len(client.calls) == 1
    request = client.calls[0]
    assert "temperature" not in request and request["output_config"]["effort"] == "high"
    assert request["output_config"]["format"]["type"] == "json_schema"
    assert [p.suffix for p in tmp_path.iterdir()] == [".json"]  # written atomically, no temp files left


@pytest.mark.parametrize("stop_reason", ["max_tokens", "refusal", "end_turn"])  # end_turn: the JSON is cut short
def test_incomplete_responses_raise_and_are_not_cached(tmp_path, stop_reason):
    client = FakeClient('{"correct": tr', stop_reason)
    llm = LLM(client, tmp_path)
    for _ in range(2):
        with pytest.raises(LLMError):
            judge(llm, "Q?", "25 days.", "25 days.")
    assert len(client.calls) == 2 and not list(tmp_path.iterdir())


def test_empty_end_turn_reply_raises_and_is_not_cached(tmp_path):
    client = FakeClient(" ")
    llm = LLM(client, tmp_path)
    for _ in range(2):
        with pytest.raises(LLMError, match="empty response") as raised:
            answer(llm, "How many vacation days?",
                   [{"document_id": "employee-handbook", "section": "Vacation", "content": "25 days."}])
    assert raised.value.output_tokens == 20 and len(client.calls) == 2 and not list(tmp_path.iterdir())


def test_versioned_prompt_and_citations():
    excerpt = {"document_id": "employee-handbook", "section": "Vacation", "title": "Employee Handbook", "version": 2,
               "effective_from": date(2025, 3, 1), "effective_to": date(2026, 3, 1), "content": "25 days."}
    text = prompt("How many days?", [excerpt], as_of=date(2025, 6, 30))
    assert "version 2, in effect 2025-03-01 to 2026-03-01" in text and "As-of date: 2025-06-30" in text
    assert "version" not in prompt("How many days?", [excerpt])
    assert "<excerpt>\n[employee-handbook:Vacation]" in text and text.count("</excerpt>") == 1
    assert citations("25 days [employee-handbook:Vacation] and [benefits-faq:Time off] [employee-handbook:Vacation].") == [
        ("employee-handbook", "Vacation"), ("benefits-faq", "Time off")]


def test_a_refused_or_truncated_answer_is_scored_wrong_with_its_cost(tmp_path):
    q = {"question": "How many days?", "reference_answer": "25.", "sources": []}
    excerpt = {"document_id": "employee-handbook", "section": "Vacation", "content": "25 days."}
    row = answered(LLM(FakeClient("25", "max_tokens"), tmp_path), q, [excerpt], None)
    assert row["correct"] == 0.0 and row["generation_usd"] > 0 and "max_tokens" in row["answer_error"]


def test_answer_keeps_only_retrieved_citations_and_abstains_without_a_call_when_nothing_is_retrieved(tmp_path):
    client = FakeClient("25 days [employee-handbook:Vacation], see also [made-up:Page].")
    excerpt = {"document_id": "employee-handbook", "section": "Vacation", "content": "25 days."}
    result = answer(LLM(client, tmp_path), "How many days?", [excerpt])
    assert result["citations"] == [("employee-handbook", "Vacation")]
    assert result["unsupported_citations"] == [("made-up", "Page")]
    assert "[made-up:Page]" not in result["text"] and "[employee-handbook:Vacation]" in result["text"]
    empty = answer(LLM(client, tmp_path), "How many days?", [])
    assert empty["text"] == ABSTAIN and len(client.calls) == 1


def test_metrics():
    mean, lo, hi = bootstrap([1, 1, 0, 1, 0, 1, 1, 1])
    assert lo <= mean <= hi and mean == 0.75
    lo, hi = wilson(3, 3)
    assert 0.4 < lo < 0.5 and hi == 1.0  # not [1, 1] at n = 3
    sources = [{"document_id": "employee-handbook", "version": 3}]
    v2 = {"document_id": "employee-handbook", "version": 2, "effective_from": date(2025, 3, 1), "effective_to": date(2026, 3, 1)}
    v3 = {"document_id": "employee-handbook", "version": 3, "effective_from": date(2026, 3, 1), "effective_to": None}
    on = date(2026, 10, 1)
    assert retrieval([v2], sources, on) == {"hit": 0.0, "all_sources": 0.0, "top1_is_gold": 0.0, "stale_frac": 1.0}
    assert retrieval([v2, v3], sources, on) == {"hit": 1.0, "all_sources": 1.0, "top1_is_gold": 0.0, "stale_frac": 0.5}
    assert retrieval([], [], on) == {"hit": None, "all_sources": None, "top1_is_gold": None, "stale_frac": None}
    assert attributed("Per version 3, effective 1 March 2026, 25 days [employee-handbook:Vacation].", sources) == 1.0
    assert attributed("25 days (handbook v3) [employee-handbook:Vacation].", sources) == 1.0
    assert attributed("25 days [employee-handbook:Vacation].", sources) == 0.0
    assert attributed("Per version 3, 25 days.", sources) == 0.0  # names the version but cites nothing
    # the right version number on the wrong document is not attribution
    assert attributed("Release notes version 3 say 25 [release-notes:3.0].", sources) == 0.0
    # the version belongs to the nearest citation before it, even across a sentence break
    assert attributed("25 days [employee-handbook:Vacation]. The FAQ [benefits-faq:Time off] is version 3.", sources) == 0.0
    assert attributed("25 days [employee-handbook:Vacation]. This comes from the handbook, version 3.", sources) == 1.0
    # a title counts as a mention: "Employee Handbook, version 3" attributes even when the citation was removed
    assert attributed("25 days. This is from the Employee Handbook, version 3.", sources) == 1.0
    assert attributed("25 days [employee-handbook:Vacation], unlike the Benefits FAQ version 3.", sources) == 0.0


def test_paired_delta_resamples_groups_and_kappa():
    a = [{"id": str(i), "group": f"g{i // 2}", "correct": 0.0} for i in range(10)]
    b = [{"id": str(i), "group": f"g{i // 2}", "correct": float(i % 2)} for i in range(10)]
    result = paired_delta(a, b, "correct")
    assert result["delta"] == 0.5 and result["groups"] == 5 and result["ci95"] == [0.5, 0.5]  # every group is +0.5
    assert kappa([(1, 1), (0, 0), (1, 0), (1, 1)]) == {"n": 4, "agreement": 0.75, "kappa": 0.5,
                                                        "judge_yes_human_no": 1, "judge_no_human_yes": 0}


def test_contradiction_evaluation_counts_pairs_by_section():
    def c(doc, section):
        return {"document_id": doc, "version": 1, "section": section}
    chunks = [c("faq", "Time off"), c("handbook", "Vacation"), c("contractors", "Time off")]
    labels = [{"a": c("faq", "Time off"), "b": c("handbook", "Vacation"), "label": "contradiction", "kind": "numeric"},
              {"a": c("contractors", "Time off"), "b": c("handbook", "Vacation"), "label": "consistent", "kind": "scope"}]
    result = evaluate_contradictions(labels, chunks, {(0, 1): 0.9, (1, 2): 0.8}, [(0, 1, 0.8), (1, 2, 0.7)])
    assert result["candidate_recall"] == 1.0 and result["nli_recall"] == 1.0 and result["end_to_end_recall"] == 1.0
    assert result["precision_on_labelled"] == 0.5 and result["false_positives_on_hard_negatives"] == 1
    assert set(result["ci95"]) == {"candidate_recall", "nli_recall", "end_to_end_recall", "precision_on_labelled"}
    assert result["ci95"]["precision_on_labelled"][0] < 0.5 < result["ci95"]["precision_on_labelled"][1]


def test_nli_recall_counts_only_pairs_the_candidate_filter_surfaced():
    def c(doc, section):
        return {"document_id": doc, "version": 1, "section": section}
    chunks = [c("a", "x"), c("b", "x"), c("c", "x"), c("d", "x")]
    labels = [{"a": c("a", "x"), "b": c("b", "x"), "label": "contradiction", "kind": "numeric"},
              {"a": c("c", "x"), "b": c("d", "x"), "label": "contradiction", "kind": "policy"}]
    result = evaluate_contradictions(labels, chunks, {(0, 1): 0.9}, [(0, 1, 0.9)])  # c-d was never a candidate
    assert result["candidate_recall"] == 0.5 and result["nli_recall"] == 1.0 and result["end_to_end_recall"] == 0.5
    assert result["by_kind"]["contradiction/policy"] == {"labelled": 1, "surfaced": 0, "flagged": 0}


def test_sentences_skip_header_and_document_stamps():
    content = ("Handbook, Intro\nVersion 2 · Effective 1 March 2025 · Owner: People Operations\nYou get 25 days. Plan ahead.\n"
               "Published December 2025. 12 paid holidays.\nThe calendar is published each December.\n"
               "Applies to: full-time employees")
    assert sentences(content) == ["You get 25 days.", "12 paid holidays.", "The calendar is published each December.",
                                  "Applies to: full-time employees"]


def test_api_validates_answers_and_maps_model_failures(monkeypatch):
    chunk_row = {"document_id": "employee-handbook", "version": 3, "section": "Vacation", "title": "Employee Handbook",
                 "effective_from": date(2026, 3, 1), "effective_to": None, "content": "25 days.", "score": 0.9}
    searched = []

    def fake_search(svc, question, mode, as_of):
        searched.append(as_of)
        return [chunk_row]

    def fake_answer(llm, question, chunks, as_of):
        if "fail" in question:
            raise LLMError("max_tokens")
        return {"text": "25 days [employee-handbook:Vacation].", "citations": [("employee-handbook", "Vacation")]}
    monkeypatch.setattr(api, "search", fake_search)
    monkeypatch.setattr(api, "answer", fake_answer)
    api.app.dependency_overrides[api.services] = lambda: SimpleNamespace(embedder=FakeEmbedder(), llm="llm")
    try:
        client = TestClient(api.app)
        response = client.post("/ask", json={"question": "As of June 2025, how many days?"})
        assert response.status_code == 200
        body = response.json()
        assert body["as_of"] == "2025-06-30" and body["as_of_source"] == "question" and body["citations"][0]["section"] == "Vacation"
        assert body["sources"][0]["version"] == 3
        undated = client.post("/ask", json={"question": "How many days?"}).json()
        assert undated["as_of"] == date.today().isoformat() and undated["as_of_source"] == "default"
        overridden = client.post("/ask", json={"question": "How many days?", "as_of": "2024-06-01"}).json()
        assert overridden["as_of"] == "2024-06-01" and overridden["as_of_source"] == "request"
        current_resp = client.post("/ask", json={"question": "How many days?", "mode": "current"}).json()
        assert current_resp["as_of"] is None and current_resp["as_of_source"] is None
        assert searched[-1] == date.today()  # the real clock, not the eval's
        assert client.post("/ask", json={"question": "please fail"}).status_code == 502
        assert client.post("/ask", json={"question": "   "}).status_code == 422
        assert client.post("/ask", json={"question": "a\x00b"}).status_code == 422
        assert client.post("/ask", json={"question": "x", "mode": "bogus"}).status_code == 422
    finally:
        api.app.dependency_overrides.clear()


def test_labelsheet_preserves_hand_marks(tmp_path, monkeypatch):
    import eval.score as scoring
    monkeypatch.setattr(scoring, "RESULTS", tmp_path)
    run = tmp_path / "p1_aware.csv"
    run.write_text("id,question,reference_answer,answer,correct\na,Q,25,25,1\n")
    sheet = tmp_path / "labels" / "p1_aware_sheet.csv"
    sheet.parent.mkdir()
    sheet.write_text("id,human_correct\na,1\n")
    with pytest.raises(SystemExit, match="already has hand marks"):
        scoring.labelsheet(run, 1, 0)


def test_real_model_client_requires_explicit_model_ids(monkeypatch):
    monkeypatch.delenv("GENERATOR_MODEL", raising=False)
    monkeypatch.delenv("JUDGE_MODEL", raising=False)
    with pytest.raises(ValueError, match="GENERATOR_MODEL"):
        LLM()


class FakeGemini:
    """Stands in for google.genai.Client: answers every call with `text` and the given finish reason."""

    def __init__(self, text: str, finish: str = "STOP") -> None:
        self.text, self.finish, self.calls = text, finish, []
        self.models = self

    def generate_content(self, model, contents, config):
        self.calls.append({"model": model, "contents": contents, "config": config})
        return SimpleNamespace(
            candidates=[SimpleNamespace(finish_reason=gemini_types.FinishReason[self.finish])], text=self.text,
            usage_metadata=SimpleNamespace(prompt_token_count=100, candidates_token_count=20, thoughts_token_count=30),
            model_version=f"{model}-001", prompt_feedback=None)


def test_gemini_models_get_a_json_schema_and_thinking_level_and_thinking_counts_as_output(tmp_path):
    gemini = FakeGemini(json.dumps({"correct": True, "reason": "same"}))
    schema = {"type": "object", "properties": {"correct": {"type": "boolean"}}}
    llm = LLM(cache_dir=tmp_path, gemini=gemini)
    result = llm.complete("gemini-test-pro", "Grade it.", "Q?", effort="high", max_tokens=16000, schema=schema)
    config = gemini.calls[0]["config"]
    assert config.system_instruction == "Grade it." and config.max_output_tokens == 16000
    assert config.thinking_config.thinking_level == gemini_types.ThinkingLevel.HIGH and config.temperature is None
    assert config.response_mime_type == "application/json" and config.response_json_schema == schema
    assert result["input_tokens"] == 100 and result["output_tokens"] == 50
    assert llm.complete("gemini-test-pro", "Grade it.", "Q?", effort="high", max_tokens=16000, schema=schema)["cached"]


@pytest.mark.parametrize("finish", ["MAX_TOKENS", "SAFETY"])
def test_gemini_incomplete_responses_raise_with_their_cost_and_are_not_cached(tmp_path, finish):
    llm = LLM(cache_dir=tmp_path, gemini=FakeGemini("partial", finish))
    with pytest.raises(LLMError) as raised:
        llm.complete("gemini-test-flash", "s", "p", effort="low", max_tokens=10)
    assert raised.value.output_tokens == 50 and not list(tmp_path.iterdir())


def test_gemini_rate_limits_are_transient_and_bad_requests_are_not():
    assert transient(gemini_errors.ClientError(429, {"error": {"message": "quota"}}))
    daily = {"error": {"message": "quota", "details": [{"violations": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]}]}}
    assert not transient(gemini_errors.ClientError(429, daily))
    assert transient(gemini_errors.ServerError(503, {"error": {"message": "overloaded"}}))
    assert not transient(gemini_errors.ClientError(400, {"error": {"message": "unknown model"}}))


def test_judge_rubric_and_as_of_date(tmp_path):
    assert "without committing to the one in effect is incorrect" in JUDGE_SYSTEM
    client = FakeClient(json.dumps({"correct": True, "reason": "matches"}))
    judge(LLM(client, tmp_path), "Q?", "25 days.", "25 days.", as_of=date(2025, 6, 30))
    assert "<as_of_date>\n2025-06-30\n</as_of_date>" in client.calls[0]["messages"][0]["content"]


def test_all_versioned_mode_and_labelsheet_across_modes(tmp_path, monkeypatch):
    import eval.score as scoring
    assert "all_versioned" in MODES and "all_versioned" in VERSIONED
    monkeypatch.setattr(scoring, "RESULTS", tmp_path)
    r1 = tmp_path / "p1_all_k5.csv"
    r2 = tmp_path / "p1_aware_k5.csv"
    r1.write_text("id,question,reference_answer,answer,correct\nq1,Q1,A1,Ans1,1\nq2,Q2,A2,Ans2,0\n")
    r2.write_text("id,question,reference_answer,answer,correct\nq1,Q1,A1,Ans1b,1\nq2,Q2,A2,Ans2b,1\n")
    out = scoring.labelsheet([r1, r2], n=4, seed=0)
    rows = list(csv.DictReader(out.open(encoding="utf-8")))
    assert len(rows) == 4 and {r["run"] for r in rows} == {"p1_all_k5.csv", "p1_aware_k5.csv"}


def test_validator_rejects_dated_answer_changed_with_only_current_sources(tmp_path, monkeypatch):
    import eval.validate as validate_mod
    bad = tmp_path / "eval"
    bad.mkdir()
    (bad / "human").mkdir()
    (bad / "contradictions.jsonl").write_text("", encoding="utf-8")
    (bad / "p1.jsonl").write_text(json.dumps({
        "id": "bad-001", "question": "As of 1 March 2026?", "reference_answer": "10 days.",
        "sources": [{"document_id": "employee-handbook", "version": 3}], "type": "single", "history": [],
        "as_of": "2026-03-01", "answer_changed": True, "group": "g", "split": "test", "origin": "synthetic",
    }) + "\n", encoding="utf-8")
    real_root = validate_mod.ROOT
    monkeypatch.setattr(validate_mod, "manifest", lambda: [
        {**r, "path": str(real_root / r["path"])} for r in manifest()
    ])
    monkeypatch.setattr(validate_mod, "ROOT", tmp_path)
    errs = validate_mod.check()
    assert any("answer_changed=true but all sources are current" in e for e in errs)


def test_openai_compatible_backend_cache_and_errors(tmp_path, monkeypatch):
    calls = []

    class FakeResponse:
        def __init__(self, payload: dict) -> None:
            self._data = json.dumps(payload).encode("utf-8")

        def read(self, n: int = -1) -> bytes:
            return self._data

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def fake_urlopen(req, timeout=None):
        body = json.loads(req.data.decode("utf-8"))
        calls.append({"url": req.full_url, "body": body, "headers": dict(req.header_items())})
        return FakeResponse({
            "model": body["model"],
            "choices": [{"finish_reason": "stop", "message": {"content": json.dumps({"correct": True, "reason": "ok"})}}],
            "usage": {"prompt_tokens": 42, "completion_tokens": 7},
        })

    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:8000/v1")
    monkeypatch.setenv("GENERATOR_MODEL", "org/gen")
    monkeypatch.setenv("JUDGE_MODEL", "org/judge")
    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    schema = {"type": "object", "properties": {"correct": {"type": "boolean"}}, "required": ["correct"]}
    llm = LLM(cache_dir=tmp_path)
    first = llm.complete("org/judge", "Grade it.", "Q?", effort="high", max_tokens=256, schema=schema)
    second = llm.complete("org/judge", "Grade it.", "Q?", effort="high", max_tokens=256, schema=schema)
    third = llm.complete("org/judge", "Grade it.", "Q?", effort="low", max_tokens=256, schema=schema)
    assert not first["cached"] and second["cached"] and not third["cached"]  # effort stays in cache key
    assert len(calls) == 2
    assert calls[0]["url"] == "http://127.0.0.1:8000/v1/chat/completions"
    assert "effort" not in calls[0]["body"]
    assert calls[0]["body"]["messages"] == [{"role": "system", "content": "Grade it."}, {"role": "user", "content": "Q?"}]
    assert calls[0]["body"]["response_format"] == {
        "type": "json_schema", "json_schema": {"name": "verdict", "schema": schema, "strict": True}
    }
    assert first["input_tokens"] == 42 and first["output_tokens"] == 7

    # Non-stop finish_reason raises LLMError with token usage and is not cached
    def fake_truncated(req, timeout=None):
        return FakeResponse({
            "model": "org/gen",
            "choices": [{"finish_reason": "length", "message": {"content": "cut"}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 256},
        })

    monkeypatch.setattr(urllib.request, "urlopen", fake_truncated)
    with pytest.raises(LLMError) as exc:
        llm.complete("org/gen", "Sys", "User", effort="low", max_tokens=256)
    assert exc.value.input_tokens == 10 and exc.value.output_tokens == 256

    # Transient error classification for urllib
    assert transient(urllib.error.URLError("connection refused"))
    assert transient(urllib.error.HTTPError("http://x", 429, "rate", {}, io.BytesIO(b"")))
    assert transient(urllib.error.HTTPError("http://x", 503, "down", {}, io.BytesIO(b"")))
    assert not transient(urllib.error.HTTPError("http://x", 400, "bad", {}, io.BytesIO(b"")))
    assert not transient(urllib.error.HTTPError("http://x", 401, "auth", {}, io.BytesIO(b"")))

    # Provenance meta
    monkeypatch.setenv("GPU_NAME", "NVIDIA L4")
    meta = provenance("fake-hashing", k=5, with_llm=True)
    assert meta["generator_model"] == "org/gen" and meta["judge_model"] == "org/judge"
    assert meta["backend"] == {"provider": "openai-compatible", "host": "127.0.0.1:8000"}
    assert meta["embedder"] == "fake-hashing" and meta["k"] == 5 and meta["gpu_name"] == "NVIDIA L4"
    assert len(meta["corpus_fingerprint"]) == 64


def test_as_of_rejects_numeric_continuations_and_keeps_sentence_subjects():
    today = date(2026, 10, 1)
    assert parse_as_of_with_source("Who approves a purchase for 2025.50 dollars?") == (today, "default")
    assert parse_as_of_with_source("Before 2025-99-10, what applied?") == (today, "default")
    assert parse_as_of_with_source("In 2025 people could carry over 5 days.") == (date(2025, 12, 31), "question")
    assert parse_as_of_with_source("Before 2025 employees received 20 days.") == (date(2024, 12, 31), "question")
    assert parse_as_of_with_source("Catering for 2000 people?") == (today, "default")


def test_openai_compatible_cache_keys_on_endpoint_and_revision(tmp_path, monkeypatch):
    calls = []

    class FakeResponse:
        def __init__(self, body: bytes) -> None:
            self._body = body

        def read(self, n: int = -1) -> bytes:
            return self._body

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def fake_urlopen(req, timeout=None):
        calls.append(req.full_url)
        payload = {"model": "org/gen", "choices": [{"finish_reason": "stop", "message": {"content": "ok"}}],
                   "usage": {"prompt_tokens": 1, "completion_tokens": 1}}
        return FakeResponse(json.dumps(payload).encode("utf-8"))

    monkeypatch.setenv("GENERATOR_MODEL", "org/gen")
    monkeypatch.setenv("JUDGE_MODEL", "org/judge")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:8000/v1")
    monkeypatch.setenv("GEN_REVISION", "rev-a")
    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    llm = LLM(cache_dir=tmp_path)
    assert not llm.complete("org/gen", "s", "p", effort="low", max_tokens=16)["cached"]
    # Normalized equivalent endpoint hits the same cache entry
    monkeypatch.setenv("OPENAI_BASE_URL", "HTTP://127.0.0.1:8000/v1/")
    assert llm.complete("org/gen", "s", "p", effort="low", max_tokens=16)["cached"]
    # Different endpoint misses cache
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:8001/v1")
    assert not llm.complete("org/gen", "s", "p", effort="low", max_tokens=16)["cached"]
    # Different pinned revision misses cache
    monkeypatch.setenv("GEN_REVISION", "rev-b")
    assert not llm.complete("org/gen", "s", "p", effort="low", max_tokens=16)["cached"]
    assert len(calls) == 3


def test_incomplete_read_invalid_envelope_and_empty_verdict_handling(tmp_path, monkeypatch):
    assert transient(http.client.IncompleteRead(b"partial", 10))

    class RawResponse:
        def __init__(self, raw: bytes) -> None:
            self._raw = raw

        def read(self, n: int = -1) -> bytes:
            return self._raw

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setenv("GENERATOR_MODEL", "org/gen")
    monkeypatch.setenv("JUDGE_MODEL", "org/judge")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:8000/v1")
    llm = LLM(cache_dir=tmp_path)

    for raw in (b"<html>502 Bad Gateway</html>", b"[]", json.dumps({"choices": []}).encode("utf-8")):
        monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=None, r=raw: RawResponse(r))
        with pytest.raises(LLMError):
            llm.complete("org/gen", "s", "p", effort="low", max_tokens=16)

    # Empty {} judge verdict is rejected before caching
    empty_verdict = json.dumps({
        "model": "org/judge",
        "choices": [{"finish_reason": "stop", "message": {"content": "{}"}}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 2},
    }).encode("utf-8")
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=None: RawResponse(empty_verdict))
    with pytest.raises(LLMError, match="missing required fields"):
        judge(llm, "Q?", "25 days.", "25 days.")
    assert not list(tmp_path.iterdir())


def test_p1_adversarial_set_provenance_sidecars_and_shared_wilson(tmp_path, monkeypatch):
    import eval.score as scoring
    assert wilson is wilson_ci
    assert len(questions("p1_adversarial")) == 18

    # Labelsheet sidecar provenance
    monkeypatch.setattr(scoring, "RESULTS", tmp_path)
    r1 = tmp_path / "p1_all_k5.csv"
    r1.write_text("id,question,reference_answer,answer,correct\nq1,Q1,A1,Ans1,1\n")
    r1.with_suffix(".meta.json").write_text(json.dumps({"embedder": "fake-hashing"}) + "\n")
    sheet = scoring.labelsheet([r1], n=1, seed=7)
    sheet_meta = json.loads(sheet.with_suffix(".meta.json").read_text(encoding="utf-8"))
    assert sheet_meta["runs"] == ["p1_all_k5.csv"] and sheet_meta["seed"] == 7
    assert sheet_meta["sources"]["p1_all_k5.csv"]["embedder"] == "fake-hashing"

    # Contradiction JSONL sidecar provenance
    monkeypatch.setattr(scoring.store, "connect", lambda: object())
    monkeypatch.setattr(scoring, "ensure_index", lambda conn, embedder, reindex: None)
    monkeypatch.setattr(scoring.store, "chunks_of_current_versions", lambda conn, as_of: [])
    scoring.contradictions(threshold=0.7, nli_threshold=0.5, fake=True)
    for stem in ("contradiction_pairs_t0.7_fake", "flagged_unlabelled_pairs_fake"):
        sidecar = json.loads((tmp_path / f"{stem}.meta.json").read_text(encoding="utf-8"))
        assert sidecar["embedder"] == "fake-hashing" and len(sidecar["corpus_fingerprint"]) == 64


def test_contradictions_out_dir_writes_only_to_target(tmp_path, monkeypatch):
    import sys
    import eval.score as scoring

    default_dir = tmp_path / "default_results"
    smoke_dir = tmp_path / "nested" / "smoke"
    monkeypatch.setattr(scoring, "RESULTS", default_dir)
    monkeypatch.setattr(scoring.store, "connect", lambda: object())
    monkeypatch.setattr(scoring, "ensure_index", lambda conn, embedder, reindex: None)
    monkeypatch.setattr(scoring.store, "chunks_of_current_versions", lambda conn, as_of: [])
    monkeypatch.setattr(sys, "argv", ["eval.score", "contradictions", "--fake", "--out-dir", str(smoke_dir)])

    scoring.main()

    assert not default_dir.exists()
    assert (smoke_dir / "contradictions_t0.7_fake.json").exists()
    assert (smoke_dir / "contradiction_pairs_t0.7_fake.jsonl").exists()
    assert (smoke_dir / "flagged_unlabelled_pairs_fake.jsonl").exists()


def test_empty_openai_compatible_reply_raises_and_is_not_cached(tmp_path, monkeypatch):
    # an empty reply (e.g. a refusal or a blank follow-up rewrite) must fail and be retried, not replayed
    import io
    monkeypatch.setenv("GENERATOR_MODEL", "open-gen")
    monkeypatch.setenv("JUDGE_MODEL", "open-judge")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:8000/v1")
    monkeypatch.delenv("JUDGE_OPENAI_BASE_URL", raising=False)
    body = json.dumps({"choices": [{"finish_reason": "stop", "message": {"content": "  "}}],
                       "usage": {"prompt_tokens": 3, "completion_tokens": 0}}).encode()

    class Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=None: Resp(body))
    with pytest.raises(LLMError, match="empty response"):
        LLM(cache_dir=tmp_path).complete("open-gen", "sys", "usr", effort="low", max_tokens=16)
    assert not list(tmp_path.glob("*.json"))


def test_effort_comes_from_the_environment_and_rejects_unknown_levels():
    import os
    import subprocess
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    code = "import rag.models as m; print(m.GENERATOR_EFFORT, m.JUDGE_EFFORT)"

    def run(**env):
        clean = {k: v for k, v in os.environ.items() if k not in ("GENERATOR_EFFORT", "JUDGE_EFFORT")}
        return subprocess.run([sys.executable, "-c", code], cwd=root, env={**clean, **env}, capture_output=True, text=True)

    assert run().stdout.split() == ["low", "high"]
    assert run(GENERATOR_EFFORT="medium", JUDGE_EFFORT="xhigh").stdout.split() == ["medium", "xhigh"]
    bad = run(JUDGE_EFFORT="extreme")
    assert bad.returncode != 0 and "JUDGE_EFFORT must be one of" in bad.stderr


def test_blank_cache_entry_is_called_again(tmp_path):
    client = FakeClient("25 days [employee-handbook:Vacation].")
    llm = LLM(client, tmp_path)
    chunks = [{"document_id": "employee-handbook", "section": "Vacation", "content": "25 days."}]
    answer(llm, "How many vacation days?", chunks)
    [entry] = tmp_path.iterdir()
    entry.write_text(json.dumps({**json.loads(entry.read_text()), "text": ""}))  # as cached before blanks were rejected
    again = answer(llm, "How many vacation days?", chunks)
    assert len(client.calls) == 2 and not again["cached"]


def test_questions_run_in_parallel_keep_their_order_and_stop_on_a_fatal_error():
    import threading
    import time
    from eval.score import in_parallel
    both_running = threading.Barrier(2, timeout=5)  # passes only if two items really run at once

    def slow_first(n):
        both_running.wait()
        time.sleep(0.05 if n == 0 else 0)
        return n
    assert in_parallel(slow_first, [0, 1], workers=2) == [0, 1]

    started = []

    def bad_key(n):
        started.append(n)
        raise PermissionError("bad key")
    with pytest.raises(PermissionError):
        in_parallel(bad_key, list(range(50)), workers=1)
    assert started == [0]  # nothing else was sent


def test_threads_share_one_model_client(tmp_path, monkeypatch):
    import time
    from concurrent.futures import ThreadPoolExecutor

    import anthropic
    made = []

    def make_client(**kwargs):
        time.sleep(0.02)  # long enough for a second thread to arrive before the first finishes
        made.append(FakeClient("ok"))
        return made[-1]
    monkeypatch.setattr(anthropic, "Anthropic", make_client)
    monkeypatch.setenv("GENERATOR_MODEL", "test-generator")
    monkeypatch.setenv("JUDGE_MODEL", "test-judge")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("JUDGE_OPENAI_BASE_URL", raising=False)
    llm = LLM(cache_dir=tmp_path)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda n: llm.complete("test-generator", "s", f"prompt {n}", "low", 10), range(4)))
    assert len(made) == 1 and len(made[0].calls) == 4
