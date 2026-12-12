"""The test set is data that gates releases, so it gets validated like code."""
import json
from pathlib import Path

from eval.run_eval import DEFAULT_CASES, DEFAULT_DOCS, load_cases

SOURCE_DIR = DEFAULT_DOCS / "source"


def test_test_set_shape():
    cases, _ = load_cases(DEFAULT_CASES)
    assert 45 <= len(cases) <= 60
    assert sum(c["should_refuse"] for c in cases) >= 15


def test_every_answerable_case_points_at_an_existing_pdf_and_has_key_facts():
    cases, _ = load_cases(DEFAULT_CASES)
    pdfs = {p.name for p in DEFAULT_DOCS.glob("*.pdf")}
    for c in cases:
        if not c["should_refuse"]:
            assert c["source_document"] in pdfs, c["id"]
            assert c["key_facts"], c["id"]


def test_key_facts_actually_appear_in_the_source_document():
    """Guards against typos in expected answers: every key fact must be findable in its source."""
    cases, _ = load_cases(DEFAULT_CASES)
    for c in cases:
        if c["should_refuse"]:
            continue
        text = (SOURCE_DIR / c["source_document"].replace(".pdf", ".md")).read_text().lower()
        for fact in c["key_facts"]:
            variants = [v.strip() for v in fact.split("|")]
            assert any(v in text for v in variants), f"{c['id']}: {fact!r} not in {c['source_document']}"


def test_load_cases_rejects_inconsistent_refusal_fields(tmp_path: Path):
    bad = {"cases": [{"id": "x", "question": "q?", "expected_answer": "a", "should_refuse": True, "source_document": None}]}
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(bad))
    try:
        load_cases(path)
    except ValueError as exc:
        assert "expected_answer must be null" in str(exc)
    else:
        raise AssertionError("expected ValueError")
