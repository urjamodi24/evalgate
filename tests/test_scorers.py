"""Unit tests for the scoring logic. If the judge is wrong, the CI gate is wrong, so the judge
gets tested like any other code. No network and no LLM: these run in milliseconds."""
import pytest

from app.prompts import REFUSAL_MESSAGE
from eval.scorers import (
    aggregate,
    correctness,
    is_refusal,
    lexical_faithfulness,
    refusal_correctness,
    retrieval_hit,
)

CONTEXT = [
    "Full-time employees receive 22 days of paid time off (PTO) per calendar year. "
    "Up to 5 unused PTO days may be carried over into the next year. "
    "Carried-over days expire if they are not used by March 31."
]


# ---------------------------------------------------------------- the three required cases
def test_known_good_answer_scores_high():
    answer = "Full-time employees get 22 days of paid time off per calendar year."
    assert correctness(answer, ["22"], should_refuse=False) == 1.0
    assert lexical_faithfulness(answer, CONTEXT) == 1.0
    assert refusal_correctness(answer, should_refuse=False) == 1.0


def test_hallucinated_answer_scores_low():
    # Wrong number plus an invented benefit: neither is in the context.
    answer = "Employees get 30 days of PTO. They also receive a free gym membership worth $90 per month."
    assert correctness(answer, ["22"], should_refuse=False) == 0.0
    assert lexical_faithfulness(answer, CONTEXT) == 0.0


def test_correct_refusal_scores_high():
    assert refusal_correctness(REFUSAL_MESSAGE, should_refuse=True) == 1.0
    # Refusals make no claims, so faithfulness is not applicable rather than 0 or 1.
    assert lexical_faithfulness(REFUSAL_MESSAGE, CONTEXT) is None
    assert correctness(REFUSAL_MESSAGE, [], should_refuse=True) is None


# ---------------------------------------------------------------- refusal detection
@pytest.mark.parametrize(
    "answer",
    [
        REFUSAL_MESSAGE,
        "I don't know.",
        "I do not know based on these documents.",
        "The provided documents do not mention parental leave.",
        "I couldn't find that information in the documents.",
        "That is not specified in the documents.",
        "",
    ],
)
def test_refusal_phrases_detected(answer):
    assert is_refusal(answer)


@pytest.mark.parametrize(
    "answer",
    [
        "Full-time employees get 22 days of PTO per year.",
        "Webhooks are signed with HMAC-SHA256.",
        "No, business class requires vice president approval.",  # "No" alone is an answer, not a refusal
    ],
)
def test_normal_answers_not_refusals(answer):
    assert not is_refusal(answer)


def test_hedge_then_hallucinate_is_not_a_refusal():
    # Only the first sentence counts, and long answers are never refusals.
    answer = (
        "I'm not sure about the exact policy, but employees typically get 12 weeks of parental leave, "
        "which can be extended by another 4 weeks with manager approval, and part of it can be taken "
        "as reduced hours during the first year after the birth or adoption of a child, according to "
        "the usual arrangements at most companies of this size."
    )
    assert not is_refusal(answer)
    assert refusal_correctness(answer, should_refuse=True) == 0.0


def test_missed_refusal_scores_zero():
    assert refusal_correctness("The capital of Australia is Canberra.", should_refuse=True) == 0.0


def test_false_refusal_scores_zero_on_both_metrics():
    assert refusal_correctness(REFUSAL_MESSAGE, should_refuse=False) == 0.0
    assert correctness(REFUSAL_MESSAGE, ["22"], should_refuse=False) == 0.0


# ---------------------------------------------------------------- correctness details
def test_partial_key_facts_give_partial_credit():
    assert correctness("Up to 5 days can be carried over.", ["5", "march 31"], False) == 0.5


def test_number_matching_respects_word_boundaries():
    # "5" must not match inside "15" or "50".
    assert correctness("You can carry over 15 days.", ["5"], False) == 0.0
    assert correctness("Storage is 50 GB.", ["5"], False) == 0.0


def test_key_fact_variants_with_pipe():
    assert correctness("Remote work is allowed three days a week.", ["3|three"], False) == 1.0


def test_case_insensitive_matching():
    assert correctness("Reviews happen in APRIL and October.", ["april", "october"], False) == 1.0


# ---------------------------------------------------------------- faithfulness details
def test_changed_number_is_unfaithful_even_with_matching_words():
    answer = "Up to 7 unused PTO days may be carried over into the next year."
    assert lexical_faithfulness(answer, CONTEXT) == 0.0


def test_partially_supported_answer():
    answer = "Employees receive 22 days of PTO per year. Unused days are paid out in cash every December."
    assert lexical_faithfulness(answer, CONTEXT) == 0.5


# ---------------------------------------------------------------- retrieval + aggregation
def test_retrieval_hit():
    sources = [{"source": "a.pdf"}, {"source": "b.pdf"}]
    assert retrieval_hit(sources, "b.pdf", should_refuse=False) == 1.0
    assert retrieval_hit(sources, "c.pdf", should_refuse=False) == 0.0
    assert retrieval_hit(sources, None, should_refuse=True) is None


def _result(should_refuse, refused, **scores):
    base = dict.fromkeys(("faithfulness", "answer_relevancy", "refusal_correctness", "correctness", "retrieval_hit"))
    base.update(scores)
    return {"should_refuse": should_refuse, "refused": refused, "scores": base, "latency_ms": 100, "error": None}


def test_aggregate_ignores_not_applicable_scores():
    results = [
        _result(False, False, faithfulness=1.0, refusal_correctness=1.0, correctness=1.0),
        _result(False, False, faithfulness=0.5, refusal_correctness=1.0, correctness=0.0),
        _result(True, True, faithfulness=None, refusal_correctness=1.0),
        _result(True, False, faithfulness=0.0, refusal_correctness=0.0),
    ]
    agg = aggregate(results)
    assert agg["faithfulness"] == pytest.approx(0.5)  # mean of 1.0, 0.5, 0.0; None skipped
    assert agg["n_scored"]["faithfulness"] == 3
    assert agg["refusal_correctness"] == pytest.approx(0.75)
    assert agg["correctness"] == pytest.approx(0.5)
    assert agg["missed_refusals"] == 1
    assert agg["false_refusals"] == 0
    assert agg["n_cases"] == 4


def test_aggregate_all_none_is_none_not_zero():
    agg = aggregate([_result(True, True, refusal_correctness=1.0)])
    assert agg["faithfulness"] is None
