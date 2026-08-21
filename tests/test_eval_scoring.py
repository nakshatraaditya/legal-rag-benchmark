"""The eval scorer decides every published number, so it gets its own tests."""
from __future__ import annotations

import pytest

from eval.run_eval import answer_is_correct, retrieval_rank


def hit(text):
    return {"document": text, "text": text}


def test_rank_is_one_based():
    hits = [hit("irrelevant"), hit("the annual rent is 36,000")]
    assert retrieval_rank(hits, "annual rent", k=5) == 2


def test_rank_zero_when_absent():
    assert retrieval_rank([hit("nothing here")], "annual rent", k=5) == 0


def test_rank_none_without_gold_label():
    """Negative questions carry no gold string and must not count as misses."""
    assert retrieval_rank([hit("anything")], None, k=5) is None


def test_rank_respects_k():
    hits = [hit("filler"), hit("filler"), hit("annual rent")]
    assert retrieval_rank(hits, "annual rent", k=2) == 0


def test_rank_is_case_insensitive():
    assert retrieval_rank([hit("The Annual Rent")], "annual rent", k=5) == 1


def test_rank_ignores_pdf_line_wrapping():
    """PDF extraction wraps mid-phrase; a gold label must still match."""
    wrapped = hit("The Liability Cap for Module A\n(the Cloud Hosting Module) shall be 500,000.")
    assert retrieval_rank([wrapped], "Cloud Hosting Module) shall be", k=5) == 1


@pytest.mark.parametrize(
    "answer,expected",
    [
        ("The annual rent is 36,000.", True),
        ("It is thirty-six thousand.", False),
    ],
)
def test_extractive_scoring(answer, expected):
    question = {"type": "extractive", "answer_any": ["36,000"]}
    assert answer_is_correct(answer, question) is expected


@pytest.mark.parametrize(
    "answer,expected",
    [
        ("That is not specified in the documents.", True),
        ("The documents do not contain that information.", True),
        ("The cap is 500,000.", False),
    ],
)
def test_negative_scoring_requires_a_decline(answer, expected):
    assert answer_is_correct(answer, {"type": "negative"}) is expected
