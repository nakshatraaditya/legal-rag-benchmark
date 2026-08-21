"""The CUAD builder decides every label, so its guarantees are tested."""
from __future__ import annotations

import pytest

from eval.build_cuad import (
    CATEGORY_QUESTIONS,
    category_of,
    fit_gold_to_chunks,
    gold_fragment,
    normalise,
    short_title,
)


def test_every_category_has_a_natural_question():
    assert len(CATEGORY_QUESTIONS) == 41
    for phrasing in CATEGORY_QUESTIONS.values():
        # CUAD's own text is a labelling instruction, not a question.
        assert "highlight the parts" not in phrasing.lower()
        assert phrasing == phrasing.strip()


def test_category_of_parses_cuad_ids():
    assert category_of("SOMECORP_09_09_1999-EX-10-DISTRIBUTOR__Governing Law_0") == "Governing Law"
    assert category_of("no-category-here") == ""


def test_short_title_strips_filing_noise():
    assert short_title("LIMEENERGYCO_09_09_1999-EX-10-DISTRIBUTOR AGREEMENT") == "Limeenergyco"


def test_gold_fragment_is_bounded():
    span = " ".join(f"word{i}" for i in range(60))
    fragment = gold_fragment(span, words=10)
    assert len(fragment.split()) == 10
    assert fragment.startswith("word0")


def test_normalise_collapses_whitespace():
    assert normalise("The  Liability\nCap") == "the liability cap"


class TestFitGoldToChunks:
    """A label that straddles a chunk boundary silently caps hit-rate for
    every backend, which is indistinguishable from a retrieval failure."""

    def test_keeps_reachable_label_untouched(self):
        chunks = [normalise("the liability cap for module a shall be 500,000")]
        questions = [{"gold_contains": "the liability cap for module a"}]
        kept, shortened, dropped = fit_gold_to_chunks(questions, chunks)
        assert (shortened, dropped) == (0, 0)
        assert kept[0]["gold_contains"] == "the liability cap for module a"

    def test_shortens_label_that_straddles_a_boundary(self):
        chunks = [normalise("alpha beta gamma delta epsilon zeta")]
        questions = [{"gold_contains": "alpha beta gamma delta epsilon zeta eta theta"}]
        kept, shortened, dropped = fit_gold_to_chunks(questions, chunks)
        assert (shortened, dropped) == (1, 0)
        assert kept[0]["gold_contains"] == "alpha beta gamma delta epsilon zeta"
        assert kept[0]["answer_any"] == ["alpha beta gamma delta epsilon zeta"]

    def test_drops_unreachable_label(self):
        chunks = [normalise("completely unrelated contractual text here")]
        questions = [{"gold_contains": "nothing like this appears anywhere at all"}]
        kept, shortened, dropped = fit_gold_to_chunks(questions, chunks)
        assert (kept, shortened, dropped) == ([], 0, 1)

    def test_negatives_pass_through(self):
        questions = [{"gold_contains": None, "type": "negative"}]
        kept, shortened, dropped = fit_gold_to_chunks(questions, [])
        assert kept == questions
        assert (shortened, dropped) == (0, 0)

    @pytest.mark.parametrize("min_words", [5, 8])
    def test_never_emits_a_label_shorter_than_min_words(self, min_words):
        chunks = [normalise("alpha beta")]
        questions = [{"gold_contains": "alpha beta gamma delta epsilon zeta eta"}]
        kept, _, dropped = fit_gold_to_chunks(questions, chunks, min_words=min_words)
        # "alpha beta" is 2 words, below the floor, so the question is dropped
        # rather than kept with a label too generic to be evidence.
        assert kept == []
        assert dropped == 1
