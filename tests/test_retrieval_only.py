"""Retrieval-only runs back the published CUAD table, so check them against it."""
from __future__ import annotations

import json
import sys

import pytest

from eval import compare_backends
from eval.run_eval import EVAL_DIR, summarise_retrieval
from eval.stats import mcnemar_exact


def row(qid, rank):
    return {"id": qid, "type": "extractive", "question": qid, "rank": rank, "hit": rank != 0}


def load(label):
    return json.loads((EVAL_DIR / f"results_{label}.json").read_text())


def test_summary_counts_hits_and_mrr():
    summary = summarise_retrieval([row("a", 1), row("b", 2), row("c", 0), row("d", 0)], "flat", 7)
    assert summary["hit_rate"] == 0.5
    assert summary["mrr"] == pytest.approx(0.375)
    assert summary["retrieval_only"] is True


@pytest.mark.parametrize("label,hits", [("flat_cuad", 83), ("langchain_cuad", 83), ("hybrid_cuad", 70)])
def test_saved_cuad_results_are_consistent(label, hits):
    data = load(label)
    assert (sum(r["hit"] for r in data["rows"]), data["n"]) == (hits, 262)
    fresh = summarise_retrieval(data["rows"], data["backend"], data["top_k"])
    assert fresh.keys() == data.keys()
    # Approximate: sum() of floats differs in the last digit before Python 3.12.
    for key in ("hit_rate", "mrr", "hit_rate_ci", "mrr_ci"):
        assert fresh[key] == pytest.approx(data[key])


def test_published_p_value():
    flat, hybrid = load("flat_cuad"), load("hybrid_cuad")
    assert [r["id"] for r in flat["rows"]] == [r["id"] for r in hybrid["rows"]]
    result = mcnemar_exact([r["hit"] for r in flat["rows"]], [r["hit"] for r in hybrid["rows"]])
    assert round(result["p_value"], 3) == 0.029


def test_compare_accepts_retrieval_only_runs(tmp_path, monkeypatch, capsys):
    for label in ("flat_cuad", "hybrid_cuad"):
        (tmp_path / f"results_{label}.json").write_text(json.dumps(load(label)))
    monkeypatch.setattr(compare_backends, "EVAL_DIR", tmp_path)
    monkeypatch.setattr(sys, "argv", ["compare", "--a", "flat_cuad", "--b", "hybrid_cuad"])
    compare_backends.main()
    assert "Paired test on retrieval hits (262 shared questions)" in capsys.readouterr().out
    assert "p = 0.0294" in (tmp_path / "COMPARISON.md").read_text()
