"""Regression checks for ranking logic. No database or provider is contacted."""
from app.rag_engine import reciprocal_rank_fusion, query_hybrid_rag
import pytest


def ranked(ids):
    return [{"id": key, "content": key} for key in ids]


def test_fusion_scores_and_deduplication():
    fused = reciprocal_rank_fusion(ranked("ab"), ranked("bc"))
    assert [row["content"] for row in fused] == list("bac")
    assert fused[0]["score"] == pytest.approx(1 / 62 + 1 / 61)
    assert reciprocal_rank_fusion([], []) == []


def test_blank_query():
    with pytest.raises(ValueError, match="empty"):
        query_hybrid_rag("   ")


def test_fixed_rank_comparison():
    # Each row is (dense order, lexical order, relevant passage).
    cases = [("ab", "bc", "b"), ("xy", "zx", "x"),
             ("pq", "pq", "p"), ("mn", "no", "m")]
    hits = [0, 0, 0]
    for dense, lexical, gold in cases:
        winner = reciprocal_rank_fusion(ranked(dense), ranked(lexical))[0]["content"]
        for i, result in enumerate([dense[0], lexical[0], winner]):
            hits[i] += int(result == gold)
    print("Top-1 hits out of four (dense input, lexical input, RRF):", hits)
    assert hits == [3, 2, 3]


def test_offline_retrieval_benchmark():
    from benchmark_retrieval import DOCS, QUERIES, evaluate, score
    assert score(["a", "b", "c"], {"b", "d"}) == (0.5, 0.5)
    assert score(list("abcdef"), {"f"}) == (0, 0)
    assert score([], {"d"}) == (0, 0)
    assert len(set(DOCS.values())) == len(DOCS)
    assert len({q for q, _ in QUERIES}) == len(QUERIES)
    report = evaluate()
    assert report == evaluate()
    assert report["queries"] == 18 and report["passages"] == 24
    for row in report["rows"]:
        for ids in row["top5"].values():
            assert set(ids) <= DOCS.keys()
            assert len(ids) == len(set(ids)) <= 5
    assert report["metrics"] == {
        "lsa": {"recall@5": 0.8889, "mrr@5": 0.7917},
        "bm25": {"recall@5": 0.8611, "mrr@5": 0.8472},
        "rrf": {"recall@5": 0.9167, "mrr@5": 0.8352},
    }
