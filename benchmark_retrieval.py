"""Offline retrieval comparison. Run from the repository root with Python 3.11."""
import argparse
import json
import platform
from time import perf_counter_ns

import numpy as np
from rank_bm25 import BM25Okapi

from app.rag_engine import reciprocal_rank_fusion

# Fictional policies, fixed order and labels. No customer or provider data.
DOCS = {
    "travel": "domestic travel receipts must accompany expense reports within ten days",
    "hotel": "hotel stays require itemized receipts for reimbursement",
    "meal": "meal expense claims require receipts above twenty dollars",
    "remote": "remote work abroad requires tax clearance and manager approval",
    "home": "home office furniture reimbursement requires manager approval",
    "equipment": "company laptops must be returned on the last work day",
    "theft": "report missing laptops immediately to the security desk",
    "incident": "report suspected data leaks immediately to the security desk",
    "access": "temporary database access expires after seven days",
    "renew": "renew database permissions through the access portal with owner approval",
    "vendor": "new supplier onboarding requires tax forms and compliance screening",
    "blocked": "a screening match blocks supplier approval pending compliance review",
    "invoice": "vendor invoices require a purchase order and finance review",
    "pay": "approved invoices are paid within thirty days",
    "leave": "annual leave requests require two weeks notice",
    "carry": "unused annual leave expires in march except five carryover days",
    "sick": "medical leave longer than three days requires a doctor note",
    "training": "mandatory security training must be completed within thirty days",
    "backup": "encrypted database backups are retained for ninety days",
    "restore": "restore requests require the backup identifier and owner approval",
    "privacy": "customer data deletion requests go to the privacy team",
    "retention": "delete customer records after five years unless a legal hold applies",
    "refund": "refund requests must include the original order number",
    "cancel": "cancellation before dispatch triggers a full refund",
}
QUERIES = [
    ("receipts for meals and hotel expenses", "meal hotel"),
    ("who approves home office furniture", "home"),
    ("work from another country", "remote"),
    ("lost company laptop", "theft"),
    ("when must i return company laptops", "equipment"),
    ("security desk reporting for leaks or missing laptops", "incident theft"),
    ("when does temporary database access end", "access"),
    ("extend permissions for database access", "renew"),
    ("supplier screening checks and blocked approvals", "vendor blocked"),
    ("invoice approval and payment deadline", "invoice pay"),
    ("how much vacation can i roll over", "carry"),
    ("doctor note for medical leave", "sick"),
    ("how long are encrypted backups kept", "backup"),
    ("restore a database backup", "restore"),
    ("customer data deletion and retention", "privacy retention"),
    ("refund for cancellation before dispatch", "cancel"),
    ("expense reports for domestic travel", "travel"),
    ("security training deadline", "training"),
]


def build():
    tokens = [s.lower().split() for s in DOCS.values()]
    bm25 = BM25Okapi(tokens)
    vocab = sorted(set().union(*map(set, tokens)))
    counts = np.array([[row.count(w) for w in vocab] for row in tokens])
    idf = 1 + np.log((1 + len(tokens)) / (1 + (counts > 0).sum(axis=0)))
    # A local dense baseline trained only on passage text, never on relevance labels.
    _, _, vt = np.linalg.svd(counts * idf, full_matrices=False)
    basis = vt[:12].T
    vectors = (counts * idf) @ basis
    vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
    ids = list(DOCS)

    def top(scores):
        order = np.argsort(-np.round(scores, 10), kind="stable")[:10]
        return [{"id": ids[i], "content": DOCS[ids[i]]} for i in order]

    def rank(query):
        words = query.lower().split()
        q = (np.array([words.count(w) for w in vocab]) * idf) @ basis
        if np.linalg.norm(q) < 1e-12:
            return {name: [] for name in ("lsa", "bm25", "rrf")}
        dense = top(vectors @ (q / np.linalg.norm(q)))
        lexical = top(bm25.get_scores(words))
        fused = reciprocal_rank_fusion(dense, lexical)
        lookup = {value: key for key, value in DOCS.items()}
        return {name: [lookup[x["content"]] for x in rows[:5]]
                for name, rows in zip(("lsa", "bm25", "rrf"), (dense, lexical, fused))}

    return rank


def score(ids, gold):
    ranks = [i for i, doc in enumerate(ids[:5], 1) if doc in gold]
    return len(set(ids[:5]) & gold) / len(gold), 1 / min(ranks) if ranks else 0.0


def evaluate(repeats=0):
    rank = build()
    results = []
    for query, labels in QUERIES:
        gold = set(labels.split())
        if not gold or not gold <= DOCS.keys():
            raise ValueError(query)
        results.append(dict(query=query, relevant=sorted(gold), top5=rank(query)))
    report = {"passages": len(DOCS), "queries": len(results), "metrics": {}, "rows": results}
    for name in ("lsa", "bm25", "rrf"):
        pairs = [score(row["top5"][name], set(row["relevant"])) for row in results]
        recall, mrr = np.mean(pairs, axis=0)
        report["metrics"][name] = {"recall@5": round(float(recall), 4),
                                   "mrr@5": round(float(mrr), 4)}
    if repeats:
        times = []
        for _ in range(repeats):
            for query, _ in QUERIES:
                start = perf_counter_ns()
                rank(query)
                times.append((perf_counter_ns() - start) / 1e6)
        report["timing"] = dict(scope="warm in-memory ranking of all three methods",
                                samples=len(times), p95_ms=float(np.percentile(times, 95)),
                                platform=platform.platform(), processor=platform.processor(),
                                python=platform.python_version(), numpy=np.__version__)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=0, choices=range(0, 101), metavar="0..100")
    print(json.dumps(evaluate(parser.parse_args().repeats), indent=2))
