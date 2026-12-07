"""Benchmarks SQLite FTS5 (BM25), dense cosine, and hybrid RRF retrieval."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
import re
import sqlite3
import time
from typing import Dict, List, Sequence, Set, Tuple


def _tokenize(text: str) -> Counter[str]:
    return Counter(re.findall(r"[a-z0-9]+", text.lower()))


def _cosine(a: Counter[str], b: Counter[str]) -> float:
    common = set(a.keys()) & set(b.keys())
    if not common:
        return 0.0
    dot = sum(a[k] * b[k] for k in common)
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb) if na and nb else 0.0


@dataclass
class BenchmarkReport:
    method: str
    recall_at_k: float
    p50_ms: float
    p95_ms: float


class RetrievalBenchmark:
    """Indexes documents in SQLite FTS5 and in-memory vector store for benchmarking."""

    def __init__(self) -> None:
        self.conn = sqlite3.connect(":memory:")
        self.conn.execute("CREATE VIRTUAL TABLE docs USING fts5(doc_id, content)")
        self.vectors: Dict[str, Counter[str]] = {}

    def index(self, documents: Sequence[Tuple[str, str]]) -> None:
        self.conn.executemany("INSERT INTO docs(doc_id, content) VALUES (?, ?)", documents)
        for doc_id, text in documents:
            self.vectors[doc_id] = _tokenize(text)

    def search_bm25(self, query: str, k: int = 5) -> List[str]:
        safe_q = " ".join(re.findall(r"[a-z0-9]+", query.lower()))
        if not safe_q:
            return []
        rows = self.conn.execute(
            "SELECT doc_id FROM docs WHERE docs MATCH ? ORDER BY bm25(docs) LIMIT ?",
            (safe_q, k),
        ).fetchall()
        return [r[0] for r in rows]

    def search_dense(self, query: str, k: int = 5) -> List[str]:
        q_vec = _tokenize(query)
        scored = [(doc_id, _cosine(q_vec, vec)) for doc_id, vec in self.vectors.items()]
        scored.sort(key=lambda x: x[1], reverse=True)
        return [doc_id for doc_id, _ in scored[:k]]

    def search_hybrid(self, query: str, k: int = 5, rrf_k: int = 60) -> List[str]:
        bm25_hits = self.search_bm25(query, k=k * 2)
        dense_hits = self.search_dense(query, k=k * 2)
        scores: Dict[str, float] = {}
        for rank, doc_id in enumerate(bm25_hits, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (rrf_k + rank)
        for rank, doc_id in enumerate(dense_hits, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (rrf_k + rank)
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return [doc_id for doc_id, _ in ranked[:k]]

    def evaluate(
        self,
        queries: Sequence[Tuple[str, Set[str]]],
        method: str = "hybrid",
        k: int = 3,
    ) -> BenchmarkReport:
        fn = {"bm25": self.search_bm25, "dense": self.search_dense, "hybrid": self.search_hybrid}[method]
        latencies: List[float] = []
        recalls: List[float] = []

        for q, relevant in queries:
            t0 = time.perf_counter()
            hits = fn(q, k)
            latencies.append((time.perf_counter() - t0) * 1000.0)
            recalls.append(len(set(hits) & relevant) / len(relevant) if relevant else 0.0)

        latencies.sort()
        p50 = latencies[len(latencies) // 2] if latencies else 0.0
        p95 = latencies[min(len(latencies) - 1, int(len(latencies) * 0.95))] if latencies else 0.0
        avg_recall = sum(recalls) / len(recalls) if recalls else 0.0
        return BenchmarkReport(
            method=method,
            recall_at_k=round(avg_recall, 4),
            p50_ms=round(p50, 4),
            p95_ms=round(p95, 4),
        )
