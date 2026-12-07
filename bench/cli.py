"""Runnable CLI example for RetrievalBenchmark."""

from __future__ import annotations

from .benchmark import RetrievalBenchmark


def main() -> None:
    docs = [
        ("d1", "FastAPI JWT authentication and rate limiting gateway"),
        ("d2", "LangGraph human in the loop email approval agent"),
        ("d3", "SQLite FTS5 BM25 and dense vector hybrid search"),
        ("d4", "Docker containerization and AWS deployment pipeline"),
    ]
    queries = [
        ("FastAPI JWT auth", {"d1"}),
        ("hybrid vector search BM25", {"d3"}),
    ]
    bench = RetrievalBenchmark()
    bench.index(docs)
    for method in ("bm25", "dense", "hybrid"):
        rep = bench.evaluate(queries, method=method, k=2)
        print(rep)


if __name__ == "__main__":
    main()
