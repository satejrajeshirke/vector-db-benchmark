# Vector DB Benchmark

Benchmarking suite comparing SQLite FTS5 (BM25), dense cosine similarity, and hybrid Reciprocal Rank Fusion (RRF) on Recall@K and p50/p95 query latency.

## Setup

```bash
cd vector-db-benchmark
python -m unittest discover -s tests
```

## Runnable Example

```bash
python -m bench.cli
```
