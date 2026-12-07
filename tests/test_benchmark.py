import unittest

from bench import RetrievalBenchmark


class TestRetrievalBenchmark(unittest.TestCase):
    def test_bm25_dense_and_hybrid_benchmark(self):
        docs = [
            ("d1", "Python FastAPI JWT authentication"),
            ("d2", "LangChain RAG ChromaDB embeddings"),
            ("d3", "Docker AWS deployment"),
        ]
        queries = [("FastAPI JWT", {"d1"}), ("ChromaDB RAG", {"d2"})]
        bench = RetrievalBenchmark()
        bench.index(docs)

        for method in ("bm25", "dense", "hybrid"):
            rep = bench.evaluate(queries, method=method, k=1)
            self.assertEqual(rep.recall_at_k, 1.0)
            self.assertGreaterEqual(rep.p50_ms, 0.0)


if __name__ == "__main__":
    unittest.main()
