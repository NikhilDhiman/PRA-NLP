"""CPU-only regression tests for FAISS result IDs."""
import unittest

import faiss
import numpy as np

from pra.utils.retriever import InMemorySources, MedCPTRetriever


class RetrieverIdsTest(unittest.TestCase):
    def test_empty_and_short_indexes_across_all_sources(self):
        sources = ["cpg", "recop", "textbooks", "statpearls"]
        retriever = MedCPTRetriever.__new__(MedCPTRetriever)
        retriever.faiss_indices = {name: faiss.IndexFlatIP(2) for name in sources}
        retriever.in_mem_sources = InMemorySources.__new__(InMemorySources)
        retriever.in_mem_sources.data = {name: [] for name in sources}
        for name in sources[1:]:
            retriever.faiss_indices[name].add(np.array([[1, 0]], dtype="float32"))
            retriever.in_mem_sources.data[name].append({"text": name})
        retriever.batch_encode = lambda queries, **kwargs: np.array([[1, 0]] * len(queries), dtype="float32")
        self.assertEqual(retriever.batch_faiss_retrieve(["query"], sources, topk=5),
                         [["recop", "textbooks", "statpearls"]])
        for name in sources:
            self.assertEqual(len(retriever._search_single_source(name, np.array([[1, 0]], dtype="float32"), 5)[0]),
                             0 if name == "cpg" else 1)

    def test_short_index_does_not_repeat_last_metadata_row(self):
        index = faiss.IndexFlatIP(2)
        index.add(np.array([[1, 0], [0, 1]], dtype="float32"))
        retriever = MedCPTRetriever.__new__(MedCPTRetriever)
        retriever.faiss_indices = {"test": index}
        retriever.in_mem_sources = InMemorySources.__new__(InMemorySources)
        retriever.in_mem_sources.data = {"test": [{"text": "first"}, {"text": "second"}]}
        results = retriever._search_single_source(
            "test", np.array([[1, 0]], dtype="float32"), topk=5
        )
        self.assertEqual([row["text"] for row in results[0]], ["first", "second"])

    def test_non_sentinel_invalid_id_is_an_error(self):
        class InvalidIndex:
            def search(self, *_):
                return np.array([[1.0]]), np.array([[7]])

        retriever = MedCPTRetriever.__new__(MedCPTRetriever)
        retriever.faiss_indices = {"test": InvalidIndex()}
        retriever.in_mem_sources = InMemorySources.__new__(InMemorySources)
        retriever.in_mem_sources.data = {"test": [{"text": "first"}]}
        with self.assertRaisesRegex(ValueError, "Invalid FAISS ID 7"):
            retriever._search_single_source("test", np.array([[1, 0]], dtype="float32"), 1)


if __name__ == "__main__":
    unittest.main()
