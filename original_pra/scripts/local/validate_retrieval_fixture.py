"""Validate the MedQA retrieval fixture and exercise pra-beam's retriever."""

import argparse
import json
import os

import faiss
import numpy as np

from pra.utils.retriever import batch_retrieve, get_retriever


FIXTURE_LABEL = "MedQA training-question fixture"
QUERY = "Which hormone lowers blood glucose?"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--index-path", required=True)
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def main():
    args = parse_args()
    index_file = os.path.join(args.index_path, "textbooks.index")
    metadata_file = os.path.join(args.index_path, "textbooks_texts.json")

    if not os.path.isfile(index_file):
        raise FileNotFoundError(index_file)
    if not os.path.isfile(metadata_file):
        raise FileNotFoundError(metadata_file)

    index = faiss.read_index(index_file)
    with open(metadata_file) as handle:
        metadata = json.load(handle)

    assert index.d == 768, f"expected dimension 768, got {index.d}"
    assert index.metric_type == faiss.METRIC_INNER_PRODUCT, (
        f"expected inner-product metric ({faiss.METRIC_INNER_PRODUCT}), "
        f"got {index.metric_type}"
    )
    assert index.ntotal >= 5, f"expected at least 5 vectors, got {index.ntotal}"
    assert len(metadata) == index.ntotal, (
        f"metadata/vector mismatch: {len(metadata)} != {index.ntotal}"
    )

    sample_vector = np.asarray([index.reconstruct(0)], dtype="float32")
    _, sampled_ids = index.search(sample_vector, 5)
    sampled_ids = [int(value) for value in sampled_ids[0]]
    for vector_id in sampled_ids:
        assert 0 <= vector_id < index.ntotal, (
            f"returned ID {vector_id} outside [0, {index.ntotal})"
        )
        row = metadata[vector_id]
        assert isinstance(row, dict), f"metadata[{vector_id}] is not an object"
        assert isinstance(row.get("text"), str) and row["text"].strip(), (
            f"metadata[{vector_id}] has empty text"
        )

    print(
        "STRUCTURAL_VALIDATION "
        + json.dumps(
            {
                "fixture_label": FIXTURE_LABEL,
                "dimension": index.d,
                "metric": "inner_product",
                "vectors": index.ntotal,
                "metadata_entries": len(metadata),
                "sampled_ids": sampled_ids,
            },
            sort_keys=True,
        )
    )

    get_retriever(
        device=args.device,
        rerank_devices=[args.device],
        index_path=args.index_path,
        sources=["textbooks"],
    )
    retrieved = batch_retrieve(
        queries=[QUERY],
        allowed_sources=["textbooks"],
        topk=5,
        rerank_topk=2,
        device=args.device,
        rerank_workers=1,
        use_reranker=True,
        show_progress=True,
    )[0]

    assert retrieved, "inference retriever returned no text"
    assert len(retrieved) == 2, f"expected 2 reranked texts, got {len(retrieved)}"
    assert all(isinstance(text, str) and text.strip() for text in retrieved), (
        "inference retriever returned empty text"
    )

    result = {
        "fixture_label": FIXTURE_LABEL,
        "query": QUERY,
        "source": "textbooks",
        "topk": 5,
        "rerank_topk": 2,
        "retrieved_text": retrieved,
    }
    result_path = os.path.join(args.index_path, "inference_retrieval_result.json")
    with open(result_path, "w") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")

    print("INFERENCE_RETRIEVAL " + json.dumps(result, sort_keys=True))
    print(f"RESULT_PATH {result_path}")


if __name__ == "__main__":
    main()
