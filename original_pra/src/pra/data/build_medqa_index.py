import argparse
import json
import os

import faiss
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel

BATCH_SIZE = 32


def main():
    parser = argparse.ArgumentParser(description="Build a MedCPT index of questions and choices.")
    parser.add_argument("--input", default="data/medqa_4/train.jsonl")
    parser.add_argument("--output-dir", default=os.environ.get("PRA_RETRIEVER_INDEX"))
    parser.add_argument("--source", default="textbooks")
    parser.add_argument("--source-path", help="Source path recorded in index metadata")
    parser.add_argument("--max-rows", type=int)
    parser.add_argument("--model", default="ncbi/MedCPT-Article-Encoder")
    args = parser.parse_args()
    if not args.output_dir:
        parser.error("set --output-dir or PRA_RETRIEVER_INDEX")
    if args.input == "data/medqa_4/train.jsonl":
        args.max_rows = 1000 if args.max_rows is None else args.max_rows
    if args.source_path is None:
        args.source_path = os.path.relpath(args.input, "data")

    texts = []

    with open(args.input, "r") as f:
        for i, line in enumerate(f):
            if args.max_rows is not None and i >= args.max_rows:
                break

            item = json.loads(line)

            question = item["question"]
            options = item.get("options", {})

            option_text = "\n".join(
                f"{key}: {value}" for key, value in options.items()
            )

            text = question
            if option_text:
                text += "\n" + option_text

            texts.append({
                "text": text,
                "source": f"{args.source_path}:{i}",
                **({"question_id": item["id"]} if "id" in item else {}),
            })

    if not texts:
        raise ValueError(f"No documents in {args.input}")
    print("Documents:", len(texts))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModel.from_pretrained(args.model)
    model.to(device)
    model.eval()

    embeddings = []

    for start in range(0, len(texts), BATCH_SIZE):
        batch_texts = [x["text"] for x in texts[start:start+BATCH_SIZE]]

        inputs = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )

        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs)
            batch_embeddings = outputs.last_hidden_state[:, 0, :]

        embeddings.append(
            batch_embeddings.cpu().numpy().astype("float32")
        )

        if start % (BATCH_SIZE * 10) == 0:
            print(
                f"Embedded {min(start+BATCH_SIZE, len(texts))}/{len(texts)}"
            )

    embeddings = np.concatenate(embeddings, axis=0)

    print("Embedding shape:", embeddings.shape)

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    os.makedirs(args.output_dir, exist_ok=True)

    index_path = os.path.join(args.output_dir, f"{args.source}.index")
    texts_path = os.path.join(args.output_dir, f"{args.source}_texts.json")

    faiss.write_index(index, index_path)

    with open(texts_path, "w") as f:
        json.dump(texts, f)

    print("Wrote:", index_path)
    print("Wrote:", texts_path)
    print("Index size:", index.ntotal)


if __name__ == "__main__":
    main()
