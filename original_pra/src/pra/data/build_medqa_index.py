import json
import os

import faiss
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel

INPUT = "data/medqa_4/train.jsonl"
OUTPUT_DIR = os.environ["PRA_RETRIEVER_INDEX"]

MAX_ROWS = 1000
BATCH_SIZE = 32
MODEL_NAME = "ncbi/MedCPT-Article-Encoder"

texts = []

with open(INPUT, "r") as f:
    for i, line in enumerate(f):
        if i >= MAX_ROWS:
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
            "source": f"medqa_4/train.jsonl:{i}"
        })

print("Documents:", len(texts))

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", device)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModel.from_pretrained(MODEL_NAME)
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

os.makedirs(OUTPUT_DIR, exist_ok=True)

index_path = os.path.join(OUTPUT_DIR, "textbooks.index")
texts_path = os.path.join(OUTPUT_DIR, "textbooks_texts.json")

faiss.write_index(index, index_path)

with open(texts_path, "w") as f:
    json.dump(texts, f)

print("Wrote:", index_path)
print("Wrote:", texts_path)
print("Index size:", index.ntotal)
