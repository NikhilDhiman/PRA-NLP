"""Export disjoint PRA subsets from the pinned official MedMCQA train artifact."""
import argparse
from collections import Counter
import hashlib
import json
import re
from pathlib import Path
import unicodedata

DATASET = "openlifescienceai/medmcqa"
REVISION = "91c6572c454088bf71b679ad90aa8dffcd0d5868"
TRAIN_FILE = "train-00000-of-00001.parquet"
TRAIN_SHA256 = "b119434ba551517a6ec0ba1f7e0b4c029165ed284a4704f262ce37c791c493c5"
DATA_ROOT = Path("/data/nikhildhiman/PRA/data")
LETTERS = "ABCD"
OPTION_FIELDS = ("opa", "opb", "opc", "opd")
# Preserve the original holdout, which followed the 26 pilot rows in hash order.
HELD_OUT_OFFSET = 26
INLINE_REFERENCE = re.compile(
    r"\b(?:explanation|rationale)\s*:"
    r"|\b(?:correct answer|correct option|answer key|answer is)\s*(?::|=|\(?[a-d]\b)"
    r"|(?:^|\n|[.?]\s+)\s*(?:ans\.?|answer)\s*[:.=]\s*\S",
    re.IGNORECASE,
)


def normalize(question):
    return " ".join(unicodedata.normalize("NFKC", question).casefold().split())


def convert_row(row):
    source_id = row["id"]
    for field in ("id", "question", *OPTION_FIELDS):
        value = row[field]
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"MedMCQA ID {source_id!r}: {field} must be nonempty text")
    index = row["cop"]
    if type(index) is not int or not 0 <= index < len(LETTERS):
        raise ValueError(f"MedMCQA ID {source_id!r}: invalid zero-based cop {index!r}")
    options = {label: row[field] for label, field in zip(LETTERS, OPTION_FIELDS)}
    return {"id": source_id, "question": row["question"], "options": options}, LETTERS[index]


def has_inline_reference(item):
    return any(INLINE_REFERENCE.search(text) for text in (item["question"], *item["options"].values()))


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dev-size", type=int, help="Development rows (default: one tenth of the pool outside held-out)")
    parser.add_argument("--held-out-size", type=int, default=100)
    args = parser.parse_args()
    if args.held_out_size < 1 or (args.dev_size is not None and args.dev_size < 1):
        parser.error("subset sizes must be positive")

    from pyarrow.parquet import ParquetFile

    output = args.data_root / "medmcqa"
    source = output / "raw" / TRAIN_FILE
    with source.open("rb") as stream:
        actual_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual_hash != TRAIN_SHA256:
        raise ValueError(f"Unexpected SHA-256 for pinned train artifact {source}: {actual_hash}")

    rows = []
    source_ids = set()
    label_counts = Counter()
    parquet = ParquetFile(source)
    for batch in parquet.iter_batches(columns=["id", "question", *OPTION_FIELDS, "cop"]):
        for row in batch.to_pylist():
            item, label = convert_row(row)
            if item["id"] in source_ids:
                raise ValueError(f"Duplicate source ID: {item['id']}")
            source_ids.add(item["id"])
            label_counts[label] += 1
            rows.append((item, label, normalize(item["question"])))

    question_counts = Counter(question for _, _, question in rows)
    eligible = []
    excluded = []
    for item, label, question in rows:
        if question_counts[question] > 1:
            excluded.append({"id": item["id"], "reason": "duplicate_normalized_question"})
        else:
            eligible.append((item, label, question))

    # Hash ranking fixes selection independently of input row order and Python RNG.
    def rank(entry):
        source_id = entry[0]["id"]
        return hashlib.sha256(f"{args.seed}:{source_id}".encode()).hexdigest(), source_id

    eligible.sort(key=rank)
    held_out_end = HELD_OUT_OFFSET + args.held_out_size
    if held_out_end > len(eligible):
        raise ValueError(f"Only {len(eligible)} unique questions for the requested holdout")
    held_out = eligible[HELD_OUT_OFFSET:held_out_end]
    if any(has_inline_reference(item) for item, _, _ in held_out):
        raise ValueError("An inline reference was detected in the fixed held-out subset")

    dev_pool = []
    for item, label, question in eligible[:HELD_OUT_OFFSET] + eligible[held_out_end:]:
        if has_inline_reference(item):
            excluded.append({"id": item["id"], "reason": "inline_answer_or_explanation"})
        else:
            dev_pool.append((item, label, question))
    dev_size = args.dev_size if args.dev_size is not None else max(1, len(dev_pool) // 10)
    if dev_size >= len(dev_pool):
        raise ValueError(f"Need at least one index-training row after selecting {dev_size} development rows")
    splits = {"dev": dev_pool[:dev_size], "held_out": held_out, "index_train": dev_pool[dev_size:]}
    overlap = {}
    for name, entries in splits.items():
        for other_name, other_entries in splits.items():
            if name >= other_name:
                continue
            overlap[f"{name}/{other_name}"] = {
                "source_ids": len({q["id"] for q, _, _ in entries} & {q["id"] for q, _, _ in other_entries}),
                "normalized_questions": len({s for _, _, s in entries} & {s for _, _, s in other_entries}),
            }
    if any(count for pair in overlap.values() for count in pair.values()):
        raise ValueError(f"Overlapping subsets: {overlap}")
    references = output / "references"
    references.mkdir(exist_ok=True)
    for name, entries in splits.items():
        write_jsonl(output / f"{name}.jsonl", (item for item, _, _ in entries))
        if name != "index_train":
            write_json(references / f"{name}.json", {item["id"]: label for item, label, _ in entries})
    write_jsonl(output / "exclusions.jsonl", sorted(excluded, key=lambda row: row["id"]))
    write_json(output / "phase1_manifest.json", {
        "dataset": DATASET,
        "revision": REVISION,
        "official_split": "train",
        "source_file": f"raw/{TRAIN_FILE}",
        "source_sha256": actual_hash,
        "source_rows": len(rows),
        "source_label_counts": dict(sorted(label_counts.items())),
        "seed": args.seed,
        "selection": (
            "Sort normalized-unique rows by SHA-256 of UTF-8 '<seed>:<id>', breaking ties by ID. "
            "Reserve held-out beginning at the specified zero-based offset. "
            "Exclude inline reference markers from the remaining pool. Take development rows in rank order "
            "(default: floor of 10% of the remaining pool) and assign the rest to index training."
        ),
        "held_out_offset": HELD_OUT_OFFSET,
        "normalization": "Unicode NFKC, casefold, collapse whitespace",
        "exclusions": {
            "path": "exclusions.jsonl",
            **dict(sorted(Counter(row["reason"] for row in excluded).items())),
        },
        "eligible_unselected": 0,
        "overlap": overlap,
        "splits": {
            name: {
                "size": len(entries),
                "source_ids": [item["id"] for item, _, _ in entries],
                "input_path": f"{name}.jsonl",
                **({"reference_path": f"references/{name}.json"} if name != "index_train" else {}),
            }
            for name, entries in splits.items()
        },
    })


if __name__ == "__main__":
    main()
