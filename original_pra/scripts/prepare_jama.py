"""Convert the pinned JAMA Challenge release into internal PRA splits."""
import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from urllib.request import urlretrieve

REVISION = "9efeae6"
DATASET = "JesseLiu/Jama_challenge"
LETTERS = "ABCD"


def read_rows(raw_dir):
    for split in ("dev", "test"):
        for line_number, line in enumerate((raw_dir / f"{split}.jsonl").read_text().splitlines(), 1):
            row = json.loads(line)
            row_id = f"jama-{split}-{line_number}"
            options = {letter: row[f"op{letter.lower()}"].strip() for letter in LETTERS}
            answer_idx = row["answer_idx"].strip().upper()
            question = row["question"].strip()
            if not question or not all(options.values()) or options.get(answer_idx) != row["answer"].strip():
                raise ValueError(f"Invalid question or answer in {row_id}")
            yield dict(id=row_id, question=question, options=options,
                       answer_idx=answer_idx, answer=options[answer_idx])


def split_rows(rows, seed):
    # Group connected cases with near-identical wording before assigning splits.
    features = []
    for row in rows:
        words = re.findall(r"\w+", row["question"].casefold())
        features.append(set(zip(words, words[1:], words[2:])) or {tuple(words)})
    parents = list(range(len(rows)))

    def root(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    by_shingle = defaultdict(list)
    for i, shingles in enumerate(features):
        overlaps = Counter(j for shingle in shingles for j in by_shingle[shingle])
        for j, shared in overlaps.items():
            if shared / (len(shingles) + len(features[j]) - shared) >= 0.85:
                parents[root(i)] = root(j)
        for shingle in shingles:
            by_shingle[shingle].append(i)

    groups = {}
    for index, row in enumerate(rows):
        groups.setdefault(root(index), []).append(row)
    shuffled = list(groups.values())
    random.Random(seed).shuffle(shuffled)
    splits = {"test": [], "dev": [], "train": []}
    holdout_size = round(len(rows) * 0.1)
    for group in shuffled:
        split = next((name for name in ("test", "dev") if len(splits[name]) < holdout_size), "train")
        splits[split].extend(group)
    return splits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("data/jama_challenge"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    raw = args.output_dir / "raw"
    if args.download:
        raw.mkdir(parents=True, exist_ok=True)
        for filename in ("dev.jsonl", "test.jsonl"):
            urlretrieve(f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/{filename}",
                        raw / filename)
    rows = list(read_rows(raw))
    splits = split_rows(rows, args.seed)
    for split, records in splits.items():
        with (args.output_dir / f"{split}.jsonl").open("w") as out:
            for record in records:
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
    manifest = dict(dataset=DATASET, revision=REVISION, seed=args.seed,
                    word_trigram_jaccard_threshold=0.85,
                    counts={name: len(records) for name, records in splits.items()})
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(manifest)


if __name__ == "__main__":
    main()
