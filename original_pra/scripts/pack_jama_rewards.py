"""Convert PRA teacher step labels into local SFT data for always-search PRA."""
import argparse
import json
from pathlib import Path


def reward_rows(results):
    for result in results:
        steps = result["model_outputs_steps"][0]["steps"]
        for step in result["steps_list"]:
            label = step["parsed_scores"]
            if label not in (0, 1):
                continue
            index = step["reasoning_step_index"]
            reasoning = "".join(f"Step {n}: {text}\n" for n, text in steps[:index + 1])
            yield {
                "id": f"{result['question_id']}_{index}",
                "question": result["question"],
                "options": result["options"],
                "related_docs": step["related_docs"],
                "reasoning_solution": reasoning,
                "reasoning_label": label,
                "search_label": 1,
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labeled-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    datasets = {}
    for split in ("train", "dev"):
        results = json.loads((args.labeled_dir / f"{split}.json").read_text())
        rows = list(reward_rows(results))
        if not rows:
            raise ValueError(f"No valid teacher labels for {split}")
        datasets[split] = rows
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for split, rows in datasets.items():
        with (args.output_dir / f"{split}.jsonl").open("w") as out:
            for row in rows:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{split}: {len(rows)} labeled steps")


if __name__ == "__main__":
    main()
