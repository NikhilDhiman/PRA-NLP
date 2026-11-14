"""Offline preparation and prediction export; never imports model dependencies."""

import argparse
import json
import os
from pathlib import Path

from pra.utils.args import _load_yaml
from pra.utils.scoring import extract_predicted_answer


def prepare(fixture, output, config):
    fixture, output = Path(fixture).resolve(), Path(output).resolve()
    for name in ("textbooks.index", "textbooks_texts.json", "inference_retrieval_result.json"):
        if not (fixture / name).is_file() or not (fixture / name).stat().st_size:
            raise ValueError(f"Missing or empty fixture file: {fixture / name}")
    validation = json.loads((fixture / "inference_retrieval_result.json").read_text())
    if validation.get("source") != "textbooks" or not validation.get("retrieved_text"):
        raise ValueError("Fixture lacks successful textbooks retrieval validation")
    os.environ.update(PRA_SMOKE_FIXTURE=str(fixture), PRA_SMOKE_OUTPUT=str(output))
    cfg = _load_yaml(str(config))
    repo = Path(__file__).resolve().parents[2]
    # Copy exactly the first repository test question; do not rewrite its dataset.
    with (repo / "data/medqa_4/test.jsonl").open() as handle:
        question = json.loads(next(handle))
    output.mkdir(parents=True, exist_ok=False)
    (output / "question.jsonl").write_text(json.dumps(question) + "\n")
    # JSON is also YAML; the real pra-beam config parser reads this saved config.
    (output / "config.yaml").write_text(json.dumps(cfg, indent=2) + "\n")


def export_prediction(output):
    output = Path(output)
    result_dirs = list((output / "beam").glob("*/all_medqa_input_outputs.json"))
    if len(result_dirs) != 1:
        raise ValueError(f"Expected one result file, found {len(result_dirs)}")
    rows = json.loads(result_dirs[0].read_text())
    if len(rows) != 1:
        raise ValueError(f"Expected one prediction, found {len(rows)}")
    row = rows[0]
    prediction = extract_predicted_answer(row["steps"])
    (output / "final_prediction.json").write_text(json.dumps({
        "predicted_answer": prediction,
        "answer_idx": row["q"]["answer_idx"],
        "steps": row["steps"],
        "result_file": str(result_dirs[0]),
        "trace_file": str(result_dirs[0].with_name("fsm_state_trace.jsonl")),
    }, indent=2) + "\n")
    if prediction is None:
        raise ValueError("No parsable final answer; inspect final_prediction.json and trace")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "prediction"))
    parser.add_argument("--output", required=True)
    parser.add_argument("--fixture")
    parser.add_argument("--config")
    args = parser.parse_args()
    if args.action == "prepare":
        if not args.fixture or not args.config:
            parser.error("prepare requires --fixture and --config")
        prepare(args.fixture, args.output, args.config)
    else:
        export_prediction(args.output)
