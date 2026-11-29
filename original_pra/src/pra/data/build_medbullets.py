import json
from datasets import load_dataset, Dataset
from pathlib import Path
import argparse

REPO_ROOT = Path(__file__).resolve().parents[4]
SAVE_DIR = REPO_ROOT / "original_pra" / "data" / "medbullets"

def _strip_E(split):
    for ex in split:
        ex = dict(ex)
        ex["options"] = {k: v for k, v in ex["options"].items() if k != "E"}
        yield ex
        
def _load_medbullets(save_dir: Path):
    op4_test, op5_test = load_dataset("mkieffer/Medbullets", split=["op4_test", "op5_test"])
    
    # remove the "E" option from op4 split
    op4_test = Dataset.from_generator(lambda: _strip_E(op4_test))

    print("\nop4_test:\n", json.dumps(op4_test[0], indent=2))
    print("\nop5_test:\n", json.dumps(op5_test[0], indent=2))
    
    op4_test.to_json(save_dir / "medbullets_op4.jsonl", force_ascii=False)
    op5_test.to_json(save_dir / "medbullets_op5.jsonl", force_ascii=False)

def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--save_dir", required=False, type=Path, default=SAVE_DIR)
    return p.parse_args(argv)

def main_cli() -> None:
    args = parse_args()
    _load_medbullets(save_dir=args.save_dir)

if __name__ == "__main__":
    main_cli()