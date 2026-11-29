import json
from datasets import load_dataset, Dataset
from pathlib import Path
import argparse

REPO_ROOT = Path(__file__).resolve().parents[4]
SAVE_DIR = REPO_ROOT / "original_pra" / "data" / "jamacc"
OPTION_KEYS = {"opa": "A", "opb": "B", "opc": "C", "opd": "D", "ope": "E"}

def _load_jama(save_dir: Path):
    jama_val, jama_test = load_dataset("JesseLiu/Jama_challenge", split=["validation", "test"])

    print("\njama_val:\n", json.dumps(jama_val[0], indent=2))
    print("\njama_test:\n", json.dumps(jama_test[0], indent=2))
    
    jama_val.to_json(save_dir / "jamacc_val_4.jsonl", force_ascii=False)
    jama_test.to_json(save_dir / "jamacc_test_4.jsonl", force_ascii=False)
    
def _convert_row(row: dict) -> dict:
    options = {letter: row[key] for key, letter in OPTION_KEYS.items() if row.get(key)}
    return {
        "question": row["question"],
        "answer": row["answer"],
        "options": options,
        "meta_info": "jama",
        "answer_idx": row["answer_idx"],
        "explanation": row.get("explanation", ""),
    }

def _reformat(in_path: Path, out_path: Path) -> None:
    n = 0
    with in_path.open(encoding="utf-8") as fin, out_path.open("w", encoding="utf-8") as fout:
        for line_no, line in enumerate(fin, start=1):
            line = line.strip()
            if not line:                      # skip blank lines (your file ends with one)
                continue
            row = json.loads(line)            # one JSON object per line
            new_row = _convert_row(row)
            if new_row["options"].get(new_row["answer_idx"]) != new_row["answer"]:
                print(f"warning: line {line_no}: answer_idx doesn't match answer text")
            fout.write(json.dumps(new_row, ensure_ascii=False) + "\n")
            n += 1
    print(f"wrote {n} rows to {out_path}")
    
def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--save_dir", required=False, type=Path, default=SAVE_DIR)
    p.add_argument("--download", action="store_true")
    p.add_argument("--in_path", type=Path, required=True)
    p.add_argument("--out_path", type=Path, required=True)
    return p.parse_args(argv)

def main_cli() -> None:
    args = parse_args()
    if args.download:
        _load_jama(save_dir=args.save_dir)
    _reformat(in_path=args.in_path, out_path=args.out_path)

if __name__ == "__main__":
    main_cli()
