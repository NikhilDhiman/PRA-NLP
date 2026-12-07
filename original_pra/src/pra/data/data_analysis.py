"""Token-length analysis of the JAMA Clinical Challenge and MedMCQA eval sets.

Counts Qwen tokens per question and writes one histogram per dataset plus a
summary CSV of per-dataset statistics.

Example:
    python -m pra.data.data_analysis
    python -m pra.data.data_analysis --include_options --bins 60
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]  # .../original_pra
DATA_DIR = REPO_ROOT / "data"
DEFAULT_OUT_DIR = REPO_ROOT / "results" / "figures"
DEFAULT_TOKENIZER = "Qwen/Qwen3-4B-Instruct-2507"  # policy model in configs/inference

DEFAULT_DATASETS = {
    "jamacc": DATA_DIR / "jamacc" / "jamacc_test_4_medqa_format.jsonl",
    "medmcqa": DATA_DIR / "medmcqa" / "test.jsonl",
}


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_text(row: dict, include_options: bool) -> str:
    """Question stem, optionally followed by 'A. ...' option lines."""
    text = row["question"]
    if include_options and row.get("options"):
        opts = "\n".join(f"{k}. {v}" for k, v in sorted(row["options"].items()))
        text = f"{text}\n{opts}"
    return text


def count_tokens(texts: list[str], tokenizer, batch_size: int = 512) -> np.ndarray:
    counts: list[int] = []
    for i in range(0, len(texts), batch_size):
        enc = tokenizer(texts[i : i + batch_size], add_special_tokens=False)
        counts.extend(len(ids) for ids in enc["input_ids"])
    return np.asarray(counts, dtype=np.int64)


def summarize(counts: np.ndarray) -> dict:
    p50, p90, p95, p99 = np.percentile(counts, [50, 90, 95, 99])
    return {
        "n": int(counts.size),
        "mean": float(counts.mean()),
        "std": float(counts.std()),
        "min": int(counts.min()),
        "p50": float(p50),
        "p90": float(p90),
        "p95": float(p95),
        "p99": float(p99),
        "max": int(counts.max()),
        "total": int(counts.sum()),
    }


def plot_histogram(counts: np.ndarray, name: str, stats: dict, out_path: Path,
                   bins: int, tokenizer_name: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(counts, bins=bins, color="#4C72B0", edgecolor="white", linewidth=0.5)
    ax.axvline(stats["mean"], color="#333333", linestyle="--", linewidth=1,
               label=f"mean = {stats['mean']:.0f}")
    ax.axvline(stats["p50"], color="#333333", linestyle=":", linewidth=1,
               label=f"median = {stats['p50']:.0f}")
    ax.set_title(f"{name}: tokens per question (n = {stats['n']:,})")
    ax.set_xlabel(f"Tokens ({tokenizer_name.split('/')[-1]} tokenizer)")
    ax.set_ylabel("Questions")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"saved {out_path}")


def write_summary(all_stats: dict[str, dict], out_path: Path) -> None:
    fields = ["dataset", *next(iter(all_stats.values())).keys()]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for name, stats in all_stats.items():
            writer.writerow({"dataset": name, **stats})
    print(f"saved {out_path}")


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Token-length histograms for JAMA CC and MedMCQA.")
    p.add_argument("--jamacc_path", type=Path, default=DEFAULT_DATASETS["jamacc"])
    p.add_argument("--medmcqa_path", type=Path, default=DEFAULT_DATASETS["medmcqa"])
    p.add_argument("--tokenizer", default=DEFAULT_TOKENIZER,
                   help="HF tokenizer name or local path.")
    p.add_argument("--out_dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--bins", type=int, default=50)
    p.add_argument("--include_options", action="store_true",
                   help="Count the answer options along with the question stem.")
    return p.parse_args(argv)


def main_cli(argv=None) -> None:
    args = parse_args(argv)

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    suffix = "_with_options" if args.include_options else ""
    datasets = {"JAMA CC": ("jamacc", args.jamacc_path),
                "MedMCQA": ("medmcqa", args.medmcqa_path)}

    all_stats: dict[str, dict] = {}
    for display, (key, path) in datasets.items():
        rows = load_jsonl(path)
        counts = count_tokens([build_text(r, args.include_options) for r in rows], tokenizer)
        stats = summarize(counts)
        all_stats[key] = stats
        print(f"{display}: " + ", ".join(
            f"{k}={v:.1f}" if isinstance(v, float) else f"{k}={v}" for k, v in stats.items()))
        plot_histogram(counts, display, stats,
                       args.out_dir / f"{key}_token_hist{suffix}.png",
                       args.bins, args.tokenizer)

    write_summary(all_stats, args.out_dir / f"token_stats{suffix}.csv")


if __name__ == "__main__":
    main_cli()
