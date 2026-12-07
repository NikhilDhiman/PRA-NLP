"""Select length-stratified subsets of the JAMA CC and MedMCQA eval sets.

Question stems are tokenized with the Qwen tokenizer, the token-length range is
split into bins, and an equal number of questions is drawn from each bin so the
subset covers short and long questions evenly instead of mirroring the original
(skewed) length distribution. Bins with too few questions contribute all they
have and their unused quota is spread over the remaining bins.

Outputs, per dataset, written next to the source file:
    <stem>_subset<N>.jsonl          rows copied unchanged (usable as input_jsonl_path)
    <stem>_subset<N>_manifest.csv   source_index, token_count, bin for each row
and a histogram of the subset's lengths in --fig_dir.

Example:
    python -m pra.data.select_subset
    python -m pra.data.select_subset --datasets medmcqa --n 300 --bins 30 --spacing log
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from pra.data.data_analysis import (
    DEFAULT_DATASETS,
    DEFAULT_OUT_DIR,
    DEFAULT_TOKENIZER,
    build_text,
    count_tokens,
    load_jsonl,
    plot_histogram,
    summarize,
)

# MedMCQA lengths are heavily right-skewed (median 14, max 173 tokens), so
# equal-width bins would leave almost every question in the first bin or two.
DEFAULT_SPACING = {"jamacc": "linear", "medmcqa": "log"}
DISPLAY_NAMES = {"jamacc": "JAMA CC", "medmcqa": "MedMCQA"}


def make_bin_edges(counts: np.ndarray, n_bins: int, spacing: str) -> np.ndarray:
    lo, hi = float(counts.min()), float(counts.max())
    if spacing == "log":
        edges = np.geomspace(max(lo, 1.0), hi, n_bins + 1)
    elif spacing == "linear":
        edges = np.linspace(lo, hi, n_bins + 1)
    else:
        raise ValueError(f"unknown spacing: {spacing!r}")
    edges[0], edges[-1] = lo, hi  # make sure min and max fall inside the bins
    return edges


def assign_bins(counts: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Bin index per question; the last bin is closed on the right."""
    return np.clip(np.digitize(counts, edges[1:-1], right=False), 0, len(edges) - 2)


def allocate_quotas(bin_sizes: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Split n draws as evenly as possible across bins, capped by each bin's size."""
    if n > bin_sizes.sum():
        raise ValueError(f"requested {n} questions but only {bin_sizes.sum()} available")
    quotas = np.zeros_like(bin_sizes)
    remaining = n
    while remaining > 0:
        open_bins = np.flatnonzero(quotas < bin_sizes)
        share = remaining // len(open_bins)
        if share == 0:
            # Fewer leftover draws than open bins: hand them out one each at random.
            for b in rng.choice(open_bins, size=remaining, replace=False):
                quotas[b] += 1
            break
        for b in open_bins:
            take = min(share, bin_sizes[b] - quotas[b])
            quotas[b] += take
            remaining -= take
    return quotas


def select_indices(bins: np.ndarray, n_bins: int, n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    members = [np.flatnonzero(bins == b) for b in range(n_bins)]
    quotas = allocate_quotas(np.array([len(m) for m in members]), n, rng)
    picked = [rng.choice(m, size=q, replace=False) for m, q in zip(members, quotas) if q]
    return np.sort(np.concatenate(picked))


def write_outputs(rows: list[dict], idx: np.ndarray, counts: np.ndarray,
                  bins: np.ndarray, out_jsonl: Path) -> None:
    with out_jsonl.open("w", encoding="utf-8") as f:
        for i in idx:
            f.write(json.dumps(rows[i], ensure_ascii=False) + "\n")
    manifest = out_jsonl.with_name(out_jsonl.stem + "_manifest.csv")
    with manifest.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["source_index", "token_count", "bin"])
        for i in idx:
            writer.writerow([int(i), int(counts[i]), int(bins[i])])
    print(f"saved {out_jsonl}\nsaved {manifest}")


def print_bin_table(edges: np.ndarray, bins: np.ndarray, idx: np.ndarray) -> None:
    print(f"  {'bin':>3}  {'tokens':>15}  {'available':>9}  {'selected':>8}")
    for b in range(len(edges) - 1):
        avail = int((bins == b).sum())
        chosen = int((bins[idx] == b).sum())
        print(f"  {b:>3}  {edges[b]:>7.1f}-{edges[b + 1]:<7.1f}  {avail:>9}  {chosen:>8}")


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Length-stratified subsets of JAMA CC and MedMCQA.")
    p.add_argument("--datasets", nargs="+", choices=list(DEFAULT_DATASETS),
                   default=list(DEFAULT_DATASETS))
    p.add_argument("--jamacc_path", type=Path, default=DEFAULT_DATASETS["jamacc"])
    p.add_argument("--medmcqa_path", type=Path, default=DEFAULT_DATASETS["medmcqa"])
    p.add_argument("--n", type=int, default=200, help="Questions per subset.")
    p.add_argument("--bins", type=int, default=20)
    p.add_argument("--spacing", choices=["auto", "linear", "log"], default="auto",
                   help="Bin spacing; auto = linear for JAMA CC, log for MedMCQA.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tokenizer", default=DEFAULT_TOKENIZER,
                   help="HF tokenizer name or local path.")
    p.add_argument("--fig_dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--no_plot", action="store_true", help="Skip the subset histograms.")
    return p.parse_args(argv)


def main_cli(argv=None) -> None:
    args = parse_args(argv)

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    paths = {"jamacc": args.jamacc_path, "medmcqa": args.medmcqa_path}

    for key in args.datasets:
        path = paths[key]
        spacing = DEFAULT_SPACING[key] if args.spacing == "auto" else args.spacing
        rows = load_jsonl(path)
        counts = count_tokens([build_text(r, include_options=False) for r in rows], tokenizer)
        edges = make_bin_edges(counts, args.bins, spacing)
        bins = assign_bins(counts, edges)
        idx = select_indices(bins, args.bins, args.n, args.seed)

        print(f"\n{DISPLAY_NAMES[key]}: {len(idx)} of {len(rows)} questions, "
              f"{args.bins} {spacing} bins, seed {args.seed}")
        print_bin_table(edges, bins, idx)

        out_jsonl = path.with_name(f"{path.stem}_subset{args.n}.jsonl")
        write_outputs(rows, idx, counts, bins, out_jsonl)

        if not args.no_plot:
            sub = counts[idx]
            plot_histogram(sub, f"{DISPLAY_NAMES[key]} subset", summarize(sub),
                           args.fig_dir / f"{key}_subset{args.n}_token_hist.png",
                           edges, args.tokenizer)


if __name__ == "__main__":
    main_cli()
