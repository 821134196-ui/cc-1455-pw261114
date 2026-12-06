#!/usr/bin/env python3
"""Compare prefix and segment sampling on the same skewed data.

Run from the repository root::

    python3 demo.py
"""
from __future__ import annotations

from trial_engine import (
    Engine,
    PrefixSampler,
    SegmentSampler,
    TrialConfig,
    Row,
    Table,
)


def dense_prefix_table() -> Table:
    """Dense leading pages, sparse matching pages, cold tail."""
    pages = []
    for p in range(10):
        pages.append([Row((p * 40 + i) % 200, "dense") for i in range(40)])
    for p in range(10):
        pages.append([Row(100 + p, "sparse"), Row(500 + p, "sparse")])
    for p in range(18):
        pages.append([Row(600 + p, "tail"), Row(700 + p, "tail")])
    return Table.from_pages(pages)


def main() -> None:
    table = dense_prefix_table()
    lo, hi = 0, 200
    truth = len(Engine(table).full_scan(lo, hi).matches)

    print(f"table: {table.page_count} pages, {table.row_count} rows")
    print(f"query: key in [{lo}, {hi}] -> {truth} matching rows")
    print(f"candidate pages: {len(table.candidate_pages(lo, hi))}\n")

    header = (
        f"{'sampler':8} {'sample':>6} {'est_matches':>12} "
        f"{'index_cost':>11} {'seq_cost':>9} {'plan':>15} "
        f"{'cold_reads':>10} {'verified':>9}"
    )
    print(header)
    print("-" * len(header))
    for name, factory in (("prefix", PrefixSampler), ("segment", SegmentSampler)):
        for sample_size in (2, 4, 6):
            cfg = TrialConfig(
                sample_size=sample_size,
                sampler_factory=factory,
                trial_budget=100,
            )
            result = Engine(table).run_trial(lo, hi, config=cfg)
            print(
                f"{name:8} {sample_size:>6} {result.sample.estimated_matches:>12.1f} "
                f"{result.estimated_index_cost:>11.1f} {result.estimated_seq_cost:>9.1f} "
                f"{result.plan.name:>15} {result.execution_cold_reads:>10} "
                f"{str(result.verified):>9}"
            )
    print(
        "\nprefix sampling only sees the dense leading pages, over-estimates "
        "the match count and falls back to a sequential scan; segment sampling "
        "sees both ends of the candidate range and commits to the index. Both "
        "return the same rows as the full scan."
    )


if __name__ == "__main__":
    main()
