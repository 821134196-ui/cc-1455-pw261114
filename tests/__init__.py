"""Fixtures shared by the test suite."""
from __future__ import annotations

from typing import List

from trial_engine import Row, Table

# A dense prefix, a sparse middle and a cold tail.  Query ``[0, 200]`` selects
# only the first ten pages (all rows match) and half of the sparse middle
# pages.  A prefix sample sees only dense pages and concludes the index will
# read ~2x the true number of matching rows; a segment sample lands on both
# dense and sparse pages and estimates it accurately.  This is the canonical
# "dense key range fools the sampler" case.
DENSE_ROWS_PER_PAGE = 40
DENSE_PAGES = 10
SPARSE_PAGES = 10
TAIL_PAGES = 18


def dense_prefix_table() -> Table:
    pages: List[List[Row]] = []
    # Ten dense pages.  Keys wrap modulo 200 so every row matches [0, 200].
    for p in range(DENSE_PAGES):
        pages.append(
            [Row((p * 40 + i) % 200, "dense") for i in range(DENSE_ROWS_PER_PAGE)]
        )
    # Ten sparse candidate pages: one matching row, one far-away row.
    for p in range(SPARSE_PAGES):
        pages.append([Row(100 + p, "sparse"), Row(500 + p, "sparse")])
    # Tail pages wholly outside the predicate.
    for p in range(TAIL_PAGES):
        pages.append([Row(600 + p, "tail"), Row(700 + p, "tail")])
    return Table.from_pages(pages)


def uniform_table(pages: int = 20, rows_per_page: int = 4) -> Table:
    """A uniform table where every page holds keys in ``[0, rows_per_page)``.

    Query ``[0, rows_per_page - 1]`` matches every row, so the safest plan is a
    sequential scan and every page matches.
    """
    return Table.from_pages(
        [
            [Row(i * rows_per_page + j, f"u{j}") for j in range(rows_per_page)]
            for i in range(pages)
        ]
    )


def skewed_keys_table(pages: int = 40) -> Table:
    """Many pages, small key span, ideal case for an index scan."""
    return Table.from_pages(
        [
            [Row(i * 3 + j, f"v{j}") for j in range(3)]
            for i in range(pages)
        ]
    )
