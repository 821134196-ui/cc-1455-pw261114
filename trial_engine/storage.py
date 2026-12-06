"""In-memory table split into pages.

Pages are stored in physical order and need not be globally key-sorted.  This
is what makes the skew fixture meaningful: an index page can hold a mix of
keys, so a key-range predicate matches very different numbers of rows on
different pages, even though it is a contiguous range.  Candidate pages are
therefore found by intersecting each page's ``[min_key, max_key]`` span with
the predicate; full scans read every page regardless.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Iterator, List, Optional, Sequence, Tuple

from .stats import PageRef, Stats


@dataclass(frozen=True)
class Row:
    key: int
    value: str

    def matches(self, lo: int, hi: int) -> bool:
        return lo <= self.key <= hi


class Page:
    """A run of rows stored under one page id."""

    __slots__ = ("page_id", "rows", "min_key", "max_key", "payload")

    def __init__(self, page_id: int, rows: Sequence[Row]) -> None:
        if not rows:
            raise ValueError("pages cannot be empty")
        self.page_id = page_id
        self.rows: Tuple[Row, ...] = tuple(rows)
        keys = [r.key for r in self.rows]
        self.min_key = min(keys)
        self.max_key = max(keys)
        # Rough on-disk footprint: one int key plus a short string per row, with
        # a fixed per-page header.  Only used for reporting, never for decisions.
        self.payload = 16 + sum(8 + len(r.value) for r in self.rows)

    def overlap(self, lo: int, hi: int) -> int:
        """Number of rows whose key falls inside ``[lo, hi]``."""
        return sum(1 for r in self.rows if lo <= r.key <= hi)

    def intersects(self, lo: int, hi: int) -> bool:
        return self.max_key >= lo and self.min_key <= hi

    def __len__(self) -> int:
        return len(self.rows)


class Table:
    """A collection of pages in physical order.

    Two constructors are provided:

    ``Table(rows, page_size)``
        Packs key-sorted rows into equal-size pages.  Useful for dense,
        uniformly filled tables.

    ``Table.from_pages(pages)``
        Takes an explicit list of row lists, preserving order and allowing
        variable page fill.  The skew fixtures use this to make a dense prefix
        hold many more rows per page than the sparse tail, which is what lets
        a prefix sample mis-estimate.
    """

    def __init__(self, rows: Sequence[Row], page_size: int = 8) -> None:
        if page_size <= 0:
            raise ValueError("page_size must be positive")
        self.page_size = page_size
        self.rows = tuple(sorted(rows, key=lambda r: r.key))
        self.pages: List[Page] = []
        for start in range(0, len(self.rows), page_size):
            chunk = self.rows[start : start + page_size]
            self.pages.append(Page(len(self.pages), chunk))

    @classmethod
    def from_pages(cls, pages: Iterable[Sequence[Row]]) -> "Table":
        table = cls.__new__(cls)
        table.page_size = 0  # variable fill
        table.pages = []
        all_rows: List[Row] = []
        for rows in pages:
            page = Page(len(table.pages), rows)
            table.pages.append(page)
            all_rows.extend(rows)
        table.rows = tuple(all_rows)
        return table

    @property
    def page_count(self) -> int:
        return len(self.pages)

    @property
    def row_count(self) -> int:
        return len(self.rows)

    def candidate_pages(self, lo: int, hi: int) -> List[int]:
        """Page ids whose key span intersects ``[lo, hi]``."""
        return [p.page_id for p in self.pages if p.intersects(lo, hi)]

    def read_page(self, page_id: int, stats: Stats) -> Tuple[Page, PageRef]:
        """Decode ``page_id`` for the executor, pinning it on ``stats``.

        The caller owns the returned reference and must ``stats.release`` it.
        """
        page = self.pages[page_id]
        ref = stats.record_read(page_id, payload=page.payload)
        # ``record_read`` increments ``page_reads`` only on a miss; its return
        # value is the pin the caller must release either way.
        return page, ref

    def probe_page(self, page_id: int, stats: Stats) -> Page:
        """Sampler access: counts a touch, no pin.

        Sampler probes do not pin because they release immediately and never
        yield control to cancellable code while holding the page.  They still
        update the resident set, which is the point: the executor later sees
        these pages as warm.
        """
        page = self.pages[page_id]
        stats.record_probe(page_id, payload=page.payload)
        return page

    def key_span(self) -> Tuple[int, int]:
        if not self.pages:
            return (0, -1)
        return (min(p.min_key for p in self.pages), max(p.max_key for p in self.pages))

    def rows_in_range(self, lo: int, hi: int) -> int:
        return sum(p.overlap(lo, hi) for p in self.pages)

    def __iter__(self) -> Iterator[Row]:
        return iter(self.rows)


def build_table(rows: Sequence[Row], page_size: int = 8) -> Table:
    return Table(rows, page_size=page_size)
