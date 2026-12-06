"""Samplers that estimate index selectivity before committing to a plan.

Both samplers probe candidate pages through the *shared* :class:`Stats` and
:class:`PageBudget` they are handed, so their reads count against the same
allowance as the trial execution that follows.  A sampler never pins a page:
:meth:`Table.probe_page` only records a touch, which means cancellation
mid-sample cannot leave a page reference behind.

The two strategies differ in *which* candidate pages they probe:

``PrefixSampler``
    Probes the first ``sample_size`` candidate pages in page order.  This is
    cheap and cache-friendly but badly biased when the leading pages land in a
    dense key range: it over-estimates the index's selectivity (and under-
    estimates its cost) because it sees mostly matching rows.

``SegmentSampler``
    Splits the candidate span into ``sample_size`` even segments and probes one
    representative page from each.  It pays one seek per segment but its
    estimate is robust to a dense prefix, which is exactly the skew fixture the
    engine is tested against.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import List, Optional, Sequence

from .stats import CancelToken, PageBudget, Stats
from .storage import Page, Table


@dataclass(frozen=True)
class SamplerPlan:
    """A resolved set of pages to probe."""

    page_ids: Sequence[int]
    strategy: str

    def __len__(self) -> int:
        return len(self.page_ids)


@dataclass
class SamplerResult:
    strategy: str
    pages_probed: int
    rows_examined: int
    rows_matched: int
    candidate_pages: int
    total_pages: int
    #: Fraction of sampled rows that matched the predicate.
    selectivity: float
    #: Observed rows per page, used to scale the sample to the whole range.
    rows_per_page: float
    #: Estimated rows across the entire candidate range.
    estimated_matches: float
    #: Cold reads the sampler actually consumed from the shared budget.
    cold_reads: int
    wall_ns: int


class Sampler:
    """Base class; subclasses choose which candidate pages to probe."""

    strategy = "base"

    def __init__(self, sample_size: int) -> None:
        if sample_size <= 0:
            raise ValueError("sample_size must be positive")
        self.sample_size = sample_size

    def plan(self, table: Table, candidate_pages: Sequence[int]) -> SamplerPlan:
        raise NotImplementedError

    def run(
        self,
        table: Table,
        candidate_pages: Sequence[int],
        lo: int,
        hi: int,
        stats: Stats,
        budget: PageBudget,
        cancel: Optional[CancelToken] = None,
    ) -> SamplerResult:
        """Probe the planned pages, charging every cold read to the shared budget."""
        plan = self.plan(table, candidate_pages)
        total_pages = table.page_count
        if not plan.page_ids:
            return SamplerResult(
                strategy=self.strategy,
                pages_probed=0,
                rows_examined=0,
                rows_matched=0,
                candidate_pages=len(candidate_pages),
                total_pages=total_pages,
                selectivity=0.0,
                rows_per_page=0.0,
                estimated_matches=0.0,
                cold_reads=0,
                wall_ns=0,
            )

        start = time.perf_counter_ns()
        examined = matched = probes = cold_reads = 0
        for page_id in plan.page_ids:
            # Boundary cancellation check: sampler holds no pins, so returning
            # here on cancel leaves nothing dangling.
            if cancel is not None and cancel.is_cancelled:
                break
            # Budget applies to the union of cold reads.  A page already
            # warmed by an earlier probe is free, so consult the cache before
            # spending an allowance unit.
            cold = not stats.is_resident(page_id)
            if cold:
                # Out of allowance: stop with what we have.  Partial samples
                # are still usable because selectivity is a ratio.
                if budget.remaining < 1:
                    break
                budget.consume(1)
                cold_reads += 1
            # ``probe_page`` records the read/touch itself through the shared
            # Stats, so the counters above and the executor's stay consistent.
            page: Page = table.probe_page(page_id, stats)
            examined += len(page.rows)
            matched += page.overlap(lo, hi)
            probes += 1
        stats.record_rows(examined=examined, matched=matched)
        wall = time.perf_counter_ns() - start

        selectivity = (matched / examined) if examined else 0.0
        rows_per_page = (examined / probes) if probes else 0.0
        # Scale the observed per-page selectivity to the whole candidate range.
        estimated_matches = selectivity * rows_per_page * len(candidate_pages)
        return SamplerResult(
            strategy=self.strategy,
            pages_probed=probes,
            rows_examined=examined,
            rows_matched=matched,
            candidate_pages=len(candidate_pages),
            total_pages=total_pages,
            selectivity=selectivity,
            rows_per_page=rows_per_page,
            estimated_matches=estimated_matches,
            cold_reads=cold_reads,
            wall_ns=wall,
        )


class PrefixSampler(Sampler):
    strategy = "prefix"

    def plan(self, table: Table, candidate_pages: Sequence[int]) -> SamplerPlan:
        return SamplerPlan(list(candidate_pages[: self.sample_size]), "prefix")


class SegmentSampler(Sampler):
    strategy = "segment"

    def plan(self, table: Table, candidate_pages: Sequence[int]) -> SamplerPlan:
        pages = list(candidate_pages)
        if not pages:
            return SamplerPlan([], "segment")
        k = min(self.sample_size, len(pages))
        if k == 1:
            return SamplerPlan([pages[len(pages) // 2]], "segment")
        chosen: List[int] = []
        n = len(pages)
        for i in range(k):
            start = (i * n) // k
            end = ((i + 1) * n) // k
            mid = start + (end - start) // 2
            chosen.append(pages[mid])
        seen = set()
        unique: List[int] = []
        for p in chosen:
            if p not in seen:
                seen.add(p)
                unique.append(p)
        return SamplerPlan(unique, "segment")


def build_sample_plan(
    sampler: Sampler,
    table: Table,
    candidate_pages: Sequence[int],
) -> SamplerPlan:
    return sampler.plan(table, candidate_pages)
