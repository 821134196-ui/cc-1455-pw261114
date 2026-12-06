"""Plans, the cancellable executor and the early-terminating trial runner."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence, Tuple

from .sampler import Sampler, SamplerResult, SegmentSampler
from .stats import BudgetExhausted, CancelToken, PageBudget, Stats
from .storage import Table


class Cancelled(Exception):
    """Raised when a run is cancelled.

    The executor raises this only at page boundaries, *after* the current
    page's reference has been released, so catching it always observes
    ``stats.outstanding == 0``.
    """


@dataclass(frozen=True)
class Plan:
    """A way to answer the query.  ``name`` is stable for reporting."""

    name: str
    page_ids: Tuple[int, ...]


@dataclass(frozen=True)
class IndexScan(Plan):
    """Reads only the candidate pages derived from the key range."""

    @staticmethod
    def build(name: str, page_ids: Sequence[int]) -> "IndexScan":
        return IndexScan(name, tuple(page_ids))


@dataclass(frozen=True)
class SequentialScan(Plan):
    """Reads every page in the table."""

    @staticmethod
    def build(name: str, page_ids: Sequence[int]) -> "SequentialScan":
        return SequentialScan(name, tuple(page_ids))


@dataclass
class ExecutionResult:
    plan_name: str
    matches: List[int] = field(default_factory=list)
    pages_read: int = 0
    rows_examined: int = 0
    stop_reason: str = "complete"
    wall_ns: int = 0

    @property
    def complete(self) -> bool:
        return self.stop_reason == "complete"


def _execute_pages(
    plan: Plan,
    table: Table,
    lo: int,
    hi: int,
    stats: Stats,
    budget: Optional[PageBudget],
    cancel: Optional[CancelToken],
    *,
    limit_pages: Optional[int] = None,
) -> ExecutionResult:
    """Run ``plan`` over ``[lo, hi]``, releasing every pin on all exit paths.

    Cancellation is checked *between* pages and after each page is released.
    No page reference is ever held across a point where :class:`Cancelled` can
    be raised, so a cancelled run leaves ``stats.outstanding == 0``.
    """
    matches: List[int] = []
    pages_read = 0
    examined = 0
    stop_reason = "complete"
    start = time.perf_counter_ns()
    pages = list(plan.page_ids)
    if limit_pages is not None:
        pages = pages[:limit_pages]

    for page_id in pages:
        if cancel is not None and cancel.is_cancelled:
            stop_reason = "cancelled"
            raise Cancelled(f"cancelled before page {page_id}")

        cold = not stats.is_resident(page_id)
        if cold and budget is not None:
            try:
                budget.charge(1)
            except BudgetExhausted:
                stop_reason = "budget"
                break
            budget.consume(1)

        page, ref = table.read_page(page_id, stats)
        try:
            rows = page.rows
            examined += len(rows)
            matched = [(r.key, r.value) for r in rows if lo <= r.key <= hi]
            stats.record_rows(examined=len(rows), matched=len(matched))
            pages_read += 1
            for key, _value in matched:
                matches.append(key)
        finally:
            # Release before any cancellation check so a page abandoned by the
            # loop never leaves a dangling reference.
            stats.release(ref)
            if cancel is not None:
                cancel.bump()

        # A budget-exhausted page takes no further action; the pin is already
        # gone and the next iteration simply observes the cap.

    return ExecutionResult(
        plan_name=plan.name,
        matches=matches,
        pages_read=pages_read,
        rows_examined=examined,
        stop_reason=stop_reason,
        wall_ns=time.perf_counter_ns() - start,
    )


def execute(
    plan: Plan,
    table: Table,
    lo: int,
    hi: int,
    stats: Stats,
    budget: Optional[PageBudget] = None,
    cancel: Optional[CancelToken] = None,
    *,
    limit_pages: Optional[int] = None,
) -> ExecutionResult:
    return _execute_pages(
        plan, table, lo, hi, stats, budget, cancel, limit_pages=limit_pages
    )


def full_scan(
    table: Table,
    lo: int,
    hi: int,
    *,
    stats: Optional[Stats] = None,
    cancel: Optional[CancelToken] = None,
) -> ExecutionResult:
    """Ground truth: read every page and return every matching key."""
    stats = stats or Stats()
    plan = SequentialScan.build("full-scan", range(table.page_count))
    try:
        return execute(plan, table, lo, hi, stats, None, cancel)
    finally:
        stats.check_invariants()


@dataclass
class CostModel:
    """Relative costs, in arbitrary but consistent units.

    ``cold_page`` dominates a miss; ``warm_page`` is a cache hit; ``row`` is the
    per-row decode/filter cost; ``seek`` is the extra penalty index pages pay
    for arriving out of order.  Every term is derived from the same trial
    :class:`Stats`, so pages the sampler warmed are priced as hits.
    """

    cold_page: float = 20.0
    warm_page: float = 3.0
    row: float = 1.0
    seek: float = 2.0


def _default_sampler(sample_size: int) -> Sampler:
    return SegmentSampler(sample_size)


@dataclass
class TrialConfig:
    sample_size: int = 4
    #: Cold pages the sampler + trial execution may read before the estimate
    #: must be made from whatever was gathered.
    trial_budget: int = 12
    sampler_factory: Callable[[int], Sampler] = _default_sampler
    cost: CostModel = field(default_factory=CostModel)
    #: The index plan must be at least this many times cheaper than sequential.
    index_margin: float = 1.0
    #: Optional cap on pages the committed plan may read.  ``None`` means the
    #: committed plan runs to completion (required for correctness).
    execution_budget: Optional[int] = None
    #: If the estimator still prefers the index but the trial observed the
    #: index reading more rows than the table holds, distrust the estimate and
    #: fall back to a sequential scan.  Guards dense-prefix mis-estimates.
    distrust_above_rows: float = float("inf")


@dataclass
class TrialResult:
    plan: Plan
    matches: List[int]
    sample: SamplerResult
    estimated_index_cost: float
    estimated_seq_cost: float
    stats: Stats
    execution: ExecutionResult
    #: True when the committed plan returned the same rows as a full scan.
    verified: bool
    #: Candidate pages already in the cache when the plan was committed.
    #: This is the warm set the cost estimate priced as hits.
    warm_at_commit: int = 0
    #: Cold page reads attributed to the committed plan itself.
    execution_cold_reads: int = 0

    @property
    def strategy(self) -> str:
        return self.sample.strategy

    @property
    def chose_index(self) -> bool:
        return isinstance(self.plan, IndexScan)


class TrialRunner:
    """Samples a prefix of the input, then commits to the cheaper plan.

    The trial and the committed plan share one :class:`Stats` and one cache,
    so pages warmed while sampling are priced as cache hits when the plan runs.
    """

    def __init__(self, table: Table, config: Optional[TrialConfig] = None) -> None:
        self.table = table
        self.config = config or TrialConfig()

    # -- estimation ------------------------------------------------------

    def estimate_costs(
        self,
        sample: SamplerResult,
        candidate_ids: Sequence[int],
        stats: Stats,
    ) -> Tuple[float, float]:
        cost = self.config.cost
        all_ids = range(self.table.page_count)

        # Residual page cost reflects the cache the trial already populated:
        # a page the sampler warmed is a hit for whichever plan re-reads it.
        index_cold = sum(1 for p in candidate_ids if not stats.is_resident(p))
        index_warm = len(candidate_ids) - index_cold
        seq_cold = sum(1 for p in all_ids if not stats.is_resident(p))
        seq_warm = self.table.page_count - seq_cold

        # An index scan reads its candidate pages, then materialises only the
        # matching rows.  So its row term is the *estimated match count* -- the
        # quantity the sampler is trying to predict.  A sample taken from a
        # dense prefix makes that estimate enormous and inflates this term.
        index_cost = (
            index_cold * (cost.cold_page + cost.seek)
            + index_warm * (cost.warm_page + cost.seek)
            + sample.estimated_matches * cost.row
        )
        seq_rows = float(self.table.row_count)
        seq_cost = (
            seq_cold * cost.cold_page
            + seq_warm * cost.warm_page
            + seq_rows * cost.row
        )
        return index_cost, seq_cost

    def choose_plan(
        self,
        sample: SamplerResult,
        candidate_ids: Sequence[int],
        stats: Stats,
    ) -> Tuple[Plan, float, float]:
        all_ids = range(self.table.page_count)
        index_cost, seq_cost = self.estimate_costs(sample, candidate_ids, stats)

        trust_index = True
        if sample.estimated_matches > self.config.distrust_above_rows:
            # Optional safety net: an estimate claiming more matching rows than
            # the table holds is certainly wrong.  Off by default so the
            # sampler comparison reflects the cost model rather than the guard.
            trust_index = False

        prefer_index = (
            trust_index
            and index_cost * self.config.index_margin <= seq_cost
        )
        if prefer_index:
            return IndexScan.build("index-scan", candidate_ids), index_cost, seq_cost
        return (
            SequentialScan.build("sequential-scan", all_ids),
            index_cost,
            seq_cost,
        )

    # -- main entry point ------------------------------------------------

    def run(
        self,
        lo: int,
        hi: int,
        *,
        cancel: Optional[CancelToken] = None,
        verify: bool = True,
    ) -> TrialResult:
        stats = Stats()
        # The trial budget funds *sampling* only.  Once a plan is chosen the
        # committed execution must not be truncated by that allowance, or the
        # result would silently differ from a full scan.
        sample_budget = PageBudget(stats, self.config.trial_budget)
        candidate_ids = tuple(self.table.candidate_pages(lo, hi))
        sampler = self.config.sampler_factory(self.config.sample_size)

        try:
            sample = sampler.run(
                self.table, candidate_ids, lo, hi, stats, sample_budget, cancel
            )
            if cancel is not None and cancel.is_cancelled:
                # Sampling holds no pins, so leaving here is leak-free.
                raise Cancelled("cancelled during sampling")
            plan, index_cost, seq_cost = self.choose_plan(
                sample, candidate_ids, stats
            )
            # Snapshot the cache the estimator priced: candidate pages already
            # warm from sampling.
            warm_at_commit = sum(1 for p in candidate_ids if stats.is_resident(p))
            reads_before = stats.page_reads

            # Fresh allowance/checkpoint for the committed plan, still sharing
            # the same cumulative Stats (and the same page cache).
            stats.checkpoint()
            exec_budget = (
                None
                if self.config.execution_budget is None
                else PageBudget(stats, self.config.execution_budget)
            )
            execution = execute(
                plan, self.table, lo, hi, stats, exec_budget, cancel
            )
            execution_cold_reads = stats.page_reads - reads_before

            verified = False
            if verify:
                # Ground truth runs on its own Stats so the comparison neither
                # sees the trial's warm pages nor perturbs the reported cost.
                truth = full_scan(self.table, lo, hi)
                verified = sorted(execution.matches) == sorted(truth.matches)

            stats.check_invariants()
            return TrialResult(
                plan=plan,
                matches=execution.matches,
                sample=sample,
                estimated_index_cost=index_cost,
                estimated_seq_cost=seq_cost,
                stats=stats,
                execution=execution,
                verified=verified,
                warm_at_commit=warm_at_commit,
                execution_cold_reads=execution_cold_reads,
            )
        except BaseException:
            # Cancellation (or any error) must not leave pins behind.  The
            # executor already releases per page; this is the final backstop.
            stats.check_invariants()
            raise


class Engine:
    """Convenience façade over a table."""

    def __init__(self, table: Table) -> None:
        self.table = table

    def full_scan(
        self,
        lo: int,
        hi: int,
        *,
        cancel: Optional[CancelToken] = None,
    ) -> ExecutionResult:
        return full_scan(self.table, lo, hi, cancel=cancel)

    def trial_runner(self, config: Optional[TrialConfig] = None) -> TrialRunner:
        return TrialRunner(self.table, config)

    def run_trial(
        self,
        lo: int,
        hi: int,
        *,
        config: Optional[TrialConfig] = None,
        cancel: Optional[CancelToken] = None,
        verify: bool = True,
    ) -> TrialResult:
        return self.trial_runner(config).run(lo, hi, cancel=cancel, verify=verify)
