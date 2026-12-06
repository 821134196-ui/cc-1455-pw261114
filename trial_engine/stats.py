"""Shared accounting for the sampler, the page-read budget and the executor."""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Dict, Optional


@dataclass(frozen=True)
class PageRef:
    """An outstanding reference to a storage page.

    A page is pinned while a reader holds it and released exactly once.  The
    engine tracks pages by ``PageRef`` so a cancelled trial cannot leak a pin:
    every acquisition must be matched by a release on the same object, and the
    :class:`Stats` object asserts that the outstanding set is empty when a run
    finishes.
    """

    page: int
    generation: int = 0

    def __post_init__(self) -> None:
        if self.page < 0:
            raise ValueError(f"negative page id: {self.page}")


@dataclass
class Stats:
    """Counters shared by every consumer of storage in a single run.

    The important property is that all three participants -- the sampler that
    probes pages, the budget that caps page reads, and the plan executor that
    runs the trial -- write into *this one* object.  A trial that reads pages
    through the budget therefore automatically discounts those pages from the
    residual cost of the chosen plan, which is what keeps the estimate from
    double-counting work the trial already did.

    All counters are monotonically increasing except the caches: ``resident``
    records pages known to be in the page cache (either read during this run or
    noted as already warm when first touched).
    """

    #: Pages read from cold storage by any participant.
    page_reads: int = 0
    #: Rows decoded from pages read during a trial.
    rows_examined: int = 0
    #: Rows that satisfied the predicate.
    rows_matched: int = 0
    #: Rows skipped because the key range proves they cannot match.
    rows_pruned: int = 0
    #: Pins currently held across all participants.
    outstanding: int = 0
    #: Approximate storage bytes touched (page payload only).
    bytes_read: int = 0
    #: Pages that are resident in the cache for this run.
    resident: Dict[int, int] = field(default_factory=dict)
    #: Total number of page reads, including cache hits.  Kept separate from
    #: ``page_reads`` so tests can distinguish "was touched" from "was cold".
    touches: int = 0
    #: Wall-clock time spent decoding rows.
    decode_ns: int = 0
    #: Wall-clock time spent in predicate evaluation.
    match_ns: int = 0

    def __post_init__(self) -> None:
        # Guards used by ``check_invariants``; kept private so the public
        # counters stay a plain, comparable dataclass.
        self._live_refs: Dict[PageRef, str] = {}
        self._checkpoint_reads: int = self.page_reads

    # -- page accounting -------------------------------------------------

    def is_resident(self, page: int) -> bool:
        return page in self.resident

    def mark_resident(self, page: int, generation: int = 0) -> None:
        """Record that ``page`` is in the cache.

        Reusing a resident page still counts as a touch but not a cold read,
        which is how the trial's cache effect shows up in the estimate: pages
        the trial warmed are cheap for the committed plan to re-read.
        """
        self.resident[page] = generation

    def record_read(self, page: int, generation: int = 0, payload: int = 0) -> PageRef:
        """Account for a cold read and return a pinned reference to the page."""
        self.touches += 1
        if page in self.resident and self.resident[page] == generation:
            ref = PageRef(page, generation)
            self._live_refs[ref] = "read (resident)"
            self.outstanding += 1
            return ref
        self.page_reads += 1
        self.bytes_read += payload
        self.mark_resident(page, generation)
        ref = PageRef(page, generation)
        self._live_refs[ref] = "read"
        self.outstanding += 1
        return ref

    def release(self, ref: PageRef, *, reason: str = "release") -> None:
        live = self._live_refs.pop(ref, None)
        if live is None:
            raise DoubleRelease(ref)
        self.outstanding -= 1
        if self.outstanding < 0:
            raise AssertionError(f"outstanding count went negative on {ref!r}")

    def record_probe(
        self, page: int, generation: int = 0, payload: int = 0
    ) -> bool:
        """Account a sampler probe: a cold read if the page was not resident.

        Unlike :meth:`record_read` this never pins, because the sampler does not
        hold the page across a cancellable point.  It returns ``True`` when the
        probe was a cold read so the caller can charge the shared budget.
        """
        self.touches += 1
        if page in self.resident and self.resident[page] == generation:
            return False
        self.page_reads += 1
        self.bytes_read += payload
        self.resident[page] = generation
        return True

    # -- row accounting --------------------------------------------------

    def record_rows(
        self,
        *,
        examined: int = 0,
        matched: int = 0,
        pruned: int = 0,
        decode_s: float = 0.0,
        match_s: float = 0.0,
    ) -> None:
        self.rows_examined += examined
        self.rows_matched += matched
        self.rows_pruned += pruned
        self.decode_ns += int(decode_s * 1e9)
        self.match_ns += int(match_s * 1e9)

    def checkpoint(self) -> None:
        """Reset the budget's notion of "reads since the trial began".

        The budget measures consumption against this checkpoint, so a phase
        that starts from a fresh allowance (for example the committed plan after
        a cancelled trial) can call ``checkpoint`` without disturbing the
        cumulative counters used for reporting.
        """
        self._checkpoint_reads = self.page_reads

    def check_invariants(self) -> None:
        if self.outstanding != 0:
            leaks = {ref: why for ref, why in self._live_refs.items()}
            raise LeakError(f"{self.outstanding} outstanding page refs: {leaks}")


class CancelToken:
    """A cooperative cancellation flag shared by sampler and executor.

    The token is intentionally trivial: any participant that may hold a page
    checks ``is_cancelled`` at a safe point (between pages, never mid-decode).
    This is what makes "cancel then verify no pins leaked" a meaningful test.
    """

    def __init__(self) -> None:
        self._event = threading.Event()
        self.reason: Optional[str] = None
        #: Cancel automatically after this many successful executions of
        #: :meth:`bump`, or ``None`` for a purely manual token.  The executor
        #: bump after every page it *releases*, giving tests a deterministic
        #: point to cancel at the boundary between pages.
        self.after: Optional[int] = None

    def cancel(self, reason: str = "cancelled") -> None:
        self.reason = reason
        self._event.set()

    @property
    def is_cancelled(self) -> bool:
        return self._event.is_set()

    def check(self) -> bool:
        return self._event.is_set()

    def bump(self) -> None:
        """Account one completed unit of work; trip the token if due."""
        if self.after is None or self._event.is_set():
            return
        self._progress = getattr(self, "_progress", 0) + 1
        if self._progress >= self.after:
            self.cancel("auto: reached cancel-after threshold")


class LeakError(RuntimeError):
    """Raised when a run ends with pinned pages still held."""


class DoubleRelease(AssertionError):
    """Raised when a page reference is released twice."""


class BudgetExhausted(Exception):
    """Raised when the page-read budget refuses another cold read."""

    def __init__(self, needed: int, remaining: int) -> None:
        super().__init__(f"page budget exhausted: need {needed}, have {remaining}")
        self.needed = needed
        self.remaining = remaining


class PageBudget:
    """A hard cap on cold page reads, measured on a shared :class:`Stats`.

    The budget deliberately does *not* own its counters.  It holds a reference
    to the same ``Stats`` the sampler and the executor use and reads the
    checkpoint that the caller advanced when the phase began.  That makes the
    cap apply to the union of all participants: sampling a page and then
    executing a trial that re-reads it cannot each spend a fresh full
    allowance.

    A budget may be *nested*: ``child`` inherits the parent's ``Stats`` and can
    only spend down to the parent's remaining allowance, which the trial runner
    uses to let the sampler's probe budget be visible to the executor.
    """

    def __init__(
        self,
        stats: Stats,
        limit: int,
        *,
        parent: Optional["PageBudget"] = None,
    ) -> None:
        if limit <= 0:
            raise ValueError("budget limit must be positive")
        if parent is not None and parent.stats is not stats:
            raise ValueError("nested budgets must share one Stats instance")
        self.stats = stats
        self.limit = limit
        self.parent = parent
        self.spent = 0

    @property
    def remaining(self) -> int:
        remaining = self.limit - self.spent
        if self.parent is not None:
            remaining = min(remaining, self.parent.remaining)
        return max(remaining, 0)

    def charge(self, needed: int = 1) -> None:
        """Raise :class:`BudgetExhausted` if ``needed`` cold reads cannot fit."""
        if needed > self.remaining:
            raise BudgetExhausted(needed, self.remaining)

    def consume(self, needed: int = 1) -> None:
        self.charge(needed)
        self.spent += needed
        if self.parent is not None:
            self.parent.spent += needed

    def cold_reads_since_checkpoint(self) -> int:
        return self.stats.page_reads - self.stats._checkpoint_reads

    def reset(self) -> None:
        """Start a fresh allowance; keeps cumulative counters intact."""
        self.spent = 0
        self.stats.checkpoint()

    def child(self, limit: int) -> "PageBudget":
        return PageBudget(self.stats, limit, parent=self)
