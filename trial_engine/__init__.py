"""A small local query engine with an early-terminating trial runner.

The engine models a table of rows split into fixed-size pages.  A query may be
answered either by an index scan (candidate pages derived from a key range) or
by a sequential scan (every page).  A *trial* executes a bounded part of the
input, uses what it observed to estimate the full cost of both plans, then
commits to whichever is cheaper.  Everything that touches storage -- the
sampler, the page-read budget and the plan executor -- shares a single
:class:`Stats` object so the estimate can account for exactly what the trial
already warmed.

See ``README.md`` for the guarantees and the reasoning behind them.
"""

from .engine import (
    Cancelled,
    CostModel,
    Engine,
    ExecutionResult,
    IndexScan,
    Plan,
    SequentialScan,
    TrialConfig,
    TrialResult,
    TrialRunner,
    execute,
    full_scan,
)
from .sampler import (
    PrefixSampler,
    Sampler,
    SamplerPlan,
    SamplerResult,
    SegmentSampler,
    build_sample_plan,
)
from .stats import (
    BudgetExhausted,
    CancelToken,
    DoubleRelease,
    LeakError,
    PageBudget,
    PageRef,
    Stats,
)
from .storage import Page, Row, Table, build_table

__all__ = [
    "BudgetExhausted",
    "CancelToken",
    "Cancelled",
    "CostModel",
    "DoubleRelease",
    "Engine",
    "ExecutionResult",
    "IndexScan",
    "LeakError",
    "Page",
    "PageBudget",
    "PageRef",
    "Plan",
    "PrefixSampler",
    "Row",
    "Sampler",
    "SamplerPlan",
    "SamplerResult",
    "SegmentSampler",
    "SequentialScan",
    "Stats",
    "Table",
    "TrialConfig",
    "TrialResult",
    "TrialRunner",
    "build_sample_plan",
    "build_table",
    "execute",
    "full_scan",
]
