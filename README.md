# trial-engine

A small local query engine with an **early-terminating trial runner**.  A query
either walks an index (candidate pages derived from a key range) or scans the
whole table.  Before committing, the runner executes a *trial* over a bounded
part of the candidate input, estimates the full cost of both plans from what it
saw, then runs the winner to completion.

Everything that touches storage — the **sampler**, the **page-read budget** and
the **plan executor** — writes to one shared `Stats` object and one shared page
cache.  That is the design's central invariant: the trial's reads and its cache
warm-up are priced exactly once, and the committed plan sees the pages the
sampler already warmed as hits rather than fresh misses.

```
sampler.run() ──┐
                ├──► shared Stats (reads, rows, cache, pins)
budget.consume()┤
                │
execute(plan) ──┘
```

## Layout

| Module | Responsibility |
| --- | --- |
| `trial_engine/storage.py` | `Row`, `Page`, `Table` (physical page order, span-based candidates) |
| `trial_engine/stats.py` | `Stats`, `PageRef`, `PageBudget`, `CancelToken` |
| `trial_engine/sampler.py` | `PrefixSampler`, `SegmentSampler` |
| `trial_engine/engine.py` | `Plan`/`IndexScan`/`SequentialScan`, `execute`, `full_scan`, `TrialRunner`, `Engine` |
| `tests/` | fixtures + unit tests (`unittest`, stdlib only) |
| `demo.py` | side-by-side prefix vs segment comparison on skewed data |

## Quick start

```bash
python3 -m unittest discover -s tests -t .
python3 demo.py
```

## The problem this solves

A trial that reads only a *prefix* of the input is cheap, but fragile: if the
candidate pages at the front happen to sit on a **dense key range**, the sample
sees mostly matching rows and badly over-estimates how many rows the index will
have to materialise.  The estimate can then point at the wrong plan.  A second,
subtler trap: the pages read during the trial stay in the cache, which changes
the *actual* cost of whatever plan runs next.  Ignoring that makes the estimate
inconsistent with the execution it is predicting.

`demo.py` shows both effects on one fixture (dense prefix, sparse middle, cold
tail, predicate `[0, 200]`):

```
sampler  sample  est_matches  index_cost  seq_cost            plan cold_reads  verified
prefix        4        800.0      1172.0    1148.0 sequential-scan         34      True
segment       4        410.0       782.0    1148.0      index-scan         16      True
```

The true match count is 410.  `PrefixSampler` predicts 800 and gives up on the
index; `SegmentSampler`, which samples one page from each even segment of the
candidate span, predicts 410 and commits to it.  Both return the same rows as a
full scan (`verified=True`).

## Guarantees

* **Correct or refused, never silently partial.**  The committed plan runs to
  completion.  `TrialRunner.run(verify=True)` compares its output against
  `full_scan` and reports `verified`.  Sampling has its own budget; that budget
  does **not** truncate execution.
* **Shared statistics.**  `Stats.page_reads`, `rows_examined`, `touches` and
  the resident-page set come from all three participants.  Cost estimates read
  the same cache the executor will read.
* **Leak-free cancellation.**  `execute` checks `CancelToken` only at page
  boundaries and releases every `PageRef` in a `finally` before the next check.
  A cancelled run always observes `Stats.outstanding == 0`; `check_invariants`
  turns any leaked pin into `LeakError`.
* **Budget is unioned, not per-phase.**  `PageBudget` measures against a shared
  `Stats` checkpoint, so sampler probes and trial reads draw from the same
  allowance.  Nested budgets (`budget.child(limit)`) can only spend down to the
  parent's remainder.

## How the pieces fit

### Storage

Pages are in physical order and need not be globally key-sorted (see
`Table.from_pages`), so a real dense region can coexist with a sparse one.
Candidates are any page whose `[min_key, max_key]` span intersects the
predicate.  Sequential scans read every page and never prune.

### Samplers

Both probe through `Table.probe_page`, which records a cold read or a cache hit
on the shared `Stats` and **never pins** — a sampler cannot leak a page because
it holds no reference across a cancellation point.

* `PrefixSampler` probes `candidate_pages[:sample_size]`.
* `SegmentSampler` splits the candidate list into `sample_size` even segments
  and probes the midpoint of each, so it samples the whole span rather than just
  its front.

A sampler that exhausts the budget stops early; selectivity is a ratio, so a
partial sample is still usable.

### Cost model

`estimate_costs` prices each plan as

```
cost = cold_pages * cold_page
     + warm_pages * warm_page
     + seek_penalty (index only)
     + rows_materialised * row
```

`cold_pages` / `warm_pages` are computed from `stats.resident`, i.e. from the
cache the trial just populated.  The index's row term is the sampler's
`estimated_matches` — the quantity a dense prefix corrupts.  `TrialConfig.cost`
holds the relative weights; `index_margin` keeps near-ties on the sequential
plan; `distrust_above_rows` is an optional safety net that rejects an index
estimate claiming more matches than the table holds (off by default so the
sampler comparison is driven by the model).

### Executor and runner

`execute` walks the plan's pages, charging the budget per cold read, pinning
each page via `stats.record_read`, and releasing it in `finally` before
`cancel.bump()` and the next cancellation check.

`TrialRunner.run`:

1. sample candidate pages under `PageBudget(stats, trial_budget)`;
2. `choose_plan` (cache snapshot taken for reporting);
3. `stats.checkpoint()` and run the winner under a **fresh** budget (or none);
4. optionally verify against `full_scan` on a separate `Stats`.

Cancellation during sampling raises immediately (no pins exist); cancellation
during execution raises at a page boundary with all pins already released.

## Tests

`python3 -m unittest discover -s tests -t .` covers:

* cold-read vs cache-hit accounting, pin/release, double-release, leak detection;
* nested/shared budgets and exhaustion;
* cancellation at page boundaries leaves `outstanding == 0`, both via
  `execute` and via `TrialRunner`;
* sampler budget charging and truncation;
* the dense-prefix divergence: prefix over-estimates and chooses sequential,
  segment stays within 25% and chooses the index, and **both** verify against
  the full scan;
* the trial cache changing follow-on cold reads;
* sampling budget not truncating execution;
* narrow-range index wins and empty candidate sets.
