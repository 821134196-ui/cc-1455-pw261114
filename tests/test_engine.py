"""Tests for storage, samplers, plan execution, cancellation and the runner."""
from __future__ import annotations

import unittest

from trial_engine import (
    Cancelled,
    CancelToken,
    Engine,
    PageBudget,
    PrefixSampler,
    SequentialScan,
    SegmentSampler,
    Stats,
    TrialConfig,
    execute,
    full_scan,
)
from tests import dense_prefix_table, skewed_keys_table, uniform_table


class StorageTest(unittest.TestCase):
    def test_candidate_pages_only_intersect(self) -> None:
        table = dense_prefix_table()
        candidates = table.candidate_pages(0, 200)
        for page_id in candidates:
            page = table.pages[page_id]
            self.assertTrue(page.intersects(0, 200))
        for page in table.pages:
            if page.intersects(0, 200):
                self.assertIn(page.page_id, candidates)

    def test_variable_fill_preserved(self) -> None:
        table = dense_prefix_table()
        self.assertEqual(table.pages[0].rows[0].value, "dense")
        self.assertEqual(table.pages[-1].rows[0].value, "tail")


class SamplerTest(unittest.TestCase):
    def test_prefix_plan_is_leading_pages(self) -> None:
        table = dense_prefix_table()
        cand = table.candidate_pages(0, 200)
        plan = PrefixSampler(4).plan(table, cand)
        self.assertEqual(list(plan.page_ids), cand[:4])

    def test_segment_plan_spans_whole_range(self) -> None:
        table = dense_prefix_table()
        cand = table.candidate_pages(0, 200)
        plan = SegmentSampler(4).plan(table, cand)
        self.assertEqual(plan.page_ids[0], cand[len(cand) // 8])
        # First and last chosen pages must come from opposite ends.
        self.assertLess(plan.page_ids[0], plan.page_ids[-1])

    def test_sampler_charges_shared_budget(self) -> None:
        table = dense_prefix_table()
        stats = Stats()
        budget = PageBudget(stats, 4)
        res = SegmentSampler(4).run(
            table, table.candidate_pages(0, 200), 0, 200, stats, budget, None
        )
        self.assertEqual(res.cold_reads, res.pages_probed)
        self.assertEqual(stats.page_reads, res.pages_probed)
        self.assertEqual(budget.spent, res.pages_probed)
        # Probes never pin.
        self.assertEqual(stats.outstanding, 0)

    def test_sampler_stops_at_budget(self) -> None:
        table = dense_prefix_table()
        stats = Stats()
        budget = PageBudget(stats, 2)
        res = SegmentSampler(4).run(
            table, table.candidate_pages(0, 200), 0, 200, stats, budget, None
        )
        self.assertEqual(res.pages_probed, 2)
        self.assertEqual(budget.spent, 2)


class ExecutionTest(unittest.TestCase):
    def test_full_scan_matches_bruteforce(self) -> None:
        table = dense_prefix_table()
        wants = sorted(r.key for r in table.rows if 0 <= r.key <= 200)
        result = full_scan(table, 0, 200)
        self.assertEqual(sorted(result.matches), wants)
        self.assertEqual(result.rows_examined, table.row_count)
        self.assertEqual(result.stop_reason, "complete")

    def test_budget_truncates_and_releases(self) -> None:
        table = dense_prefix_table()
        stats = Stats()
        budget = PageBudget(stats, 3)
        plan = SequentialScan.build("seq", range(table.page_count))
        result = execute(plan, table, 0, 200, stats, budget, None)
        self.assertEqual(result.stop_reason, "budget")
        self.assertEqual(result.pages_read, 3)
        self.assertEqual(stats.outstanding, 0)

    def test_cancel_mid_scan_leaves_no_pins(self) -> None:
        table = skewed_keys_table(30)
        stats = Stats()
        token = CancelToken()
        token.after = 5
        plan = SequentialScan.build("seq", range(table.page_count))
        with self.assertRaises(Cancelled):
            execute(plan, table, 0, 10, stats, None, token)
        self.assertEqual(stats.outstanding, 0)
        self.assertEqual(stats.page_reads, 5)
        stats.check_invariants()

    def test_cancel_at_first_page_releases_nothing(self) -> None:
        table = skewed_keys_table(10)
        stats = Stats()
        token = CancelToken()
        token.after = 0  # trips on the first bump, after page 0 is released
        plan = SequentialScan.build("seq", range(table.page_count))
        with self.assertRaises(Cancelled):
            execute(plan, table, 0, 10, stats, None, token)
        self.assertEqual(stats.outstanding, 0)


class RunnerTest(unittest.TestCase):
    def _config(self, factory, sample_size=4, budget=40, **kw):
        return TrialConfig(
            sample_size=sample_size,
            sampler_factory=factory,
            trial_budget=budget,
            **kw,
        )

    def test_committed_result_matches_full_scan(self) -> None:
        for table in (dense_prefix_table(), skewed_keys_table(), uniform_table()):
            for factory in (PrefixSampler, SegmentSampler):
                result = Engine(table).run_trial(
                    0, 50, config=self._config(factory, budget=200)
                )
                truth = sorted(
                    r.key for r in table.rows if 0 <= r.key <= 50
                )
                self.assertEqual(sorted(result.matches), truth)
                self.assertTrue(result.verified)
                self.assertEqual(result.stats.outstanding, 0)

    def test_dense_prefix_fools_prefix_not_segment(self) -> None:
        table = dense_prefix_table()
        lo, hi = 0, 200
        truth = len(full_scan(table, lo, hi).matches)

        prefix = Engine(table).run_trial(
            lo, hi, config=self._config(PrefixSampler, budget=100)
        )
        segment = Engine(table).run_trial(
            lo, hi, config=self._config(SegmentSampler, budget=100)
        )

        # Prefix sees only the dense leading pages and badly over-estimates.
        self.assertGreater(prefix.sample.estimated_matches, truth * 1.5)
        # Segment mixes dense and sparse pages and lands close to the truth.
        self.assertLessEqual(
            abs(segment.sample.estimated_matches - truth), truth * 0.25
        )

        # The mis-estimate changes the plan: prefix falls back to sequential,
        # segment confidently uses the index.
        self.assertFalse(prefix.chose_index)
        self.assertTrue(segment.chose_index)

        # Both still return the correct rows.
        self.assertTrue(prefix.verified)
        self.assertTrue(segment.verified)

    def test_trial_cache_changes_follow_on_cost(self) -> None:
        table = dense_prefix_table()
        engine = Engine(table)
        lo, hi = 0, 200
        # A bigger sample warms more of the candidate pages, so the index plan
        # it commits to sees more cache hits and fewer cold reads.
        small = engine.run_trial(
            lo, hi, config=self._config(SegmentSampler, sample_size=2, budget=100)
        )
        large = engine.run_trial(
            lo, hi, config=self._config(SegmentSampler, sample_size=6, budget=100)
        )
        cand = table.candidate_pages(lo, hi)
        self.assertLess(small.warm_at_commit, large.warm_at_commit)
        # More warming means the committed index scan reads fewer cold pages.
        self.assertLess(large.execution_cold_reads, small.execution_cold_reads)

    def test_sampling_budget_does_not_truncate_execution(self) -> None:
        table = dense_prefix_table()
        # Tiny sampling budget: once the plan is chosen it must still run to
        # completion, not inherit the sampler's exhausted allowance.
        result = Engine(table).run_trial(
            0, 200, config=self._config(SegmentSampler, sample_size=8, budget=3)
        )
        self.assertEqual(result.execution.stop_reason, "complete")
        self.assertTrue(result.verified)

    def test_cancelled_trial_leaves_no_pins(self) -> None:
        table = skewed_keys_table(30)
        # Force the sequential plan (index would not be trusted for the tie),
        # then cancel inside its page loop.  ``after`` counts pages the executor
        # has already released, so cancellation happens at a page boundary.
        token = CancelToken()
        token.after = 1
        with self.assertRaises(Cancelled):
            Engine(table).run_trial(
                0,
                10,
                config=self._config(
                    SegmentSampler,
                    sample_size=4,
                    budget=50,
                    execution_budget=100,
                ),
                cancel=token,
            )
        # The runner checks both its own Stats and those of the executor; a
        # leak there would surface as ``LeakError`` instead of ``Cancelled``.
        stats = Stats()
        token2 = CancelToken()
        token2.after = 6
        plan = SequentialScan.build("seq", range(table.page_count))
        with self.assertRaises(Cancelled):
            execute(plan, table, 0, 10, stats, None, token2)
        self.assertEqual(stats.outstanding, 0)

    def test_distrust_guard_falls_back_on_impossible_estimate(self) -> None:
        table = dense_prefix_table()
        result = Engine(table).run_trial(
            0,
            200,
            config=self._config(
                PrefixSampler,
                budget=100,
                distrust_above_rows=float(table.row_count),
            ),
        )
        self.assertFalse(result.chose_index)
        self.assertTrue(result.verified)

    def test_index_chosen_for_narrow_range(self) -> None:
        table = skewed_keys_table(40)
        result = Engine(table).run_trial(
            0, 3, config=self._config(SegmentSampler, budget=200)
        )
        self.assertTrue(result.chose_index)
        self.assertTrue(result.verified)
        # Index scan reads far fewer pages than a full scan would.
        self.assertLess(result.stats.page_reads, table.page_count)

    def test_empty_candidate_set_is_cheap(self) -> None:
        table = skewed_keys_table(20)
        result = Engine(table).run_trial(
            10_000, 20_000, config=self._config(SegmentSampler)
        )
        self.assertTrue(result.chose_index)
        self.assertEqual(result.matches, [])
        self.assertTrue(result.verified)
        self.assertEqual(result.stats.outstanding, 0)


if __name__ == "__main__":
    unittest.main()
