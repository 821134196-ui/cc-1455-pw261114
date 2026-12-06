"""Tests for the shared statistics, budget and page-reference layer."""
from __future__ import annotations

import unittest

from trial_engine import (
    BudgetExhausted,
    CancelToken,
    DoubleRelease,
    LeakError,
    PageBudget,
    PageRef,
    Stats,
)


class StatsTest(unittest.TestCase):
    def test_cold_read_then_hit(self) -> None:
        stats = Stats()
        ref = stats.record_read(7, payload=100)
        self.assertEqual(ref, PageRef(7))
        self.assertEqual(stats.page_reads, 1)
        self.assertEqual(stats.bytes_read, 100)
        self.assertEqual(stats.outstanding, 1)
        stats.release(ref)
        self.assertEqual(stats.outstanding, 0)
        # Second read of the same page is a touch, not a cold read.
        stats.record_read(7)
        self.assertEqual(stats.page_reads, 1)
        self.assertEqual(stats.touches, 2)

    def test_probe_counts_cold_read_without_pinning(self) -> None:
        stats = Stats()
        cold = stats.record_probe(3, payload=50)
        self.assertTrue(cold)
        self.assertEqual(stats.page_reads, 1)
        self.assertEqual(stats.outstanding, 0)
        self.assertFalse(stats.record_probe(3))

    def test_release_tracks_live_refs(self) -> None:
        stats = Stats()
        a = stats.record_read(1)
        b = stats.record_read(2)
        stats.release(a)
        self.assertEqual(stats.outstanding, 1)
        stats.release(b)
        stats.check_invariants()

    def test_double_release_raises(self) -> None:
        stats = Stats()
        ref = stats.record_read(1)
        stats.release(ref)
        with self.assertRaises(DoubleRelease):
            stats.release(ref)

    def test_leak_detected(self) -> None:
        stats = Stats()
        stats.record_read(1)
        with self.assertRaises(LeakError):
            stats.check_invariants()

    def test_nested_budget_shares_stats(self) -> None:
        stats = Stats()
        parent = PageBudget(stats, 10)
        child = parent.child(4)
        child.consume(3)
        self.assertEqual(parent.spent, 3)
        self.assertEqual(child.remaining, 1)
        self.assertEqual(parent.remaining, 7)
        with self.assertRaises(BudgetExhausted):
            child.consume(2)

    def test_budget_cannot_exceed_parent(self) -> None:
        stats = Stats()
        parent = PageBudget(stats, 2)
        child = parent.child(100)
        child.consume(2)
        self.assertEqual(child.remaining, 0)
        with self.assertRaises(BudgetExhausted):
            child.consume(1)

    def test_budget_rejects_mismatched_stats(self) -> None:
        with self.assertRaises(ValueError):
            PageBudget(Stats(), 5, parent=PageBudget(Stats(), 5))

    def test_cancel_token_manual_and_auto(self) -> None:
        token = CancelToken()
        self.assertFalse(token.is_cancelled)
        token.after = 2
        token.bump()
        self.assertFalse(token.is_cancelled)
        token.bump()
        self.assertTrue(token.is_cancelled)
        self.assertIn("auto", token.reason)

        manual = CancelToken()
        manual.cancel("user")
        self.assertTrue(manual.is_cancelled)
        self.assertEqual(manual.reason, "user")
        manual.bump()  # already cancelled: no-op
        self.assertEqual(manual.reason, "user")


if __name__ == "__main__":
    unittest.main()
