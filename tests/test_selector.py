"""Tests for the adaptive key-cache vs pointwise selector."""

import unittest

from collate import StringBatch, choose_strategy
from collate.ops import KEYED, POINTWISE


class SelectorTests(unittest.TestCase):
    def test_small_dictionary_large_batches_prefers_keyed(self):
        words = ["café", "é", "b", "a", "è"]
        left = StringBatch.from_values([words[i % len(words)] for i in range(5_000)])
        right = StringBatch.from_values([words[i % len(words)] for i in range(5_000)])
        decision = choose_strategy([left, right], budget_bytes=16 * 1024 * 1024)
        self.assertEqual(decision.strategy, KEYED)
        self.assertGreaterEqual(decision.reuse_factor, 1.5)

    def test_oversized_cache_forces_pointwise(self):
        # One unique short string per row: distinct count == row count.
        values = [f"v{i:07d}" for i in range(4_000)]
        batch = StringBatch.from_values(values)
        tight_budget = 1024  # far below the modeled cache size
        decision = choose_strategy([batch], budget_bytes=tight_budget)
        self.assertEqual(decision.strategy, POINTWISE)
        self.assertGreater(decision.estimated_cache_bytes, tight_budget)

    def test_unrestricted_budget_accepts_keyed_even_without_reuse(self):
        values = [f"v{i:07d}" for i in range(500)]
        batch = StringBatch.from_values(values)
        decision = choose_strategy([batch], budget_bytes=10**9)
        self.assertEqual(decision.strategy, KEYED)
        self.assertEqual(decision.reuse_factor, 1.0)


if __name__ == "__main__":
    unittest.main()
