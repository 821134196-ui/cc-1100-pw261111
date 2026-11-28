"""Columnar results are checked against the scalar reference for every rule."""

import unittest
from collections import Counter

from collate import (
    ACUTE_ONLY,
    BinaryCollation,
    MarkInsensitiveCollation,
    StringBatch,
    deduplicate,
    inner_join,
    scalar_deduplicate,
    scalar_inner_join,
    scalar_sorted,
    sorted_rows,
)
from collate.ops import KEYED, POINTWISE


# Short-string fixtures written with explicit escapes. caf\u00e9 uses the
# precomposed e-acute; caf\u0065\u0301 uses base e + combining acute. The two
# spellings are equal under mark-insensitive collation but distinct under
# binary collation. \u00e9 vs \u0065\u0300 probes which marks are *specified*.
LEFT_VALUES = ["caf\u00e9", "caf\u0065\u0301", "\u0065\u0301", "b",
               "\u0065\u0300", "a", "caf\u00e9"]
RIGHT_VALUES = ["caf\u0065\u0301", "\u00e9", "b", "b", "a", "x"]


def _rules():
    return [
        ("binary", BinaryCollation()),
        ("ignore-acute", MarkInsensitiveCollation(ACUTE_ONLY)),
        ("ignore-common", MarkInsensitiveCollation()),
    ]


class OpsMatchScalarTests(unittest.TestCase):
    def assert_multiset_equal(self, got, expected):
        self.assertEqual(Counter(got), Counter(expected))

    def _batches(self):
        # Independently built batches => independent local dictionaries.
        return (
            StringBatch.from_values(LEFT_VALUES),
            StringBatch.from_values(RIGHT_VALUES),
        )

    def test_dedup_matches_scalar_under_both_strategies(self):
        left, _ = self._batches()
        for rule_name, rule in _rules():
            with self.subTest(rule=rule_name):
                expected = scalar_deduplicate(LEFT_VALUES, rule)
                for strategy in (KEYED, POINTWISE):
                    got = deduplicate(left, rule, strategy)
                    self.assertEqual(got, expected, f"{rule_name}/{strategy}")

    def test_sort_matches_scalar_under_both_strategies(self):
        left, _ = self._batches()
        for rule_name, rule in _rules():
            with self.subTest(rule=rule_name):
                expected = scalar_sorted(LEFT_VALUES, rule)
                for strategy in (KEYED, POINTWISE):
                    self.assertEqual(
                        sorted_rows(left, rule, strategy), expected,
                        f"{rule_name}/{strategy}",
                    )

    def test_join_matches_scalar_under_both_strategies(self):
        left, right = self._batches()
        for rule_name, rule in _rules():
            with self.subTest(rule=rule_name):
                expected = scalar_inner_join(LEFT_VALUES, RIGHT_VALUES, rule)
                for strategy in (KEYED, POINTWISE):
                    got = inner_join(left, right, rule, strategy)
                    self.assert_multiset_equal(got, expected)

    def test_rules_disagree_on_the_fixture_as_documented(self):
        binary = BinaryCollation()
        ignore_acute = MarkInsensitiveCollation(ACUTE_ONLY)
        left, right = self._batches()

        binary_join = inner_join(left, right, binary, KEYED)
        mark_join = inner_join(left, right, ignore_acute, KEYED)

        # Binary collation must not merge precomposed/ combining spellings;
        # the mark-insensitive rule must.
        scalar_binary = scalar_inner_join(LEFT_VALUES, RIGHT_VALUES, binary)
        scalar_mark = scalar_inner_join(LEFT_VALUES, RIGHT_VALUES, ignore_acute)
        self.assert_multiset_equal(binary_join, scalar_binary)
        self.assert_multiset_equal(mark_join, scalar_mark)
        self.assertGreater(len(mark_join), len(binary_join))

        # And the dedup cardinalities differ on the same input.
        self.assertLess(
            len(deduplicate(left, ignore_acute, KEYED)),
            len(deduplicate(left, binary, KEYED)),
        )

    def test_raw_integer_code_join_is_wrong(self):
        # Demonstrate the trap directly: joining on raw integer codes without
        # going through each batch's dictionary produces wrong pairings.
        left, right = self._batches()
        code_pairs = {
            (lc, rc) for lc in left.codes for rc in right.codes if lc == rc
        }
        rule = MarkInsensitiveCollation(ACUTE_ONLY)
        correct_pairs = {
            (lv, rv)
            for lv in LEFT_VALUES for rv in RIGHT_VALUES
            if rule.equal(lv, rv)
        }
        # The raw-code pairing decoded back to strings must differ from the
        # collation-correct pairing (dictionary permutations make codes alias).
        decoded_code_pairs = {
            (left.dictionary[lc], right.dictionary[rc]) for lc, rc in code_pairs
        }
        self.assertNotEqual(decoded_code_pairs, correct_pairs)


if __name__ == "__main__":
    unittest.main()
