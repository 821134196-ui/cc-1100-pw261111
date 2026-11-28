"""Tests for batch-local dictionary encoding and the integer-code trap."""

import unittest

from collate import BinaryCollation, MarkInsensitiveCollation, StringBatch


class StringBatchTests(unittest.TestCase):
    def test_round_trip_and_local_dictionaries(self):
        left = StringBatch.from_values(["é", "b", "é", "a"])
        right = StringBatch.from_values(["a", "é", "b"])
        self.assertEqual(left.materialize(), ["é", "b", "é", "a"])
        self.assertEqual(right.materialize(), ["a", "é", "b"])

        # Same string may carry different integer codes across batches...
        shared = "é"
        self.assertEqual(left.dictionary.index(shared) != right.dictionary.index(shared),
                         True)  # permuted encodings differ by construction
        # ...while decoding always recovers the original string.
        self.assertEqual(
            left.value_at(left.dictionary.index(shared)),
            right.value_at(right.dictionary.index(shared)),
            shared,
        )

    def test_integer_code_order_does_not_match_string_order(self):
        # With the deliberately permuted local dictionary, code order is not
        # collation order: joining/sorting on raw codes would be wrong.
        batch = StringBatch.from_values(["a", "b", "c", "d"])
        rule = BinaryCollation()
        code_order = sorted(set(batch.codes))
        string_order_by_code = [batch.dictionary[c] for c in code_order]
        self.assertNotEqual(string_order_by_code, ["a", "b", "c", "d"])

        # A code shared with another batch can name a different string.
        other = StringBatch.from_values(["d", "c", "b", "a"])
        for c in range(batch.cardinality):
            # Not asserting every code mismatches, but at least one must:
            # raw integer equality cannot be trusted across batches.
            if batch.dictionary[c] != other.dictionary[c]:
                break
        else:  # pragma: no cover
            self.fail("expected at least one code to denote different strings")

        # Sanity: collation applied after decoding still gives the right order.
        self.assertEqual(
            sorted(batch.materialize(), key=rule.transform),
            ["a", "b", "c", "d"],
        )

    def test_dictionary_validation(self):
        with self.assertRaises(ValueError):
            StringBatch(codes=[0, 5], dictionary=["x"])


if __name__ == "__main__":
    unittest.main()
