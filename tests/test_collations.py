"""Correctness tests for the two collation rules and their interactions."""

import unittest

from collate import (
    ACUTE_GRAVE,
    ACUTE_ONLY,
    BinaryCollation,
    MarkInsensitiveCollation,
)


class CollationRuleTests(unittest.TestCase):
    def test_precomposed_vs_combining_short_strings(self):
        # Same visual string, two Unicode encodings (all short strings).
        precomposed = "café"        # caf + U+00E9 (precomposed é)
        combining = "café"    # cafe + U+0301 (combining acute)
        self.assertNotEqual(precomposed, combining)  # raw strings differ

        binary = BinaryCollation()
        insensitive = MarkInsensitiveCollation(ACUTE_ONLY)

        # Rule A: different bytes -> not equal.
        self.assertFalse(binary.equal(precomposed, combining))
        self.assertNotEqual(
            binary.transform(precomposed), binary.transform(combining)
        )

        # Rule B: NFD + drop U+0301 -> both collapse to "cafe".
        self.assertTrue(insensitive.equal(precomposed, combining))
        self.assertEqual(
            insensitive.transform(precomposed), insensitive.transform(combining)
        )
        self.assertEqual(insensitive.transform(combining), b"cafe")

    def test_two_mark_rules_disagree_on_specified_marks(self):
        acute = "é"   # e + combining acute
        grave = "è"   # e + combining grave

        # Ignoring only the acute: grave survives -> the pair differs.
        self.assertFalse(
            MarkInsensitiveCollation(ACUTE_ONLY).equal(acute, grave)
        )
        # Ignoring both marks: both collapse to "e" -> the pair is equal.
        self.assertTrue(
            MarkInsensitiveCollation(ACUTE_GRAVE).equal(acute, grave)
        )

    def test_order_flips_between_rules(self):
        a_diaeresis = "ä"
        b = "b"
        binary = BinaryCollation()
        insensitive = MarkInsensitiveCollation()  # default set includes U+0308

        # Binary: 'ä' starts with byte 0xC3 > 'b' (0x62), so b comes first.
        self.assertEqual(binary.compare(a_diaeresis, b), 1)
        # Mark-insensitive: 'ä' -> 'a', which precedes 'b'.
        self.assertEqual(insensitive.compare(a_diaeresis, b), -1)

    def test_transform_is_deterministic_and_total_order(self):
        values = ["è", "a", "é", "ä", "b", "café", "café"]
        for rule in (BinaryCollation(), MarkInsensitiveCollation()):
            keys = [rule.transform(v) for v in values]
            self.assertEqual(keys, [rule.transform(v) for v in values])
            # Every comparison agrees with key order.
            for i, vi in enumerate(values):
                for j, vj in enumerate(values):
                    expected = (keys[i] > keys[j]) - (keys[i] < keys[j])
                    self.assertEqual(rule.compare(vi, vj), expected)


if __name__ == "__main__":
    unittest.main()
