"""Runnable demonstration.

Run with:  python3 -I demo/demo.py
Sections:
  1. Short strings that are equal under one rule and different under the other
  2. Batch-local dictionaries: why integer codes cannot be compared directly
  3. Join + dedup under both strategies, checked against the scalar reference
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from collate import (
    ACUTE_GRAVE,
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


def section(title: str) -> None:
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def show(name, value) -> None:
    print(f"  {name:28s} {value!r}")


def main() -> None:
    binary = BinaryCollation()
    ignore_acute = MarkInsensitiveCollation(ACUTE_ONLY)
    ignore_acute_grave = MarkInsensitiveCollation(ACUTE_GRAVE)

    section("1. Short strings: equal under one rule, different under the other")
    precomposed = "caf\u00e9"          # caf + U+00E9 (precomposed)
    combining = "caf\u0065\u0301"  # cafe + U+0301 (combining acute)
    show("precomposed string", precomposed)
    show("combining string", combining)
    show("raw Python equal?", precomposed == combining)
    show("binary keys equal?", binary.equal(precomposed, combining))
    show("ignore-acute keys equal?", ignore_acute.equal(precomposed, combining))
    show("binary key (precomposed)", binary.transform(precomposed))
    show("binary key (combining)", binary.transform(combining))
    show("ignore-acute key", ignore_acute.transform(combining))

    acute_e = "\u0065\u0301"  # e + combining acute
    grave_e = "\u0065\u0300"  # e + combining grave
    show("acute vs grave: ignore-acute equal?", ignore_acute.equal(acute_e, grave_e))
    show("acute vs grave: ignore-both equal?",
         ignore_acute_grave.equal(acute_e, grave_e))

    a_diaeresis, letter_b = "\u00e4", "b"
    show("order under binary (ä vs b)", binary.compare(a_diaeresis, letter_b))
    show("order under mark rule (ä vs b)",
         MarkInsensitiveCollation().compare(a_diaeresis, letter_b))
    print("  -> the same pair changes relative order between the two rules")

    section("2. Batch-local dictionaries: integer codes are not portable")
    left = StringBatch.from_values([precomposed, combining, "b", "a"])
    right = StringBatch.from_values(["a", precomposed, "b", combining])
    show("left codes", left.codes)
    show("left dictionary", left.dictionary)
    show("right codes", right.codes)
    show("right dictionary", right.dictionary)
    alias = [
        c for c in range(min(left.cardinality, right.cardinality))
        if left.dictionary[c] != right.dictionary[c]
    ]
    show("codes naming different strings", alias[:4])
    naive = {
        (left.dictionary[lc], right.dictionary[rc])
        for lc in left.codes for rc in right.codes if lc == rc
    }
    correct = {
        (lv, rv)
        for lv in left.materialize() for rv in right.materialize()
        if ignore_acute.equal(lv, rv)
    }
    show("naive code-equality pairings", sorted(naive))
    show("collation-correct pairings", sorted(correct))
    print("  -> raw integer comparison aliases unrelated strings; codes must be")
    print("     resolved through each batch's own dictionary before comparing.")

    section("3. Join and dedup, columnar vs scalar, under both strategies")
    left_values = [precomposed, combining, acute_e, "b", grave_e, "a", precomposed]
    right_values = [combining, acute_e, "b", "b", "a", "x"]
    left_batch = StringBatch.from_values(left_values)
    right_batch = StringBatch.from_values(right_values)

    for rule_name, rule in (("binary", binary), ("ignore-acute", ignore_acute)):
        print(f"\n  -- rule: {rule_name} ({rule.name}) --")
        scalar_join = scalar_inner_join(left_values, right_values, rule)
        for strategy in (KEYED, POINTWISE):
            got = inner_join(left_batch, right_batch, rule, strategy)
            assert sorted(map(str, got)) == sorted(map(str, scalar_join))
            print(f"  inner_join[{strategy:9s}] {len(got):2d} pairs "
                  f"(scalar: {len(scalar_join)})  match=True")

        scalar_dedup = scalar_deduplicate(left_values, rule)
        for strategy in (KEYED, POINTWISE):
            got = deduplicate(left_batch, rule, strategy)
            assert got == scalar_dedup
            print(f"  dedup    [{strategy:9s}] {len(got):2d} distinct "
                  f"(scalar: {len(scalar_dedup)})  match=True  -> {got}")

        scalar_order = scalar_sorted(left_values, rule)
        for strategy in (KEYED, POINTWISE):
            assert sorted_rows(left_batch, rule, strategy) == scalar_order
        print(f"  sorted_rows matches scalar under both strategies "
              f"-> {scalar_order}")

    print("\nAll columnar results match the scalar reference.")


if __name__ == "__main__":
    main()
