"""Time/memory benchmark: when per-batch key caches pay off.

Run with:  python3 -I -u benchmark/bench.py

Three regimes are measured for inner join and dedup under both strategies.
Every columnar result is validated against the scalar reference before
timing. Peak retained memory for the key caches is measured with
tracemalloc; timings use time.perf_counter and take the best of repeats.

The joins are deliberately low-selectivity: both sides reuse a small
vocabulary but only ~10% of right-side values match the left side, so the
output never explodes into a Cartesian product.
"""

import os
import sys
import time
import tracemalloc

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from collate import (
    COMMON_DIACRITICS,
    MarkInsensitiveCollation,
    StringBatch,
    deduplicate,
    scalar_deduplicate,
    scalar_inner_join,
    choose_strategy,
)
from collate.ops import KEYED, POINTWISE, build_key_cache, inner_join

COMBINING = sorted(COMMON_DIACRITICS)
RULE = MarkInsensitiveCollation()


def hot_words(distinct: int, prefix: str = "") -> list[str]:
    """A small vocabulary of short words carrying combining marks."""
    bases = ["a", "e", "i", "o", "u", "ca", "de", "fi", "lo", "ne"]
    return [
        prefix + bases[i % len(bases)] + chr(COMBINING[i % len(COMBINING)])
        + str(i // len(bases))
        for i in range(distinct)
    ]


def unique_words(n: int) -> list[str]:
    """One unique short string per row (all values distinct)."""
    return [f"w{i:07d}" + chr(COMBINING[i % len(COMBINING)]) for i in range(n)]


def make_hot_batches(rows: int, distinct: int):
    """Heavy code reuse on both sides, ~10% right-side match rate."""
    left_vocab = hot_words(distinct)
    right_only_vocab = hot_words(distinct, prefix="r")
    overlap = max(2, distinct // 10)
    left_vals = [left_vocab[i % distinct] for i in range(rows)]
    right_vals = [
        left_vocab[i % overlap] if i % 10 == 0
        else right_only_vocab[i % distinct]
        for i in range(rows)
    ]
    return StringBatch.from_values(left_vals), StringBatch.from_values(right_vals)


def make_unique_batches(rows: int):
    """All-unique columns; half of the right side matches left values."""
    half = rows // 2
    left_vals = unique_words(half)
    right_vals = left_vals[::2] + unique_words(half - half // 2)
    return StringBatch.from_values(left_vals), StringBatch.from_values(right_vals)


def time_it(fn, repeats: int) -> float:
    best = float("inf")
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - start)
    return best


def validate(left, right, left_vals, right_vals) -> int:
    expected_join = scalar_inner_join(left_vals, right_vals, RULE)
    for strategy in (KEYED, POINTWISE):
        got = inner_join(left, right, RULE, strategy)
        assert sorted(map(str, got)) == sorted(map(str, expected_join))
        assert deduplicate(left, RULE, strategy) == scalar_deduplicate(left_vals, RULE)
    return len(expected_join)


def run_regime(name: str, left: StringBatch, right: StringBatch,
               left_vals, right_vals, repeats: int, budget: int) -> None:
    pair_count = validate(left, right, left_vals, right_vals)
    decision = choose_strategy([left, right], budget_bytes=budget)

    keyed_join = time_it(lambda: inner_join(left, right, RULE, KEYED), repeats)
    point_join = time_it(lambda: inner_join(left, right, RULE, POINTWISE), repeats)
    keyed_dedup = time_it(lambda: deduplicate(left, RULE, KEYED), repeats)
    point_dedup = time_it(lambda: deduplicate(left, RULE, POINTWISE), repeats)

    tracemalloc.start()
    caches = [build_key_cache(left, RULE), build_key_cache(right, RULE)]
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    del caches

    total_rows = left.rows + right.rows
    total_distinct = left.cardinality + right.cardinality
    print(f"\n### {name}", flush=True)
    print(f"  rows={total_rows:,}  distinct={total_distinct:,}  "
          f"reuse={total_rows / total_distinct:6.1f}x  "
          f"join pairs={pair_count:,}", flush=True)
    print(f"  key-cache peak={peak / 1024:8.1f} KiB   budget={budget / 1024:8.1f} KiB",
          flush=True)
    print(f"  selector -> {decision.strategy}  ({decision.reason})", flush=True)
    print(f"  inner join : keyed {keyed_join * 1e3:8.2f} ms | "
          f"pointwise {point_join * 1e3:8.2f} ms | "
          f"speedup {point_join / keyed_join:5.2f}x", flush=True)
    print(f"  dedup      : keyed {keyed_dedup * 1e3:8.2f} ms | "
          f"pointwise {point_dedup * 1e3:8.2f} ms | "
          f"speedup {point_dedup / keyed_dedup:5.2f}x", flush=True)


def main() -> None:
    print("Collation under test:", RULE.name, flush=True)

    # Regime 1: tiny dictionaries, large batches -> heavy code reuse.
    left, right = make_hot_batches(rows=10_000, distinct=40)
    run_regime(
        "Regime 1: small dictionaries, large batches (keyed should win)",
        left, right, left.materialize(), right.materialize(),
        repeats=3, budget=16 * 1024 * 1024,
    )

    # Regime 2: one unique value per row, generous budget -> keyed still
    # picked, but the cache is large and the time advantage disappears.
    left, right = make_unique_batches(rows=12_000)
    run_regime(
        "Regime 2: all-unique values, generous budget (no reuse to amortize)",
        left, right, left.materialize(), right.materialize(),
        repeats=3, budget=64 * 1024 * 1024,
    )

    # Regime 3: same data, tight budget -> selector forces pointwise.
    run_regime(
        "Regime 3: all-unique values, tight budget (pointwise forced)",
        left, right, left.materialize(), right.materialize(),
        repeats=3, budget=64 * 1024,
    )

    print("\nAll regimes validated against the scalar reference.", flush=True)


if __name__ == "__main__":
    main()
