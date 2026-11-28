"""Columnar dedup / inner-join / sort under either strategy.

Two execution strategies are offered for every operation:

* ``keyed``    -- resolve each batch's local codes once, build a comparison
                  key for every *dictionary entry*, then operate on cached
                  keys. The transform (NFD + mark filtering) is paid once per
                  distinct value, not once per row.
* ``pointwise`` -- never hold a per-batch key cache; resolve each row's code
                  and transform it on demand. No cache memory, but repeated
                  values pay the transform repeatedly.

Integer codes are never compared across batches: they always pass through
the owning batch's dictionary and the collation first.
"""

from __future__ import annotations

from .collations import Collation
from .column import StringBatch

KEYED = "keyed"
POINTWISE = "pointwise"
_STRATEGIES = (KEYED, POINTWISE)


def _check_strategy(strategy: str) -> None:
    if strategy not in _STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r}, expected one of {_STRATEGIES}")


def build_key_cache(batch: StringBatch, collation: Collation) -> dict[int, bytes]:
    """Precompute the comparison key of every dictionary entry in a batch."""
    return {
        code: collation.transform(value)
        for code, value in enumerate(batch.dictionary)
    }


def key_cache_bytes(cache: dict[int, bytes]) -> int:
    """Rough retained size of a key cache: dict slots plus the key bytes."""
    # dict overhead ~ 8 bytes/entry for the table; count the byte payloads
    # plus a small per-entry bookkeeping allowance. This is a model, not a
    # heap profiler -- tracemalloc is used in the benchmark for real numbers.
    return len(cache) * (8 + 32) + sum(len(key) for key in cache.values())


def deduplicate(batch: StringBatch, collation: Collation, strategy: str = KEYED) -> list[str]:
    """Distinct decoded values of the batch under the collation, in first-seen order."""
    _check_strategy(strategy)
    seen: set[bytes] = set()
    out: list[str] = []

    if strategy == KEYED:
        cache = build_key_cache(batch, collation)
        for code in batch.codes:
            key = cache[code]
            if key not in seen:
                seen.add(key)
                out.append(batch.dictionary[code])
        return out

    for code in batch.codes:
        value = batch.dictionary[code]
        key = collation.transform(value)
        if key not in seen:
            seen.add(key)
            out.append(value)
    return out


def sorted_rows(batch: StringBatch, collation: Collation, strategy: str = KEYED) -> list[str]:
    """All rows sorted by the collation's comparison key (stable)."""
    _check_strategy(strategy)
    if strategy == KEYED:
        cache = build_key_cache(batch, collation)
        order = sorted(range(batch.rows), key=lambda i: cache[batch.codes[i]])
    else:
        order = sorted(
            range(batch.rows),
            key=lambda i: collation.transform(batch.dictionary[batch.codes[i]]),
        )
    return [batch.dictionary[batch.codes[i]] for i in order]


def inner_join(
    left: StringBatch,
    right: StringBatch,
    collation: Collation,
    strategy: str = KEYED,
) -> list[tuple[str, str]]:
    """Hash inner join on collation equality.

    Returns one ``(left_value, right_value)`` pair per matching row pair.
    Codes from the two batches are never compared directly.
    """
    _check_strategy(strategy)

    if strategy == KEYED:
        left_cache = build_key_cache(left, collation)
        right_cache = build_key_cache(right, collation)
        # Build side: one bucket per distinct left key. Rows go into buckets
        # one per row (matching scalar semantics, so duplicate rows keep their
        # multiplicity); the cache only avoids re-transforming reused codes.
        # Distinct spellings that share a key -- e.g. precomposed vs combining
        # forms under a mark-insensitive rule -- land in the same bucket.
        buckets: dict[bytes, list[str]] = {}
        for code in left.codes:
            key = left_cache[code]
            buckets.setdefault(key, []).append(left.dictionary[code])
        out: list[tuple[str, str]] = []
        for code in right.codes:
            key = right_cache[code]
            hit = buckets.get(key)
            if hit is not None:
                right_value = right.dictionary[code]
                for left_value in hit:
                    out.append((left_value, right_value))
        return out

    # Pointwise: transform every row as it is touched, cache nothing.
    buckets = {}
    for code in left.codes:
        value = left.dictionary[code]
        key = collation.transform(value)
        buckets.setdefault(key, []).append(value)
    out = []
    for code in right.codes:
        value = right.dictionary[code]
        key = collation.transform(value)
        hit = buckets.get(key)
        if hit is not None:
            for left_value in hit:
                out.append((left_value, value))
    return out
