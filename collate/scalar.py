"""Scalar reference implementation operating on plain Python lists.

These functions intentionally know nothing about dictionaries, codes or
caches. They transform every scalar string on every touch and are the
ground truth that the columnar strategies are checked against.
"""

from __future__ import annotations

from .collations import Collation


def scalar_deduplicate(values: list[str], collation: Collation) -> list[str]:
    seen: set[bytes] = set()
    out: list[str] = []
    for value in values:
        key = collation.transform(value)
        if key not in seen:
            seen.add(key)
            out.append(value)
    return out


def scalar_sorted(values: list[str], collation: Collation) -> list[str]:
    return sorted(values, key=collation.transform)


def scalar_inner_join(
    left: list[str], right: list[str], collation: Collation
) -> list[tuple[str, str]]:
    buckets: dict[bytes, list[str]] = {}
    for value in left:
        buckets.setdefault(collation.transform(value), []).append(value)
    out: list[tuple[str, str]] = []
    for value in right:
        hit = buckets.get(collation.transform(value))
        if hit is not None:
            for left_value in hit:
                out.append((left_value, value))
    return out
