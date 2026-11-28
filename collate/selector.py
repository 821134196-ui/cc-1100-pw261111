"""Adaptive choice between a per-batch comparison-key cache and pointwise compare.

Rule of thumb encoded here:

* The keyed strategy pays the transform once per **distinct** value, while
  pointwise pays it once per **row**. When codes are reused heavily (small
  dictionary, large batches), precomputing keys per batch wins.
* When every row carries a unique value, both strategies transform the same
  number of strings, but keyed additionally retains one key per distinct
  value for the whole operation. If that retained cache exceeds the budget,
  pointwise is chosen.

The selector only decides; callers still run :mod:`collate.ops` and can
override the choice explicitly.
"""

from __future__ import annotations

from dataclasses import dataclass

from .column import StringBatch
from .ops import KEYED, POINTWISE, key_cache_bytes


def estimated_key_size(avg_key_bytes: int = 24) -> int:
    # byte object overhead (33B on CPython) + payload, rounded.
    return 33 + max(avg_key_bytes, 1)


@dataclass
class StrategyDecision:
    strategy: str
    distinct_total: int
    rows_total: int
    estimated_cache_bytes: int
    budget_bytes: int
    reuse_factor: float
    reason: str


def choose_strategy(
    batches: list[StringBatch],
    budget_bytes: int = 16 * 1024 * 1024,
    avg_key_bytes: int = 24,
) -> StrategyDecision:
    """Pick ``keyed`` or ``pointwise`` for a set of batches participating together."""
    distinct_total = sum(b.cardinality for b in batches)
    rows_total = sum(b.rows for b in batches)
    estimated_cache_bytes = distinct_total * estimated_key_size(avg_key_bytes)
    reuse_factor = rows_total / distinct_total if distinct_total else 1.0
    modeled = key_cache_bytes({i: b"x" * avg_key_bytes for i in range(distinct_total)})

    if estimated_cache_bytes <= budget_bytes:
        if reuse_factor >= 1.5:
            reason = (
                f"key reuse {reuse_factor:.1f}x and cache "
                f"~{estimated_cache_bytes}B within {budget_bytes}B budget: "
                "amortize the transform with a per-batch key cache"
            )
        else:
            reason = (
                f"cache ~{estimated_cache_bytes}B fits (model {modeled}B) and reuse is "
                f"{reuse_factor:.1f}x: keyed costs no extra transforms"
            )
        return StrategyDecision(
            KEYED, distinct_total, rows_total, estimated_cache_bytes,
            budget_bytes, reuse_factor, reason,
        )

    reason = (
        f"estimated cache ~{estimated_cache_bytes}B exceeds {budget_bytes}B budget "
        f"(model {modeled}B), reuse only {reuse_factor:.1f}x: skip the cache and "
        "compare pointwise"
    )
    return StrategyDecision(
        POINTWISE, distinct_total, rows_total, estimated_cache_bytes,
        budget_bytes, reuse_factor, reason,
    )
