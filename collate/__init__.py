"""Columnar string comparison with two pluggable collation rules.

Modules:
    collations  -- the two given collation rules
    column      -- dictionary-encoded string batch (local codes + local dictionary)
    ops         -- columnar dedup / inner join / sort, keyed or pointwise
    scalar      -- scalar reference implementation on plain Python lists
    selector    -- adaptive choice between per-batch key cache and pointwise compare
"""

from .collations import (
    ACUTE_GRAVE,
    ACUTE_ONLY,
    BinaryCollation,
    Collation,
    COMMON_DIACRITICS,
    MarkInsensitiveCollation,
)
from .column import StringBatch
from .ops import deduplicate, inner_join, sorted_rows
from .scalar import scalar_deduplicate, scalar_inner_join, scalar_sorted
from .selector import choose_strategy

__all__ = [
    "ACUTE_GRAVE",
    "ACUTE_ONLY",
    "BinaryCollation",
    "Collation",
    "COMMON_DIACRITICS",
    "MarkInsensitiveCollation",
    "StringBatch",
    "deduplicate",
    "inner_join",
    "sorted_rows",
    "scalar_deduplicate",
    "scalar_inner_join",
    "scalar_sorted",
    "choose_strategy",
]
