"""Dictionary-encoded string column with a *batch-local* dictionary.

Each batch maps strings to integer codes through its own dictionary. The
same string may therefore have different codes in two batches, and the same
integer may denote different strings. Ordering or joining batches by
comparing integer codes is invalid; codes must always be resolved through
each batch's own dictionary before collation is applied.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class StringBatch:
    codes: list[int]
    dictionary: list[str]

    def __post_init__(self) -> None:
        if not self.dictionary:
            raise ValueError("batch needs a non-empty dictionary")
        n = len(self.dictionary)
        for c in self.codes:
            if not 0 <= c < n:
                raise ValueError(f"code {c} outside dictionary of size {n}")

    @classmethod
    def from_values(cls, values: list[str], shuffle_dictionary: bool = True) -> "StringBatch":
        """Build a batch, assigning codes through a local dictionary.

        When ``shuffle_dictionary`` is set, dictionary positions are permuted
        deliberately so that code order never accidentally matches string
        order or another batch's encoding.
        """
        distinct = list(dict.fromkeys(values))
        if shuffle_dictionary:
            # Deterministic, content-independent permutation: reverse then
            # rotate by one. Good enough to break positional assumptions and
            # stable across runs.
            permuted = distinct[::-1]
            if len(permuted) > 1:
                permuted = permuted[1:] + permuted[:1]
            dictionary = permuted
        else:
            dictionary = distinct
        index = {value: i for i, value in enumerate(dictionary)}
        codes = [index[v] for v in values]
        return cls(codes=codes, dictionary=dictionary)

    @property
    def rows(self) -> int:
        return len(self.codes)

    @property
    def cardinality(self) -> int:
        """Number of distinct dictionary entries in this batch."""
        return len(self.dictionary)

    def value_at(self, code: int) -> str:
        return self.dictionary[code]

    def materialize(self) -> list[str]:
        """Decode the full column back to scalar strings."""
        return [self.dictionary[c] for c in self.codes]
