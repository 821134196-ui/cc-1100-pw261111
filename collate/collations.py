"""The two given collation rules.

Rule A (BinaryCollation): strings compare by their UTF-8 encoded byte
sequence, i.e. Unicode code-point order. No normalization.

Rule B (MarkInsensitiveCollation): the string is NFD-decomposed and the
*specified* set of combining marks (code points) is dropped before
comparison. Which marks are ignored is a parameter, so two instances of
this rule can disagree as well. Equality uses the transformed key; order is
the code-point order of the transformed string.

Both rules return bytes as comparison keys. Bytes are hashable, totally
ordered and directly represent the comparison space, which keeps the two
rules uniform.
"""

from __future__ import annotations

import unicodedata
from abc import ABC, abstractmethod

# Common European combining diacritics (NFD form).
COMMON_DIACRITICS = frozenset(
    {
        0x0300,  # combining grave accent
        0x0301,  # combining acute accent
        0x0302,  # combining circumflex
        0x0303,  # combining tilde
        0x0308,  # combining diaeresis
        0x030A,  # combining ring above
        0x030C,  # combining caron
        0x0327,  # combining cedilla
        0x030B,  # combining double acute
        0x0323,  # combining dot below
    }
)

# Small, explicit sets used by the demo fixtures.
ACUTE_ONLY = frozenset({0x0301})
ACUTE_GRAVE = frozenset({0x0301, 0x0300})


class Collation(ABC):
    """Abstract collation: every rule exposes a transform to comparison key."""

    name: str

    @abstractmethod
    def transform(self, value: str) -> bytes:
        """Return the ordered comparison key for one scalar string."""

    def equal(self, a: str, b: str) -> bool:
        return self.transform(a) == self.transform(b)

    def compare(self, a: str, b: str) -> int:
        ka, kb = self.transform(a), self.transform(b)
        if ka < kb:
            return -1
        if ka > kb:
            return 1
        return 0


class BinaryCollation(Collation):
    """Rule A: code-point order via UTF-8 bytes; marks are never ignored."""

    name = "binary"

    def transform(self, value: str) -> bytes:
        return value.encode("utf-8")


class MarkInsensitiveCollation(Collation):
    """Rule B: NFD-decompose and drop the *specified* combining marks."""

    def __init__(self, ignored_marks: frozenset[int] = COMMON_DIACRITICS):
        if not isinstance(ignored_marks, frozenset):
            ignored_marks = frozenset(ignored_marks)
        self.ignored_marks = ignored_marks
        # A short, stable label identifying the rule in reports.
        self.name = "ignore-marks(" + ",".join(
            "U+%04X" % cp for cp in sorted(ignored_marks)
        ) + ")"

    def transform(self, value: str) -> bytes:
        decomposed = unicodedata.normalize("NFD", value)
        kept = "".join(
            ch for ch in decomposed if ord(ch) not in self.ignored_marks
        )
        return kept.encode("utf-8")
