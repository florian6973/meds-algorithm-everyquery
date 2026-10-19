"""Resolve ACES plain predicates against an EveryQuery vocabulary and cover them with ontology nodes.

EveryQuery's base vocabulary is the tensorized cohort's ``metadata/codes.parquet``. Numeric values are
not codes there: ``EQ_process_data`` bins them, so a lab ``C`` becomes leaves ``C//value_[lo,hi)``. A
trained-with-ontology model also scores and conditions on *ancestor nodes* (``event_to_query_nodes``
maps every leaf to itself and each node it belongs to), and a node occurs whenever any of its leaves
does. See ``docs/TASK_TRANSLATOR.md`` §4.3.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import polars as pl

BIN_PATTERN = re.compile(r"^(?P<base>.*)//value_\[(?P<lo>[^,]+),(?P<hi>[^)]+)\)$")
END_CODE = "TIMELINE//END"


def split_bin(code: str) -> tuple[str, tuple[float, float] | None]:
    """``"C//value_[1.5,inf)"`` -> ``("C", (1.5, inf))``; a code without a value bin keeps no interval.

    >>> split_bin("LAB//NA//mEq/L//value_[133.5,135.9)")
    ('LAB//NA//mEq/L', (133.5, 135.9))
    >>> split_bin("MEDS_DEATH")
    ('MEDS_DEATH', None)
    """
    match = BIN_PATTERN.match(code)
    if match is None:
        return code, None
    return match["base"], (float(match["lo"]), float(match["hi"]))


@dataclass(frozen=True)
class Resolution:
    """The leaves a predicate matches, plus the bins it straddles (excluded, reported)."""

    leaves: frozenset[str]
    straddling: tuple[str, ...] = ()
    unsupported: tuple[str, ...] = ()


@dataclass
class EQVocabulary:
    """The codes and nodes a trained EveryQuery model can be asked about."""

    occurrences: dict[str, int]
    closure: dict[str, frozenset[str]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.closure:
            self.closure = {leaf: frozenset({leaf}) for leaf in self.occurrences}

    @classmethod
    def from_dirs(cls, cohort_dir: Path | str, ontology_dir: Path | str | None = None) -> EQVocabulary:
        codes = pl.read_parquet(Path(cohort_dir) / "metadata" / "codes.parquet")
        occurrences = {
            code: int(count or 0) for code, count in codes.select("code", "code/n_occurrences").iter_rows()
        }
        closure: dict[str, set[str]] = {}
        if ontology_dir is not None:
            pairs = pl.read_parquet(Path(ontology_dir) / "event_to_query_nodes.parquet")
            for leaf, node in pairs.select("event_code", "query_node").iter_rows():
                if leaf in occurrences:
                    closure.setdefault(node, set()).add(leaf)
        return cls(occurrences, {node: frozenset(leaves) for node, leaves in closure.items()})

    @property
    def leaves(self) -> frozenset[str]:
        return frozenset(self.occurrences)

    def frequency(self, node: str) -> int:
        return sum(self.occurrences.get(leaf, 0) for leaf in self.closure.get(node, ()))

    def resolve(self, predicate) -> Resolution:
        """The leaves an ACES ``PlainPredicateConfig`` matches.

        A leaf matches when its base code (value bin removed) matches the predicate's code. With value
        bounds, only bins lying wholly inside the predicate's interval are kept; straddling bins are
        excluded and returned so the caller can record them.
        """
        unsupported = []
        if getattr(predicate, "static", False):
            return Resolution(frozenset(), unsupported=("static predicate",))
        if getattr(predicate, "other_cols", None):
            unsupported.append(f"other_cols {sorted(predicate.other_cols)} ignored")
        matches_base = _code_matcher(predicate.code)
        bounded = predicate.value_min is not None or predicate.value_max is not None
        kept, straddling = set(), []
        for leaf in self.occurrences:
            base, interval = split_bin(leaf)
            if not matches_base(base):
                continue
            if not bounded:
                kept.add(leaf)
                continue
            if interval is None:
                continue  # ACES's value filter fails an event without a numeric value
            inside, overlaps = _interval_relation(interval, predicate)
            if inside:
                kept.add(leaf)
            elif overlaps:
                straddling.append(leaf)
        return Resolution(frozenset(kept), tuple(sorted(straddling)), tuple(unsupported))

    def cover(self, leaves: Iterable[str]) -> tuple[str, ...]:
        """Disjoint, maximal nodes whose leaves exactly make up ``leaves`` (sorted by name).

        >>> vocab = EQVocabulary(
        ...     {"ICU//A": 1, "ICU//B": 2, "DEATH": 3},
        ...     {"ICU//A": frozenset({"ICU//A"}), "ICU//B": frozenset({"ICU//B"}),
        ...      "ICU": frozenset({"ICU//A", "ICU//B"}), "DEATH": frozenset({"DEATH"})},
        ... )
        >>> vocab.cover({"ICU//A", "ICU//B", "DEATH"})
        ('DEATH', 'ICU')
        >>> vocab.cover({"ICU//A"})
        ('ICU//A',)
        """
        target = frozenset(leaves)
        candidates = [node for node, members in self.closure.items() if members and members <= target]
        # Widest first; among nodes with the same leaves, the most specific (deepest) one, which stays the
        # predicate's own code when another unit or source is later added under the shallower ancestor.
        candidates.sort(key=lambda node: (-len(self.closure[node]), -node.count("//"), node))
        covered: set[str] = set()
        chosen = []
        for node in candidates:
            members = self.closure[node]
            if members & covered:
                continue
            chosen.append(node)
            covered |= members
        missing = target - covered
        if missing:  # pragma: no cover - every leaf is its own node
            raise ValueError(f"leaves without a node: {sorted(missing)}")
        return tuple(sorted(chosen))


def _code_matcher(code):
    if isinstance(code, str):
        return lambda base: base == code
    if isinstance(code, dict) and set(code) == {"regex"}:
        pattern = re.compile(code["regex"])
        return lambda base: pattern.search(base) is not None
    if isinstance(code, dict) and set(code) == {"any"}:
        options = set(code["any"])
        return lambda base: base in options
    raise ValueError(f"unsupported ACES code specification {code!r}")


def _interval_relation(interval: tuple[float, float], predicate) -> tuple[bool, bool]:
    """Whether bin ``[lo, hi)`` lies wholly inside the predicate's value range, and whether it overlaps it."""
    lo, hi = interval
    vmin, vmax = predicate.value_min, predicate.value_max
    min_inclusive = True if predicate.value_min_inclusive is None else predicate.value_min_inclusive
    max_inclusive = True if predicate.value_max_inclusive is None else predicate.value_max_inclusive
    lower_ok = vmin is None or lo > vmin or (lo == vmin and min_inclusive)
    upper_ok = vmax is None or hi <= vmax
    inside = lower_ok and upper_ok
    above_min = vmin is None or hi > vmin
    below_max = vmax is None or lo < vmax or (lo == vmax and max_inclusive)
    return inside, above_min and below_max
