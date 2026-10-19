"""Evaluate a plan's windows with EveryQuery's semantics on MEDS events (for tests and audits).

This reads the future: it is the ground truth a plan *means*, used to check the translator against
ACES, never a model input. The window rule is EveryQuery's (``docs/MULTITASK.md`` §1.2): a start delay
or the first start event strictly after ``t₀``; an end at ``start + duration`` or the first bound event
strictly after the start; both endpoints open; a missing start event leaves the window empty.
"""

from __future__ import annotations

import bisect
from collections import defaultdict
from datetime import datetime, timedelta

import polars as pl

from .plan import Plan, Window
from .vocab import EQVocabulary

_FAR = datetime.max


class Timeline:
    """Per-subject sorted occurrence times of every node."""

    def __init__(self, events: pl.DataFrame, vocab: EQVocabulary) -> None:
        nodes_of = defaultdict(list)
        for node, leaves in vocab.closure.items():
            for leaf in leaves:
                nodes_of[leaf].append(node)
        self.times: dict[tuple[int, str], list[datetime]] = defaultdict(list)
        for subject_id, time, code in (
            events.filter(pl.col("time").is_not_null()).select("subject_id", "time", "code").iter_rows()
        ):
            for node in nodes_of.get(code, ()):
                self.times[(subject_id, node)].append(time)
        for times in self.times.values():
            times.sort()

    def first_after(self, subject_id: int, node: str, time: datetime) -> datetime | None:
        times = self.times.get((subject_id, node), [])
        position = bisect.bisect_right(times, time)
        return times[position] if position < len(times) else None

    def occurs(self, subject_id: int, node: str, start: datetime, end: datetime) -> bool:
        first = self.first_after(subject_id, node, start)
        return first is not None and first < end

    def bounds(self, subject_id: int, t0: datetime, window: Window) -> tuple[datetime, datetime] | None:
        if window.start_event is not None:
            start = self.first_after(subject_id, window.start_event, t0)
            if start is None:
                return None
        else:
            start = t0 + timedelta(days=window.start_duration)
        if window.bound_event is not None:
            end = self.first_after(subject_id, window.bound_event, start) or _FAR
        else:
            end = start + timedelta(days=window.duration)
        return start, end

    def answer(self, subject_id: int, t0: datetime, window: Window, node: str) -> bool:
        bounds = self.bounds(subject_id, t0, window)
        return bounds is not None and self.occurs(subject_id, node, *bounds)


def oracle_answers(
    plan: Plan, events: pl.DataFrame, index: pl.DataFrame, vocab: EQVocabulary
) -> pl.DataFrame:
    """Per row: the plan's label (all groups occur) and whether every condition's forced answer is true."""
    timeline = Timeline(events, vocab)
    labels, conditions_hold, denominators = [], [], []
    for subject_id, t0 in index.select("subject_id", "prediction_time").iter_rows():
        labels.append(
            all(
                any(timeline.answer(subject_id, t0, plan.window, node) for node in group)
                for group in plan.label_groups
            )
        )
        denominators.append(
            any(timeline.answer(subject_id, t0, plan.window, node) for node in plan.denominator)
            if plan.denominator
            else None
        )
        conditions_hold.append(
            all(timeline.answer(subject_id, t0, c.window, c.node) == c.answer for c in plan.conditions)
        )
    return index.with_columns(
        pl.Series("oracle_label", labels, dtype=pl.Boolean),
        pl.Series("oracle_denominator", denominators, dtype=pl.Boolean),
        pl.Series("conditions_hold", conditions_hold, dtype=pl.Boolean),
    )
