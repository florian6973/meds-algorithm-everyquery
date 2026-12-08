"""Re-anchor trigger-rooted temporal windows on the prediction time (``docs/TASK_TRANSLATOR.md`` §4.1).

MEDS-DEV tasks anchor criteria windows at the trigger (``gap: start: trigger, end: start + 48h``) while
the prediction time is ``trigger + 24h``. aces-relaxations then either rejects the task (the label hangs
off such a window) or drops the window as pre-prediction cohort selection, losing its future half. On
every row the original configuration extracts, this rewrite gives the same label: a window ``(trigger,
trigger + L]`` with ``L > Δ`` becomes ``(t₀, t₀ + (L − Δ)]`` with the same end, keeping only *never*
constraints, which hold over every part of the window on a cohort row.

A window ``(trigger, trigger + Δ]`` that ends exactly at the prediction time is MEDS-DEV's standard layout
(``in_stay: start: trigger, end: start + 24h`` next to ``input: end: trigger + 24h``, with the label window
starting at ``in_stay.end``). It lies wholly before the prediction time and stays as it is (upstream cohort
selection), but every other window that starts or ends at its end is re-pointed at the prediction-time node:
the two are the same timestamp on every row, by construction, so no label changes. Without this the label
hangs off a node the future-only check cannot place after the prediction time, and the task is refused.
"""

from __future__ import annotations

import copy
import re
from datetime import timedelta
from typing import Any

from aces.utils import parse_timedelta
from aces_relaxations.branches import render_timedelta

STEP = "rebase_on_prediction_time"
_OFFSET = re.compile(r"^\s*(trigger|start)\s*\+\s*(.+?)\s*$")


def _offset(expr: Any, anchor: str) -> timedelta | None:
    if not isinstance(expr, str):
        return None
    match = _OFFSET.match(expr)
    if match is None or match[1] != anchor:
        return None
    return parse_timedelta(match[2])


def _is_trigger(expr: Any) -> bool:
    return isinstance(expr, str) and expr.strip() == "trigger"


def _parse_constraint(value: Any) -> tuple[int | None, int | None]:
    lo, hi = (part.strip() for part in str(value).strip("() ").split(","))
    return (None if lo == "None" else int(lo), None if hi == "None" else int(hi))


def prediction_offset(window: dict[str, Any]) -> timedelta | None:
    """``Δ`` when the prediction time is ``trigger + Δ`` through this (index) window, else ``None``."""
    side = window.get("index_timestamp")
    start, end = window.get("start"), window.get("end")
    if side == "end":
        if (delta := _offset(end, "trigger")) is not None:
            return delta
        if _is_trigger(start):
            return _offset(end, "start")
    if side == "start":
        if _is_trigger(start):
            return timedelta(0)
        return _offset(start, "trigger")
    return None


def _repoint_end(windows: dict[str, Any], name: str, node: str, length: timedelta) -> list[dict[str, Any]]:
    """Re-point references to ``<name>.end`` (which is ``trigger + Δ``, the prediction time) at ``node``."""
    pattern = re.compile(rf"^{re.escape(name)}\.end(?![\w.])")
    moved = []
    for other_name, other in windows.items():
        for side in ("start", "end"):
            value = other.get(side)
            if isinstance(value, str) and pattern.match(value.strip()):
                other[side] = pattern.sub(node, value.strip())
                moved.append(f"{other_name}.{side}")
    if not moved:
        return []
    detail = (
        f"{name}: (trigger, trigger + {render_timedelta(length)}] ends at the prediction time; "
        f"{', '.join(moved)}: {name}.end -> {node}"
    )
    return [{"name": STEP, "kind": "label_preserving", "direction": "exact", "detail": detail}]


def rebase_on_prediction_time(criteria: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Return the rewritten raw criteria and one ledger step per rewritten window.

    Examples:
        >>> criteria = {"trigger": "adm", "windows": {
        ...     "input": {"start": None, "end": "trigger + 24h", "start_inclusive": True,
        ...               "end_inclusive": True, "index_timestamp": "end"},
        ...     "gap": {"start": "trigger", "end": "start + 48h", "start_inclusive": False,
        ...             "end_inclusive": True, "has": {"death": "(None, 0)", "lab": "(1, None)"}},
        ...     "target": {"start": "gap.end", "end": "start + 1d", "start_inclusive": False,
        ...                "end_inclusive": True, "label": "death"}}}
        >>> rebased, steps = rebase_on_prediction_time(criteria)
        >>> rebased["windows"]["gap"]
        {'start': 'input.end', 'end': 'start + 1 day', 'start_inclusive': False, 'end_inclusive': True, 'has': {'death': '(None, 0)'}}
        >>> steps[0]["direction"], rebased["windows"]["target"]["start"]
        ('exact', 'gap.end')
    """
    windows = criteria.get("windows") or {}
    indexed = [(name, window) for name, window in windows.items() if window.get("index_timestamp")]
    if len(indexed) != 1:
        return criteria, []
    index_name, index_window = indexed[0]
    delta = prediction_offset(index_window)
    if delta is None:
        return criteria, []
    node = f"{index_name}.{index_window['index_timestamp']}"

    rebased = copy.deepcopy(criteria)
    steps = []
    for name, window in rebased["windows"].items():
        if name == index_name or window.get("label") or not _is_trigger(window.get("start")):
            continue
        length = _offset(window.get("end"), "start")
        if length is not None and length == delta:
            steps.extend(_repoint_end(rebased["windows"], name, node, length))
            continue
        if length is None or length < delta:
            continue
        kept, dropped = {}, []
        for predicate, constraint in (window.get("has") or {}).items():
            _, hi = _parse_constraint(constraint)
            (kept.__setitem__(predicate, constraint) if hi == 0 else dropped.append(predicate))
        new_window = {
            "start": node,
            "end": f"start + {render_timedelta(length - delta)}",
            "start_inclusive": False,
            "end_inclusive": window.get("end_inclusive", True),
        }
        if kept:
            new_window["has"] = kept
        rebased["windows"][name] = new_window
        detail = f"{name}: (trigger, trigger + {render_timedelta(length)}] -> ({node}, {node} + {render_timedelta(length - delta)}]"
        if dropped:
            detail += f"; constraints only checkable over the whole window dropped: {sorted(dropped)}"
        steps.append({"name": STEP, "kind": "label_preserving", "direction": "exact", "detail": detail})
    return rebased, steps
