"""Plan a normalized ACES task as EveryQuery queries (``docs/TASK_TRANSLATOR.md`` §4–§6).

A :class:`Plan` is one label window, the nodes scored in it, the conditioning pairs fed before it, an
optional ratio-rule denominator, and the ledger steps that say how the planned quantity differs from
the requested ACES label. It contains no data: it is the same for every index row.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
from aces.types import ANY_EVENT_COLUMN, END_OF_RECORD_KEY
from aces_relaxations import NormalizedTaskConfig, PredicateExpr, last_link_target, predicate_expr
from aces_relaxations.constraint_simplification import ConstraintTarget, classify_constraint
from aces_relaxations.predicates import implication

from .vocab import END_CODE, EQVocabulary

EVENT_SENTINEL = -1.0  # EveryQuery's EVENT_BOUND_DURATION_SENTINEL
EXACT_NEVER = {(None, 0), (0, 0)}
EXACT_EVER = {(1, None)}
# ACES's built-in "any event" count (every code but MEDS_BIRTH). It is not a predicate, so no code set or
# ontology node stands for it.
EVERY_EVENT = frozenset({ANY_EVENT_COLUMN})


def step(name: str, kind: str, direction: str, detail: str) -> dict[str, str]:
    return {"name": name, "kind": kind, "direction": direction, "detail": detail}


def inclusive_days(days: float) -> float:
    """The next float32 above ``days``: an open EveryQuery end that still counts an event at exactly ``days``."""
    return float(np.nextafter(np.float32(days), np.float32(np.inf)))


@dataclass(frozen=True)
class Window:
    """An EveryQuery window: a start (delay or start event) and an end (duration or bound event)."""

    start_duration: float = 0.0
    start_event: str | None = None
    duration: float = EVENT_SENTINEL
    bound_event: str | None = None


@dataclass(frozen=True)
class Condition:
    """A conditioning pair fed before the scored window, with its forced answer."""

    window: Window
    node: str
    answer: bool
    source: str


@dataclass
class Plan:
    window: Window
    label_groups: tuple[tuple[str, ...], ...]
    conditions: tuple[Condition, ...] = ()
    denominator: tuple[str, ...] = ()
    steps: list[dict[str, str]] = field(default_factory=list)

    @property
    def final_nodes(self) -> tuple[str, ...]:
        nodes = [node for group in self.label_groups for node in group] + list(self.denominator)
        return tuple(dict.fromkeys(nodes))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> Plan:
        return cls(
            window=Window(**value["window"]),
            label_groups=tuple(tuple(group) for group in value["label_groups"]),
            conditions=tuple(
                Condition(Window(**c["window"]), c["node"], c["answer"], c["source"])
                for c in value["conditions"]
            ),
            denominator=tuple(value["denominator"]),
            steps=list(value["steps"]),
        )


class UnposableTask(ValueError):
    """The task cannot be asked of this model; the contract requires raising rather than guessing."""


class Planner:
    def __init__(
        self, normalized: NormalizedTaskConfig, vocab: EQVocabulary, max_conditions: int = 4
    ) -> None:
        self.cfg = normalized
        self.vocab = vocab
        self.max_conditions = max_conditions
        self.implies = implication(normalized)
        self.steps: list[dict[str, str]] = []
        self._resolved: dict[str, frozenset[str]] = {}

    # -- predicates --------------------------------------------------------------------------------
    def plain_leaves(self, name: str) -> frozenset[str]:
        if name not in self._resolved:
            resolution = self.vocab.resolve(self.cfg.plain_predicates[name])
            if resolution.straddling:
                self.steps.append(
                    step(
                        "value_bins",
                        "approximation",
                        "strengthening",
                        f"{name}: bins straddling the threshold excluded: {list(resolution.straddling)}",
                    )
                )
            for note in resolution.unsupported:
                self.steps.append(step("predicate_feature", "approximation", "unknown", f"{name}: {note}"))
            self._resolved[name] = resolution.leaves
        return self._resolved[name]

    def expr_leaves(self, expr: PredicateExpr) -> frozenset[str]:
        """Leaves of an ``or``-only expression (raises on ``and``)."""
        if expr.op == "leaf":
            return self.plain_leaves(expr.name)
        if expr.op == "and":
            raise UnposableTask(f"{expr} is a same-timestamp conjunction")
        return frozenset().union(*(self.expr_leaves(child) for child in expr.children))

    def predicate_leaves(self, name: str) -> frozenset[str]:
        if name in EVERY_EVENT:
            raise UnposableTask(f"{name} counts every event; no EveryQuery code or node stands for it")
        return self.expr_leaves(predicate_expr(self.cfg, name))

    def single_node(self, leaves: frozenset[str], role: str, what: str) -> str:
        nodes = self.vocab.cover(leaves)
        if len(nodes) == 1:
            return nodes[0]
        chosen = max(nodes, key=lambda node: (self.vocab.frequency(node), node))
        direction = "weakening" if role == "bound" else "unknown"
        self.steps.append(
            step(
                f"{role}_event_subset",
                "approximation",
                direction,
                f"{what} covers {list(nodes)}; EveryQuery takes one {role} event, so the most frequent, {chosen}, is used",
            )
        )
        return chosen

    # -- windows -----------------------------------------------------------------------------------
    def map_chain(self, edges, *, subtract: frozenset[str] = frozenset(), what: str) -> Window | None:
        """Map a branch's chain of edges onto one window, or ``None`` when it has no EveryQuery form."""
        if any(edge.is_end_rooted for edge in edges):
            return None
        *prefix, terminal = edges
        hops = [i for i, edge in enumerate(prefix) if not edge.is_temporal]
        if len(hops) > 1:
            return None
        start_duration, start_event, trailing = 0.0, None, 0.0
        if not hops:
            start_duration = float(sum(edge.days for edge in prefix))
        else:
            hop = prefix[hops[0]]
            if hop.event == END_OF_RECORD_KEY:
                return None
            leaves = self.predicate_leaves(hop.event)
            if not leaves:
                return None
            start_event = self.single_node(leaves, "start", f"{what}: start event {hop.event}")
            start_duration = EVENT_SENTINEL
            if hops[0] > 0:
                self.steps.append(
                    step(
                        "offset_before_start_event",
                        "approximation",
                        "unknown",
                        f"{what}: EveryQuery searches the start event from the prediction time, so the offset before it is dropped",
                    )
                )
            trailing = float(sum(edge.days for edge in prefix[hops[0] + 1 :]))
        if terminal.bound.left_inclusive:
            self.steps.append(
                step(
                    "inclusive_start",
                    "approximation",
                    "strengthening",
                    f"{what}: an event exactly at the window start is outside EveryQuery's open window",
                )
            )
        if terminal.is_temporal:
            days = terminal.days + trailing
            if trailing:
                self.steps.append(
                    step(
                        "merged_offset",
                        "approximation",
                        "weakening",
                        f"{what}: the {trailing:g}-day offset after the start event is merged into the window",
                    )
                )
            duration = inclusive_days(days) if terminal.bound.right_inclusive else float(np.float32(days))
            return Window(start_duration, start_event, duration, None)
        if trailing:
            self.steps.append(
                step(
                    "offset_after_start_event",
                    "approximation",
                    "unknown",
                    f"{what}: the {trailing:g}-day offset after the start event is dropped before an event bound",
                )
            )
        return Window(start_duration, start_event, EVENT_SENTINEL, self.bound_node(terminal, subtract, what))

    def bound_node(self, terminal, subtract: frozenset[str], what: str) -> str:
        if terminal.event == END_OF_RECORD_KEY:
            return END_CODE
        leaves = self.predicate_leaves(terminal.event)
        if terminal.bound.right_inclusive and leaves & subtract:
            leaves = leaves - subtract
            self.steps.append(
                step(
                    "competing_risk_bound",
                    "approximation",
                    "strengthening",
                    f"{what}: the counted codes are removed from the bound {terminal.event} (exact except when the "
                    "first counted event and the first remaining bound event share a timestamp)",
                )
            )
        elif terminal.bound.right_inclusive:
            self.steps.append(
                step(
                    "inclusive_event_end",
                    "approximation",
                    "strengthening",
                    f"{what}: events sharing the bound's timestamp are outside EveryQuery's open window",
                )
            )
        if not leaves:
            if not subtract:
                self.steps.append(
                    step(
                        "unmatched_bound",
                        "approximation",
                        "weakening",
                        f"{what}: bound {terminal.event} matches no code; the window runs to the end of the record",
                    )
                )
            return END_CODE
        return self.single_node(frozenset(leaves), "bound", f"{what}: bound {terminal.event}")

    # -- the task ----------------------------------------------------------------------------------
    def plan(self) -> Plan:
        label_branch = self.cfg.label_branch
        label_name = label_branch.terminal.label
        expr = predicate_expr(self.cfg, label_name)
        if expr.op == "and":
            groups = [self.expr_leaves(child) for child in expr.children]
            self.steps.append(
                step(
                    "same_timestamp_and",
                    "approximation",
                    "weakening",
                    f"{label_name} is a same-timestamp conjunction; asked as every part occurring in the window",
                )
            )
        else:
            groups = [self.expr_leaves(expr)]
        label_leaves = frozenset().union(*groups)
        if not all(groups):
            raise UnposableTask(f"label predicate {label_name} matches no EveryQuery code")

        window = self.map_chain(label_branch.edges, subtract=label_leaves, what="label window")
        if window is None:
            window = self.last_link_window(label_leaves)
        label_groups = tuple(self.vocab.cover(group) for group in groups)
        if any(len(group) > 1 for group in label_groups):
            self.steps.append(
                step(
                    "noisy_or",
                    "model_assumption",
                    "unknown",
                    f"{label_name} covers several nodes {[list(g) for g in label_groups]}; their window probabilities are "
                    "combined as independent (noisy-OR)",
                )
            )
        conditions, denominator = self.criteria(window, label_name, label_leaves)
        return Plan(window, label_groups, conditions, denominator, self.steps)

    def last_link_window(self, label_leaves: frozenset[str]) -> Window:
        target = last_link_target(self.cfg)
        self.steps.append(
            step(
                "last_link_target",
                "approximation",
                "unknown",
                f"the label branch has no single EveryQuery window; asked as {target.describe()} from the prediction time",
            )
        )
        if target.is_temporal:
            days = target.duration_days
            return Window(0.0, None, inclusive_days(days) if target.end_inclusive else days, None)
        if target.to_record_end:
            return Window(0.0, None, EVENT_SENTINEL, END_CODE)
        leaves = self.expr_leaves(target.bounding_event) - label_leaves
        node = self.single_node(leaves, "bound", "label window") if leaves else END_CODE
        return Window(0.0, None, EVENT_SENTINEL, node)

    def criteria(self, label_window: Window, label_name: str, label_leaves: frozenset[str]):
        conditions: list[Condition] = []
        denominator: tuple[str, ...] = ()
        for branch in self.cfg.criteria_branches:
            terminal = branch.terminal
            for predicate, constraint in terminal.constraints:
                what = f"criterion {terminal.name}: {predicate} {constraint}"
                mark = len(self.steps)

                def drop(reason: str, mark: int = mark, what: str = what) -> None:
                    # Steps recorded while mapping a criterion that is then dropped describe nothing asked.
                    del self.steps[mark:]
                    self.steps.append(
                        step("dropped_criterion", "approximation", "unknown", f"{what}: {reason}")
                    )

                target = classify_constraint(constraint)
                if target is ConstraintTarget.NULL:
                    drop("not ever/never")
                    continue
                if predicate in EVERY_EVENT:
                    # E.g. "the record continues after the prediction time". EveryQuery answers about one code
                    # or node, so there is nothing to force; the cohort rows all satisfy it anyway.
                    drop("it counts every event, and EveryQuery has no 'any event' node to force")
                    continue
                try:
                    leaves = self.predicate_leaves(predicate)
                except UnposableTask:
                    drop("same-timestamp conjunction")
                    continue
                if not leaves:
                    drop("no code matches")
                    continue
                try:
                    window = self.map_chain(branch.edges, subtract=leaves, what=what)
                except UnposableTask:  # a window bounded by "any event"
                    window = None
                if window is None:
                    drop("no window form")
                    continue
                nodes = self.vocab.cover(leaves)
                exact = constraint in (EXACT_NEVER if target is ConstraintTarget.NEVER else EXACT_EVER)
                direction = "exact" if exact else "weakening"
                # An exact criterion is a fact about every cohort row: conditioning on it changes no label.
                kind = "label_preserving" if exact else "approximation"
                if target is ConstraintTarget.NEVER:
                    conditions += [Condition(window, node, False, what) for node in nodes]
                    self.steps.append(
                        step("condition_never", kind, direction, f"{what}: forced NO on {list(nodes)}")
                    )
                elif len(nodes) == 1:
                    conditions.append(Condition(window, nodes[0], True, what))
                    self.steps.append(
                        step("condition_ever", kind, direction, f"{what}: forced YES on {nodes[0]}")
                    )
                # The label implies the criterion when every code it counts is one the criterion counts
                # (a low-sodium bin is a sodium bin), or when aces-relaxations proves it by predicate name.
                elif window == label_window and (
                    label_leaves <= leaves or self.implies(label_name, predicate)
                ):
                    denominator = nodes
                    self.steps.append(
                        step(
                            "ratio_rule",
                            "label_preserving",
                            direction,
                            f"{what}: the label implies it, so P(label | {predicate}) = P(label) / P({predicate}) over {list(nodes)}",
                        )
                    )
                else:
                    drop(f"'ever' over several nodes {list(nodes)} cannot be a forced answer")
        conditions = list(dict.fromkeys(conditions))
        if len(conditions) > self.max_conditions:
            conditions.sort(key=lambda c: not (self.vocab.closure.get(c.node, frozenset()) & label_leaves))
            for dropped in conditions[self.max_conditions :]:
                self.steps.append(
                    step(
                        "condition_budget",
                        "approximation",
                        "unknown",
                        f"{dropped.source}: {dropped.node} dropped (at most {self.max_conditions} conditions)",
                    )
                )
            conditions = conditions[: self.max_conditions]
        return tuple(conditions), denominator


def plan_task(normalized: NormalizedTaskConfig, vocab: EQVocabulary, max_conditions: int = 4) -> Plan:
    return Planner(normalized, vocab, max_conditions).plan()
