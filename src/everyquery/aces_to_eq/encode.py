"""TaskSpec -> rebased, normalized ACES task -> :class:`~.plan.Plan`, with the ledger steps on the way."""

from __future__ import annotations

from pathlib import Path

import yaml
from aces.config import TaskExtractorConfig
from aces_relaxations import degeneracies, normalize

from .plan import Plan, UnposableTask, plan_task, step
from .rebase import rebase_on_prediction_time
from .vocab import EQVocabulary

QUERY_LANGUAGE = "EveryQuery: P(code or ontology node occurs in one open window | history, forced answers about earlier windows)"


def load_task(criteria_file: Path, predicates_file: Path | None, workdir: Path):
    """Load the ACES task, apply the rebase pre-pass, and write the rebased criteria next to the plan."""
    raw = yaml.safe_load(Path(criteria_file).read_text())
    rebased, steps = rebase_on_prediction_time(raw)
    workdir.mkdir(parents=True, exist_ok=True)
    rebased_file = workdir / "rebased_task.yaml"
    rebased_file.write_text(yaml.safe_dump(rebased, sort_keys=False))
    original = TaskExtractorConfig.load(Path(criteria_file), predicates_file)
    return original, TaskExtractorConfig.load(rebased_file, predicates_file), steps


def encode_task(
    criteria_file: Path,
    predicates_file: Path | None,
    vocab: EQVocabulary,
    workdir: Path,
    max_conditions: int = 4,
) -> Plan:
    """Plan an ACES task for EveryQuery, raising :class:`UnposableTask` when it cannot be posed."""
    original, rebased, steps = load_task(criteria_file, predicates_file, workdir)
    findings = degeneracies(original)
    if findings:
        raise UnposableTask(f"degenerate task: {[str(finding) for finding in findings]}")
    try:
        normalized = normalize(rebased, allow_end_rooted=True)
    except ValueError as error:
        raise UnposableTask(f"not posable from the prediction time: {error}") from error
    steps.append(
        step(
            "normalize",
            "label_preserving",
            "exact",
            "re-rooted at the prediction time; pre-prediction windows only select the (upstream) cohort",
        )
    )
    plan = plan_task(normalized, vocab, max_conditions)
    plan.steps[:0] = steps
    return plan


def decoded_quantity(plan: Plan) -> str:
    groups = " AND ".join("any of " + "/".join(group) for group in plan.label_groups)
    window = plan.window
    start = (
        f"t0 + {window.start_duration:g}d"
        if window.start_event is None
        else f"next {window.start_event} after t0"
    )
    end = f"+{window.duration:g}d" if window.bound_event is None else f"next {window.bound_event}"
    given = "; ".join(f"{c.node}={'YES' if c.answer else 'NO'}" for c in plan.conditions) or "history only"
    quantity = f"P({groups} in ({start}, {end}) | {given})"
    if plan.denominator:
        quantity += f" / P(any of {'/'.join(plan.denominator)} in the same window | {given})"
    return quantity
