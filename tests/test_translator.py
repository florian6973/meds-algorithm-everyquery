"""The ACES -> EveryQuery translator, checked against ACES itself (docs/TASK_TRANSLATOR.md §8)."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import polars as pl
import pytest
import yaml
from aces.config import TaskExtractorConfig
from aces_relaxations import extract

from everyquery.aces_to_eq import EQVocabulary, Plan, UnposableTask, Window, decode, encode_task, write_grid
from everyquery.aces_to_eq.grid import grid_rows
from everyquery.aces_to_eq.oracle import oracle_answers
from everyquery.aces_to_eq.rebase import rebase_on_prediction_time

from .e2e import DEFAULT_PREDICATES, TASKS, TINY
from .synthetic_ehr import build_icu_dataset

MORTALITY = TASKS / "mortality_in_icu_first_24h.yaml"
HYPONATREMIA = TASKS / "hyponatremia_first_24h.yaml"
# MEDS-DEV's standard layout: a trigger-rooted window ending exactly at the prediction time, the label
# window starting at its end. Refused before 0.1.2.
IN_HOSPITAL = TASKS / "mortality_in_hospital_first_24h_of_icu.yaml"
HYPONATREMIA_STAY = TASKS / "hyponatremia_until_discharge_after_24h.yaml"
KEYS = ["subject_id", "prediction_time"]


@pytest.fixture(scope="module")
def meds(tmp_path_factory) -> Path:
    return build_icu_dataset(tmp_path_factory.mktemp("meds"))


@pytest.fixture(scope="module")
def raw_events(meds) -> pl.DataFrame:
    return pl.concat([pl.read_parquet(p) for p in sorted((meds / "data").rglob("*.parquet"))])


@pytest.fixture(scope="module")
def data_dir(meds, tmp_path_factory) -> Path:
    """The real preprocess_data artifact: EveryQuery's vocabulary, value bins, and ontology."""
    from everyquery.everyquery import create_repository

    root = tmp_path_factory.mktemp("preprocessed")
    out = root / "data"
    create_repository().run(
        "preprocess_data",
        {
            "external_meds_dir": str(meds),
            "output_data_dir": str(out),
            "config_file": str(TINY.save(root / "config.json")),
        },
    )
    return out


@pytest.fixture(scope="module")
def vocab(data_dir) -> EQVocabulary:
    return EQVocabulary.from_dirs(data_dir / "cohort", data_dir / "ontology")


@pytest.fixture(scope="module")
def eq_events(data_dir) -> pl.DataFrame:
    """What EveryQuery labels against: the binned, filtered MEDS events."""
    files = sorted((data_dir / "intermediate" / "data").glob("*/**/*.parquet"))
    return pl.concat([pl.read_parquet(p, columns=["subject_id", "time", "code"]) for p in files])


def aces_labels(criteria: Path, events: pl.DataFrame, predicates: Path = DEFAULT_PREDICATES) -> pl.DataFrame:
    return extract(TaskExtractorConfig.load(criteria, predicates), events)


@pytest.mark.parametrize(
    "task",
    [MORTALITY, HYPONATREMIA, IN_HOSPITAL, HYPONATREMIA_STAY],
    ids=["mortality", "hyponatremia", "in_hospital_of_icu", "hyponatremia_until_discharge"],
)
def test_rebase_preserves_every_label_on_the_original_cohort(task, raw_events, tmp_path):
    rebased, steps = rebase_on_prediction_time(yaml.safe_load(task.read_text()))
    assert steps and all(s["direction"] == "exact" for s in steps)
    rebased_file = tmp_path / "rebased.yaml"
    rebased_file.write_text(yaml.safe_dump(rebased))

    original = aces_labels(task, raw_events)
    after = aces_labels(rebased_file, raw_events)
    assert original.height > 20 and original["boolean_value"].n_unique() == 2
    joined = original.join(after, on=KEYS, how="left", suffix="_rebased")
    assert joined["boolean_value_rebased"].null_count() == 0, (
        "the rebased task must extract every original row"
    )
    assert (joined["boolean_value"] == joined["boolean_value_rebased"]).all()


def test_mortality_plan_is_the_design_worked_example(vocab, tmp_path):
    plan = encode_task(MORTALITY, DEFAULT_PREDICATES, vocab, tmp_path)
    assert plan.window == Window(
        start_duration=1.0, start_event=None, duration=-1.0, bound_event="ICU_DISCHARGE"
    )
    assert plan.label_groups == (("MEDS_DEATH",),)
    assert {(c.node, c.answer) for c in plan.conditions} == {
        ("ICU_ADMISSION", False),
        ("ICU_DISCHARGE", False),
        ("MEDS_DEATH", False),
    }
    # (t0, t0 + 1d], inclusive end: the next float32 above one day
    assert [c.window.duration for c in plan.conditions] == pytest.approx([1.0] * 3)
    assert all(c.window.duration > 1.0 for c in plan.conditions)
    assert plan.denominator == ()
    names = [s["name"] for s in plan.steps]
    assert names[:2] == ["rebase_on_prediction_time", "normalize"]
    assert "competing_risk_bound" in names


def test_mortality_plan_agrees_with_aces_and_its_conditions_are_facts(vocab, raw_events, eq_events, tmp_path):
    """Every construct this plan uses is claimed exact up to timestamp ties, which this cohort has none of."""
    plan = encode_task(MORTALITY, DEFAULT_PREDICATES, vocab, tmp_path)
    checked = oracle_answers(plan, eq_events, aces_labels(MORTALITY, raw_events), vocab)
    assert checked["conditions_hold"].all(), "a forced answer must be the truth on every cohort row"
    assert (checked["oracle_label"] == checked["boolean_value"]).all()


def test_hyponatremia_uses_the_ratio_rule_and_only_loses_straddling_positives(
    vocab, raw_events, eq_events, tmp_path
):
    plan = encode_task(HYPONATREMIA, DEFAULT_PREDICATES, vocab, tmp_path)
    assert plan.denominator == ("LAB//NA//mEq/L", "LAB//NA_POC//mEq/L")
    assert all(node.startswith(("LAB//NA//", "LAB//NA_POC//")) for node in plan.label_groups[0])
    assert all(float(node.rsplit(",", 1)[1].rstrip(")")) <= 135 for node in plan.label_groups[0])
    assert any(s["name"] == "value_bins" and s["direction"] == "strengthening" for s in plan.steps)
    assert any(s["name"] == "ratio_rule" for s in plan.steps)

    checked = oracle_answers(plan, eq_events, aces_labels(HYPONATREMIA, raw_events), vocab)
    assert checked["conditions_hold"].all()
    assert checked["oracle_denominator"].all(), "every cohort row has a sodium in the window (the criterion)"
    # strengthening: the plan's positives are a subset of ACES's
    assert not (checked["oracle_label"] & ~checked["boolean_value"]).any()
    # How much the excluded bin costs depends on where values sit relative to it: 96/136 positives kept
    # on this cohort, whose high-risk sodium is centred at 131 mEq/L, just under the 133.8-135.9 bin.
    assert checked["oracle_label"].sum() >= 0.5 * checked["boolean_value"].sum()


def test_regex_family_and_value_bins_resolve_to_nodes(vocab, tmp_path):
    task = TaskExtractorConfig.load(MORTALITY, DEFAULT_PREDICATES)
    discharge = vocab.resolve(task.plain_predicates["icu_discharge"])
    assert sorted(discharge.leaves) == ["ICU_DISCHARGE//MICU", "ICU_DISCHARGE//SICU"]
    assert vocab.cover(discharge.leaves) == ("ICU_DISCHARGE",)


def test_a_label_matching_no_code_is_rejected(vocab, tmp_path):
    predicates = yaml.safe_load(DEFAULT_PREDICATES.read_text())
    predicates["predicates"]["death"] = {"code": "NOT_IN_THIS_DATASET"}
    criteria = yaml.safe_load(MORTALITY.read_text())
    criteria["predicates"].pop("death")
    (tmp_path / "p.yaml").write_text(yaml.safe_dump(predicates))
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(criteria))
    with pytest.raises(UnposableTask, match="matches no EveryQuery code"):
        encode_task(tmp_path / "c.yaml", tmp_path / "p.yaml", vocab, tmp_path / "work")


def test_grid_is_label_blind(vocab, tmp_path):
    plan = encode_task(MORTALITY, DEFAULT_PREDICATES, vocab, tmp_path)
    index = pl.DataFrame(
        {
            "subject_id": [1, 2],
            "prediction_time": [datetime(2020, 1, 1), datetime(2020, 1, 2)],
            "split": ["held_out", "held_out"],
            "scored": [True, True],
        }
    )
    grid = grid_rows(plan, index)
    assert grid["answers"].list.last().not_().all(), "answers[-1] is a constant placeholder"
    assert grid["forced_answers"].list.last().is_null().all()
    assert (
        grid["answers"].list.head(len(plan.conditions))
        == grid["forced_answers"].list.head(len(plan.conditions))
    ).all()
    with_labels = index.with_columns(pl.Series("boolean_value", [True, False]))
    assert grid_rows(plan, with_labels).equals(grid), "no grid value may depend on a label"
    assert write_grid(plan, index, tmp_path / "grid") == ["held_out"]


def test_decode_combines_nodes_applies_the_ratio_and_declares_fallback():
    plan = Plan(Window(), label_groups=(("A", "B"),), denominator=("S",))
    t = datetime(2020, 1, 1)
    raw = pl.DataFrame(
        {
            "subject_id": [1, 1, 1],
            "prediction_time": [t, t, t],
            "target_code": ["A", "B", "S"],
            "prob": [0.2, 0.5, 0.8],
        }
    )
    index = pl.DataFrame({"subject_id": [1, 2], "prediction_time": [t, t], "scored": [True, False]})
    decoded = decode(plan, raw, index).sort("subject_id")
    expected = (1 - 0.8 * 0.5) / 0.8
    assert decoded["predicted_boolean_probability"].to_list() == pytest.approx([expected, expected])
    assert decoded["eq_scored"].to_list() == [True, False]


@pytest.mark.parametrize("task", [IN_HOSPITAL, HYPONATREMIA_STAY], ids=["in_hospital_of_icu", "hyponatremia_stay"])
def test_a_window_ending_at_the_prediction_time_is_repointed_not_refused(task, vocab, tmp_path):
    raw = yaml.safe_load(task.read_text())
    assert raw["windows"]["target"]["start"] == "in_stay.end"
    rebased, steps = rebase_on_prediction_time(raw)
    assert rebased["windows"]["target"]["start"] == "input.end"
    assert rebased["windows"]["in_stay"] == raw["windows"]["in_stay"], "the window itself is untouched"
    assert [s["direction"] for s in steps] == ["exact"]
    assert "target.start: in_stay.end -> input.end" in steps[0]["detail"]
    plan = encode_task(task, DEFAULT_PREDICATES, vocab, tmp_path)
    assert [s["name"] for s in plan.steps][:2] == ["rebase_on_prediction_time", "normalize"]


def test_in_hospital_mortality_plan_agrees_with_aces(vocab, raw_events, eq_events, tmp_path):
    plan = encode_task(IN_HOSPITAL, DEFAULT_PREDICATES, vocab, tmp_path)
    checked = oracle_answers(plan, eq_events, aces_labels(IN_HOSPITAL, raw_events), vocab)
    assert checked.height > 0
    assert checked["conditions_hold"].all()
    assert (checked["oracle_label"] == checked["boolean_value"]).all()


def test_a_window_ending_before_the_prediction_time_still_refuses_a_label_hanging_off_it(vocab, tmp_path):
    """A label window starting before the prediction time is genuinely not future-only."""
    raw = yaml.safe_load(IN_HOSPITAL.read_text())
    raw["windows"]["in_stay"]["end"] = "start + 12h"
    task = tmp_path / "early.yaml"
    task.write_text(yaml.safe_dump(raw, sort_keys=False))
    with pytest.raises(UnposableTask, match="not posable"):
        encode_task(task, DEFAULT_PREDICATES, vocab, tmp_path / "work")



def test_any_event_criteria_are_dropped_not_crashed_on(vocab, tmp_path):
    """ACES's built-in ``_ANY_EVENT`` is not a predicate. MEDS-DEV's FoMoH tasks require it before the prediction
    time (record history) and after it (the record continues), and planning raised ``KeyError: '_ANY_EVENT'``.

    The target here is a fixed 30 days, as in FoMoH: with an event-bounded target the bound itself already proves
    a later event, and normalization removes the follow-up criterion before planning.
    """
    raw = yaml.safe_load(MORTALITY.read_text())
    raw["windows"]["target"]["end"] = "start + 30d"
    base = tmp_path / "base.yaml"
    base.write_text(yaml.safe_dump(raw, sort_keys=False))
    raw["windows"]["history"] = {
        "start": None,
        "end": "input.end - 730d",
        "start_inclusive": True,
        "end_inclusive": True,
        "has": {"_ANY_EVENT": "(1, None)"},
    }
    raw["windows"]["follow_up"] = {
        "start": "input.end",
        "end": None,
        "start_inclusive": False,
        "end_inclusive": True,
        "has": {"_ANY_EVENT": "(1, None)"},
    }
    task = tmp_path / "any_event.yaml"
    task.write_text(yaml.safe_dump(raw, sort_keys=False))

    plan = encode_task(task, DEFAULT_PREDICATES, vocab, tmp_path / "work")
    reference = encode_task(base, DEFAULT_PREDICATES, vocab, tmp_path / "ref")
    # The pre-prediction window is upstream cohort selection; the follow-up one leaves one dropped criterion and
    # changes nothing else.
    assert (plan.window, plan.label_groups, plan.conditions, plan.denominator) == (
        reference.window,
        reference.label_groups,
        reference.conditions,
        reference.denominator,
    )
    added = [s for s in plan.steps if s not in reference.steps]
    assert [s["name"] for s in added] == ["dropped_criterion"]
    assert "_ANY_EVENT (1, None)" in added[0]["detail"] and "every event" in added[0]["detail"]
