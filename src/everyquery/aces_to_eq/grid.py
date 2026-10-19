"""Write the EveryQuery ``QuerySeqSchema`` grid for a plan over the label-blind index.

No value written here depends on data after the prediction time: ``answers[:-1]`` and
``forced_answers[:-1]`` are the plan's required criterion answers, ``answers[-1]`` is a constant
placeholder (EveryQuery never reads it for scoring), and scorability only asks whether the subject has
an event at or before its prediction time.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl

from .plan import Plan

KEYS = ["subject_id", "prediction_time"]
GRID_SCHEMA = {
    "subject_id": pl.Int64,
    "prediction_time": pl.Datetime("us"),
    "queries": pl.List(pl.String),
    "durations": pl.List(pl.Float32),
    "answers": pl.List(pl.Boolean),
    "bound_events": pl.List(pl.String),
    "start_durations": pl.List(pl.Float32),
    "start_events": pl.List(pl.String),
    "forced_answers": pl.List(pl.Boolean),
}


def scorable_index(index: pl.DataFrame, meds_data_dir: Path) -> pl.DataFrame:
    """Add each row's ``split`` and whether EveryQuery can score it (a history exists at ``t₀``)."""
    firsts = []
    for split_dir in sorted(Path(meds_data_dir).iterdir()):
        files = (
            sorted(split_dir.rglob("*.parquet"))
            if split_dir.is_dir() and not split_dir.name.startswith(".")
            else []
        )
        if not files:
            continue
        frame = pl.scan_parquet(files).filter(pl.col("time").is_not_null())
        firsts.append(
            frame.group_by("subject_id")
            .agg(pl.col("time").min().alias("_first_time"))
            .with_columns(pl.lit(split_dir.name).alias("split"))
            .collect()
        )
    first = pl.concat(firsts)
    out = index.select(KEYS).join(first, on="subject_id", how="left")
    scored = pl.col("_first_time").is_not_null() & (pl.col("_first_time") <= pl.col("prediction_time"))
    return out.with_columns(scored.alias("scored")).drop("_first_time")


def grid_rows(plan: Plan, rows: pl.DataFrame) -> pl.DataFrame:
    """One grid row per (index row, scored node), all sharing the plan's conditioning prefix."""
    windows = [c.window for c in plan.conditions] + [plan.window]
    prefix = {
        "durations": [w.duration for w in windows],
        "bound_events": [w.bound_event for w in windows],
        "start_durations": [w.start_duration for w in windows],
        "start_events": [w.start_event for w in windows],
        "answers": [c.answer for c in plan.conditions] + [False],
        "forced_answers": [c.answer for c in plan.conditions] + [None],
    }
    conditions = [c.node for c in plan.conditions]
    per_node = pl.DataFrame(
        {"queries": [[*conditions, node] for node in plan.final_nodes]},
        schema={"queries": pl.List(pl.String)},
    )
    grid = rows.select(KEYS).join(per_node, how="cross")
    return (
        grid.with_columns(
            *(pl.lit(value, dtype=GRID_SCHEMA[name]).alias(name) for name, value in prefix.items())
        )
        .select(list(GRID_SCHEMA))
        .cast(GRID_SCHEMA)
    )


def write_grid(plan: Plan, index: pl.DataFrame, grid_root: Path) -> list[str]:
    """Write ``grid_root/{split}/0.parquet`` for the scorable rows; return the splits written."""
    splits = []
    for (split,), rows in index.filter(pl.col("scored")).group_by("split"):
        out = Path(grid_root) / split
        out.mkdir(parents=True, exist_ok=True)
        grid_rows(plan, rows).write_parquet(out / "0.parquet")
        splits.append(split)
    return sorted(splits)
