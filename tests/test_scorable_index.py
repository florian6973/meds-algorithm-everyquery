"""``scorable_index``: each index row's split, and whether the subject has history at the prediction time.

On MIMIC-IV this step held ~27 GB in every task's predict job: it grouped every subject's events, of every
split, train included, in memory, for an index of a few thousand tuning/held-out subjects. It now reads only
``subject_id`` and ``time``, keeps only the index's subjects, and runs on the streaming engine.
"""

from __future__ import annotations

import datetime as dt

import polars as pl

from everyquery.aces_to_eq.grid import _first_event_times, scorable_index

T = dt.datetime


def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        rows,
        schema={"subject_id": pl.Int64, "time": pl.Datetime("us"), "code": pl.String, "numeric_value": pl.Float32},
        orient="row",
    ).write_parquet(path)


def _meds(root):
    _write(
        root / "train" / "0.parquet",
        [(1, T(2100, 1, 1), "A", None), (1, None, "MEDS_BIRTH", None), (9, T(2090, 1, 1), "A", None)],
    )
    _write(root / "tuning" / "0.parquet", [(2, None, "MEDS_BIRTH", None), (2, T(2100, 5, 1), "B", 1.0)])
    _write(root / "held_out" / "0.parquet", [(3, T(2100, 3, 1), "A", None), (3, T(2100, 2, 1), "C", None)])
    _write(root / "held_out" / "nested" / "1.parquet", [(4, T(2100, 1, 1), "A", None)])
    (root / ".hidden").mkdir()
    _write(root / ".hidden" / "0.parquet", [(3, T(1900, 1, 1), "A", None)])
    return root


def test_rows_get_their_split_and_history_flag(tmp_path):
    meds = _meds(tmp_path / "data")
    index = pl.DataFrame(
        {
            "subject_id": [2, 2, 3, 3, 4, 5, 1],
            "prediction_time": [
                T(2100, 4, 1),  # before subject 2's first timed event
                T(2100, 5, 1),  # exactly at it
                T(2100, 2, 1),  # subject 3's first event is the later-written one
                T(2100, 1, 15),
                T(2100, 6, 1),  # nested shard
                T(2100, 6, 1),  # not in the data
                T(2100, 6, 1),  # train subject: flagged with its split, so the caller can refuse it
            ],
            "boolean_value": [True] * 7,
        },
        schema_overrides={"prediction_time": pl.Datetime("us")},
    )
    out = scorable_index(index, meds)
    assert out.columns == ["subject_id", "prediction_time", "split", "scored"]
    assert out.select("subject_id", "prediction_time").equals(index.select("subject_id", "prediction_time"))
    assert out["split"].to_list() == ["tuning", "tuning", "held_out", "held_out", "held_out", None, "train"]
    assert out["scored"].to_list() == [False, True, True, False, True, False, True]


def test_an_empty_index_needs_no_data(tmp_path):
    index = pl.DataFrame(schema={"subject_id": pl.Int64, "prediction_time": pl.Datetime("us")})
    out = scorable_index(index, _meds(tmp_path / "data"))
    assert out.height == 0
    assert out.columns == ["subject_id", "prediction_time", "split", "scored"]


def test_the_scan_reads_two_columns_and_only_the_index_subjects(tmp_path):
    meds = _meds(tmp_path / "data")
    files = sorted((meds / "train").rglob("*.parquet"))
    query = _first_event_times(files, pl.Series("subject_id", [2, 3], dtype=pl.Int64))
    plan = query.explain(engine="streaming")
    assert "2/4 COLUMNS" in plan or "PROJECT 2/4" in plan, plan
    assert "is_in" in plan, plan
    assert query.collect(engine="streaming").height == 0
