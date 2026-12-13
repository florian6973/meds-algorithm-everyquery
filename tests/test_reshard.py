"""``n_subjects_per_shard``: EveryQuery's re-sharding pipeline, with a smaller shard size.

EveryQuery fixes the re-sharding at 10,000 subjects per shard. On an event-dense dataset that is a few
hundred million events per shard, and every MEDS-Transforms stage and pretraining's labeling hold one whole
shard. These tests check that the configured size reaches the shards, and that ``EQ_process_data`` then
tensorizes the re-sharded data instead of re-sharding it again.
"""

from __future__ import annotations

import math

import polars as pl
import pytest

from everyquery.config import EveryQueryConfig
from everyquery.everyquery import _bin, _reshard_with_shard_size, _run

from .synthetic_ehr import build_icu_dataset

FILTERS = {"MIN_SUBJECTS_PER_CODE": "2", "MIN_EVENTS_PER_SUBJECT": "1"}


def test_shard_size_needs_resharding():
    with pytest.raises(ValueError, match="needs do_reshard"):
        EveryQueryConfig(n_subjects_per_shard=100).validate()
    with pytest.raises(ValueError, match="positive"):
        EveryQueryConfig(do_reshard=True, n_subjects_per_shard=0).validate()
    EveryQueryConfig(do_reshard=True, n_subjects_per_shard=100).validate()


def test_the_configured_shard_size_reaches_the_shards_and_eq_process_data_keeps_them(tmp_path):
    n_per_split = (120, 40, 50)
    size = 25
    meds = build_icu_dataset(tmp_path / "meds", n_per_split=n_per_split)
    staging = tmp_path / "staging"
    staging.mkdir()

    _reshard_with_shard_size(meds, staging, size, FILTERS)

    data = staging / "intermediate" / "data"
    for split, n in zip(("train", "tuning", "held_out"), n_per_split, strict=True):
        shards = sorted((data / split).glob("*.parquet"))
        assert len(shards) == math.ceil(n / size), (split, [s.name for s in shards])
        per_shard = [pl.read_parquet(s, columns=["subject_id"])["subject_id"].n_unique() for s in shards]
        assert max(per_shard) <= size
    assert (staging / "intermediate" / ".done").exists()

    before = {p.relative_to(data): p.stat().st_mtime_ns for p in data.rglob("*.parquet")}
    _run(
        [
            _bin("EQ_process_data"),
            f"input_dir={meds}",
            f"intermediate_dir={staging / 'intermediate'}",
            f"output_dir={staging / 'cohort'}",
            "do_reshard=true",
        ],
        cwd=staging,
        env=FILTERS,
    )
    after = {p.relative_to(data): p.stat().st_mtime_ns for p in data.rglob("*.parquet")}
    assert after == before, "EQ_process_data re-ran the re-sharding pipeline"
    assert (staging / "cohort" / ".done").exists()
