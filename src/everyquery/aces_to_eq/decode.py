"""EveryQuery's per-node window probabilities -> one probability per index row (``docs/TASK_TRANSLATOR.md`` §6)."""

from __future__ import annotations

import polars as pl

from .grid import KEYS
from .plan import Plan

PROBABILITY = "predicted_boolean_probability"


def _noisy_or(raw: pl.DataFrame, nodes: tuple[str, ...], name: str) -> pl.DataFrame:
    return (
        raw.filter(pl.col("target_code").is_in(list(nodes)))
        .group_by(KEYS)
        .agg((1 - (1 - pl.col("prob").cast(pl.Float64)).product()).alias(name), pl.len().alias(f"{name}_n"))
    )


def decode(plan: Plan, raw: pl.DataFrame, index: pl.DataFrame) -> pl.DataFrame:
    """Combine ``raw`` (``subject_id, prediction_time, target_code, prob``) into one probability per row.

    Rows EveryQuery could not score get the mean probability of the scored rows (0.5 if none); the
    returned ``eq_scored`` column says which rows those are.
    """
    scored = index.filter(pl.col("scored")).select(KEYS)
    out = scored
    for position, group in enumerate(plan.label_groups):
        part = _noisy_or(raw, group, f"_g{position}")
        out = out.join(part, on=KEYS, how="left")
        missing = out.filter(pl.col(f"_g{position}_n") != len(group))
        if missing.height:
            raise ValueError(f"{missing.height} scored rows lack EveryQuery outputs for {group}")
    label = pl.lit(1.0)
    for position in range(len(plan.label_groups)):
        label = label * pl.col(f"_g{position}")
    out = out.with_columns(label.alias("_label"))
    if plan.denominator:
        out = out.join(_noisy_or(raw, plan.denominator, "_den"), on=KEYS, how="left")
        ratio = (
            pl.when(pl.col("_den") > 0).then(pl.col("_label") / pl.col("_den")).otherwise(pl.col("_label"))
        )
        out = out.with_columns(ratio.clip(0.0, 1.0).alias("_label"))
    out = out.select(*KEYS, pl.col("_label").alias(PROBABILITY))

    fallback = float(out[PROBABILITY].mean()) if out.height else 0.5
    return (
        index.select(KEYS)
        .join(out, on=KEYS, how="left")
        .with_columns(
            pl.col(PROBABILITY).is_not_null().alias("eq_scored"),
            pl.col(PROBABILITY).fill_null(fallback),
        )
    )
