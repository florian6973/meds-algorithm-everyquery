"""A small synthetic ICU cohort in MEDS form, shaped like the MEDS-DEV MIMIC-IV tasks.

Every subject has a birth, background visits, one hospital stay containing one ICU stay, sodium labs
with numeric values during the ICU stay, and either an ICU death or an ICU then hospital discharge.
A hidden risk state shows in the history (the ``RISK//HIGH`` marker, lower sodium, higher heart rate)
and, with ``signal=True``, raises the probability of ICU death. With ``signal=False`` death is drawn
independently of everything recorded, so no model can predict it: the negative control.

ICU admissions and discharges come from two care units, so ACES regex predicates such as
``^ICU_DISCHARGE//.*`` resolve to a code family (an ontology node in EveryQuery).
"""

from __future__ import annotations

import json
import random
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl

RISK_CODE = "RISK//HIGH"
BACKGROUND_CODES = [f"DX//{index}" for index in range(8)]
CARE_UNITS = ["MICU", "SICU"]
# Two sources of the same lab, as MIMIC-IV has (chartevents and labevents sodium).
SODIUM_CODES = ("LAB//NA//mEq/L", "LAB//NA_POC//mEq/L")
HR_CODE = "VITAL//HR//bpm"
POTASSIUM_CODE = "LAB//K//mEq/L"  # another lab, so the ontology node LAB is wider than sodium
SPLITS = ("train", "tuning", "held_out")


def build_icu_dataset(
    root: Path,
    *,
    n_per_split: tuple[int, int, int] = (300, 80, 160),
    seed: int = 0,
    signal: bool = True,
) -> Path:
    """Write the cohort under ``root`` (``data/{split}/0.parquet`` and ``metadata/``) and return it."""
    root = Path(root)
    rng = random.Random(seed)
    subject_splits = []
    subject_id = 1
    for split, size in zip(SPLITS, n_per_split, strict=True):
        events = []
        for _ in range(size):
            events.extend(_subject(rng, subject_id, signal))
            subject_splits.append({"subject_id": subject_id, "split": split})
            subject_id += 1
        out = root / "data" / split
        out.mkdir(parents=True, exist_ok=True)
        (
            pl.DataFrame(events, schema_overrides={"numeric_value": pl.Float32})
            .with_columns(pl.col("subject_id").cast(pl.Int64), pl.col("time").cast(pl.Datetime("us")))
            .sort("subject_id", "time", nulls_last=False)
            .write_parquet(out / "0.parquet")
        )
    metadata = root / "metadata"
    metadata.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(subject_splits, schema={"subject_id": pl.Int64, "split": pl.String}).write_parquet(
        metadata / "subject_splits.parquet"
    )
    pl.DataFrame(
        {
            "code": [RISK_CODE, *SODIUM_CODES, POTASSIUM_CODE, HR_CODE, *BACKGROUND_CODES],
            "description": None,
            "parent_codes": None,
        },
        schema={"code": pl.String, "description": pl.String, "parent_codes": pl.List(pl.String)},
    ).write_parquet(metadata / "codes.parquet")
    (metadata / "dataset.json").write_text(
        json.dumps({"dataset_name": "synthetic_icu", "dataset_version": "1", "meds_version": "0.4.1"})
    )
    return root


def _subject(rng: random.Random, subject_id: int, signal: bool) -> list[dict]:
    def event(time, code, value=None):
        return {"subject_id": subject_id, "time": time, "code": code, "numeric_value": value}

    birth = datetime(1940, 1, 1) + timedelta(days=rng.randrange(365 * 40))
    out = [event(birth, "MEDS_BIRTH")]
    high_risk = rng.random() < 0.5
    visit = datetime(2015, 1, 1) + timedelta(days=rng.randrange(365 * 3))
    for _ in range(rng.randint(3, 6)):
        visit += timedelta(days=rng.randint(10, 120))
        out.append(event(visit, rng.choice(BACKGROUND_CODES)))
        out.append(event(visit + timedelta(minutes=5), HR_CODE, rng.gauss(80, 10)))
    if high_risk:
        out.append(event(visit + timedelta(hours=1), RISK_CODE))

    # The history (marker, sodium, heart rate) always follows high_risk. Death does only with signal=True;
    # with signal=False it is drawn independently of everything recorded, the negative control.
    risky = high_risk
    hospital_in = visit + timedelta(days=rng.randint(5, 60))
    out.append(event(hospital_in, "HOSPITAL_ADMISSION//EMERGENCY"))
    unit = rng.choice(CARE_UNITS)
    icu_in = hospital_in + timedelta(hours=rng.randint(2, 30))
    out.append(event(icu_in, f"ICU_ADMISSION//{unit}"))
    stay_hours = rng.randint(30, 160)
    dies = rng.random() < ((0.6 if risky else 0.1) if signal else 0.35)
    death_at = icu_in + timedelta(hours=rng.randint(49, max(50, stay_hours))) if dies else None
    end = death_at or icu_in + timedelta(hours=stay_hours)
    sodium_mean = 131 if risky else 141
    t = icu_in + timedelta(hours=2)
    while t < end:
        out.append(event(t, rng.choice(SODIUM_CODES), rng.gauss(sodium_mean, 4)))
        out.append(event(t + timedelta(minutes=1), HR_CODE, rng.gauss(95 if risky else 80, 12)))
        out.append(event(t + timedelta(minutes=2), POTASSIUM_CODE, rng.gauss(4.1, 0.4)))
        t += timedelta(hours=rng.randint(6, 14))
    if dies:
        out.append(event(death_at, "MEDS_DEATH"))
    else:
        out.append(event(end, f"ICU_DISCHARGE//{unit}"))
        out.append(event(end + timedelta(hours=rng.randint(12, 72)), "HOSPITAL_DISCHARGE//HOME"))
    return out
