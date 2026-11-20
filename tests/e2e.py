"""Algorithm-owned profile execution and fitted-feature inspection adapters."""

import os
from collections.abc import Mapping
from pathlib import Path

from meds_algorithm.conformance.signal import add_split_canaries
from meds_algorithm.conformance.types import E2EResult, MEDSDevRun

from everyquery.config import EveryQueryConfig, SamplerConfig

TASKS = Path(__file__).parent / "tasks"
DEFAULT_TASK = TASKS / "mortality_in_icu_first_24h.yaml"
DEFAULT_PREDICATES = TASKS / "predicates.yaml"
STEPS = ("preprocess_data", "pretrain", "predict_zero_shot_direct")

# Laptop-scale settings, also deterministic on CPU. The production defaults are EveryQuery's own
# (EveryQueryConfig() changes none of them).
TINY = EveryQueryConfig(
    min_subjects_per_code=2,
    min_events_per_subject=1,
    sampler=SamplerConfig(
        num_training_examples=6000,
        num_bounds=5,
        duration_min=0.5,
        duration_max=10,
        start_duration_min=0.5,
        start_duration_max=3,
        eventbound_fraction=0.5,
        eventstart_fraction=0.2,
        prediction_time_start_fraction=0.4,
        min_prediction_times_per_subject=1,
        max_workers=1,
    ),
    train_config="_demo_train_conditional_multitask_ar",
    train_overrides=(
        "trainer.max_epochs=5",
        "trainer.accelerator=cpu",
        # The demo config validates on 2 batches after every training batch and keeps the checkpoint
        # with the lowest of those hundreds of noisy losses, which is often an unlearned early model
        # (observed: AUROC 0.43 vs 0.72 on identical runs). Validate the whole tuning split once per
        # epoch instead: 3/3 repeats reached AUROC 0.70-0.73, and the run is ~3x faster.
        "trainer.limit_val_batches=1.0",
        "trainer.val_check_interval=1.0",
        "trainer.check_val_every_n_epoch=1",
        "datamodule.batch_size=32",
        "datamodule.config.max_seq_len=128",
        "lightning_module.optimizer.lr=0.002",
    ),
    device="cpu",
)

_CACHE: dict[tuple, E2EResult] = {}


def extract_labels(criteria: Path, predicates: Path, meds_dir: Path, labels_dir: Path) -> Path:
    """The upstream cohort: ACES run on each split, as MEDS-DEV's ``meds-dev-task`` would."""
    import polars as pl
    from aces.config import TaskExtractorConfig
    from aces_relaxations import extract

    task = TaskExtractorConfig.load(Path(criteria), Path(predicates))
    for split_dir in sorted(p for p in (Path(meds_dir) / "data").iterdir() if p.is_dir()):
        data = pl.concat([pl.read_parquet(p) for p in sorted(split_dir.rglob("*.parquet"))])
        out = Path(labels_dir) / split_dir.name
        out.mkdir(parents=True, exist_ok=True)
        extract(task, data).write_parquet(out / "0.parquet")
    return Path(labels_dir)


def run_e2e(tmp_path, *, profile: str, **inputs):
    """Run the three steps through the typed runner; ``external_*`` inputs override the synthetic fixture.

    Every step gets the run's seed and the same laptop-scale configuration, in fresh output directories
    below ``tmp_path``. Results are cached per input set for the session: pretraining is the slow part, and
    callers that pass the same inputs only read the artifacts.
    """
    from everyquery.everyquery import create_repository

    from .synthetic_ehr import build_icu_dataset

    key = (profile, *sorted((k, str(v)) for k, v in inputs.items()))
    if key in _CACHE:
        return _CACHE[key]

    tmp_path = Path(tmp_path)
    tmp_path.mkdir(parents=True, exist_ok=True)
    seed = int(inputs.get("seed", 0))
    criteria = Path(inputs.get("external_task_criteria_file", DEFAULT_TASK))
    predicates = Path(inputs.get("external_predicates_file", DEFAULT_PREDICATES))
    canaries: dict[str, str] = {}
    if inputs.get("external_meds_dir"):
        meds = Path(inputs["external_meds_dir"])  # never modified: it may be shared (the MIMIC-IV demo)
    else:
        meds = build_icu_dataset(tmp_path / "meds", signal=inputs.get("synthetic_signal", True))
        canaries = add_split_canaries(meds)
    labels = Path(
        inputs.get("external_labels_dir") or extract_labels(criteria, predicates, meds, tmp_path / "labels")
    )
    index = Path(inputs.get("external_index_dir") or labels)
    evaluation_labels = Path(inputs.get("external_evaluation_labels_dir") or labels)
    splits = list(inputs.get("splits", ["held_out"]))

    config_file = TINY.save(tmp_path / "config.json")
    common = {"config_file": str(config_file), "seed": seed}
    artifacts = {step: tmp_path / step for step in STEPS}
    repository = create_repository()
    repository.run(
        "preprocess_data",
        {
            "external_meds_dir": str(meds),
            "external_predicates_file": str(predicates),
            "output_data_dir": str(artifacts["preprocess_data"]),
            **common,
        },
        profile=profile,
    )
    repository.run(
        "pretrain",
        {
            "input_data_dir": str(artifacts["preprocess_data"]),
            "output_pretrained_algorithm_dir": str(artifacts["pretrain"]),
            **common,
        },
        profile=profile,
    )
    repository.run(
        "predict_zero_shot_direct",
        {
            "input_data_dir": str(artifacts["preprocess_data"]),
            "input_pretrained_algorithm_dir": str(artifacts["pretrain"]),
            "external_index_dir": str(index),
            "splits": splits,
            "external_task_criteria_file": str(criteria),
            "external_predicates_file": str(predicates),
            "external_evaluation_labels_dir": str(evaluation_labels),
            "output_predictions_dir": str(artifacts["predict_zero_shot_direct"]),
            **common,
        },
        profile=profile,
    )
    result = E2EResult(
        artifacts=artifacts,
        labels_dir=labels,
        splits=splits,
        inputs={
            "seed": seed,
            "external_meds_dir": meds,
            "external_labels_dir": labels,
            "external_index_dir": index,
            "external_evaluation_labels_dir": evaluation_labels,
            "external_task_criteria_file": criteria,
            "external_predicates_file": predicates,
        },
        canaries=canaries,
    )
    _CACHE[key] = result
    return result


def fitted_codes(artifacts: Mapping[str, Path]) -> set[str]:
    """Every code EveryQuery fitted a statistic for, read from the preprocess_data artifact.

    - ``cohort/metadata/codes.parquet``: the tensorized vocabulary (after the frequency filter) and the
      value-bin codes;
    - ``intermediate/metadata/codes.parquet``: MEDS-Transforms' code counts and quantile metadata;
    - ``ontology/ontology_vocab.parquet``: leaves plus the ontology nodes built from them.

    A canary from a tuning or held-out subject must appear in none of them (SPEC section 2.1).
    """
    import polars as pl

    data = Path(artifacts["preprocess_data"])
    codes: set[str] = set()
    for path, column in (
        (data / "cohort" / "metadata" / "codes.parquet", "code"),
        (data / "intermediate" / "metadata" / "codes.parquet", "code"),
        (data / "ontology" / "ontology_vocab.parquet", "node_name"),
    ):
        if path.is_file():
            codes |= set(pl.read_parquet(path, columns=[column])[column].drop_nulls().to_list())
    # The value-binned leaves carry the fitted bin edges in their names; their base codes are fitted too.
    codes |= {code.split("//value_[", 1)[0] for code in codes}
    return codes


def prepare_meds_dev_run(meds_dev, tmp_path, *, profile: str):
    """MEDS-DEV runs the registered ``model.yaml`` on the synthetic cohort.

    The task reaches ``model.yaml`` as ``{task_criteria_path}``; the laptop-scale configuration reaches the
    three commands through ``EVERYQUERY_ARGS`` (see ``algorithms/zero_shot_direct/model.yaml``).
    """
    from .synthetic_ehr import build_icu_dataset

    tmp_path = Path(tmp_path)
    dataset = build_icu_dataset(tmp_path / "dataset")
    labels_dir = extract_labels(DEFAULT_TASK, DEFAULT_PREDICATES, dataset, tmp_path / "labels")
    output_dir = tmp_path / "meds-dev-output"
    os.environ["EVERYQUERY_ARGS"] = f"config_file={TINY.save(tmp_path / 'config.json')}"
    args = [
        f"dataset_dir={dataset}",
        f"labels_dir={labels_dir}",
        f"output_dir={output_dir}",
        f"predicates_path={DEFAULT_PREDICATES}",
        f"task_criteria_path={DEFAULT_TASK}",
        "dataset_name=synthetic_icu",
        "task_name=mortality_in_icu",
        "dataset_type=full",
        "mode=full",
        "do_overwrite=true",
    ]
    predictions_dir = output_dir / "synthetic_icu" / "mortality_in_icu" / "predict" / "predictions"
    return MEDSDevRun(args=args, predictions_dir=predictions_dir, labels_dir=labels_dir, splits=["held_out"])
