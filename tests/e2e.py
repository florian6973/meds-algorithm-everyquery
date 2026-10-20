"""Model-owned profile adapters plus shared MEDS-DEV MIMIC demo provisioning."""

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class E2EResult:
    """Artifacts plus the requested evaluation index used to verify prediction keys."""

    artifacts: Mapping[str, Path]
    labels_dir: Path
    splits: Sequence[str]
    # The external inputs passed to the commands. Zero-shot profiles MUST include external_task_criteria_file
    # (and external_predicates_file when used) so tests can check which task each artifact answers.
    inputs: Mapping[str, Any] = field(default_factory=dict)
    # The exact arguments the run passed to `predict`. The label-blindness check reruns `predict` with them
    # on an index whose label columns are removed.
    predict_arguments: Mapping[str, Any] | None = None
    # The codes `tests.signal.add_split_canaries` placed in tuning and held-out subjects of the fixture.
    canaries: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class MEDSDevRun:
    """MEDS-DEV invocation plus the evaluation index its predictions must cover."""

    args: Sequence[str]
    predictions_dir: Path
    labels_dir: Path
    splits: Sequence[str]


TASKS = Path(__file__).parent / "tasks"
DEFAULT_TASK = TASKS / "mortality_in_icu_first_24h.yaml"
DEFAULT_PREDICATES = TASKS / "predicates.yaml"

# Laptop-scale settings. The production defaults are EveryQuery's own (commands.py, SAMPLER_KEYS).
TINY = {
    "preprocess_data": {"min_subjects_per_code": 2, "min_events_per_subject": 1},
    "pretrain": {
        "train_config": "_demo_train_conditional_multitask_ar",
        "num_training_examples": 6000,
        "num_bounds": 5,
        "duration_min": 0.5,
        "duration_max": 10,
        "start_duration_min": 0.5,
        "start_duration_max": 3,
        "eventbound_fraction": 0.5,
        "eventstart_fraction": 0.2,
        "prediction_time_start_fraction": 0.4,
        "min_prediction_times_per_subject": 1,
        "max_workers": 1,
        "seed": 1,
        "train_overrides": [
            "trainer.max_epochs=5",
            "trainer.accelerator=auto",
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
        ],
    },
    "predict": {},
}

_CACHE: dict[tuple, "E2EResult"] = {}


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


def run_e2e(tmp_path, **inputs):
    """Run the three commands in process; ``external_*`` inputs override the synthetic fixture.

    Results are cached per input set for the session: pretraining is the slow part, and every caller
    only reads the artifacts.
    """
    key = tuple(sorted((k, str(v)) for k, v in inputs.items()))
    if key in _CACHE:
        return _CACHE[key]
    from everyquery.__main__ import REPOSITORY

    from .signal import add_split_canaries
    from .synthetic_ehr import build_icu_dataset

    tmp_path = Path(tmp_path)
    signal = inputs.pop("synthetic_signal", True)
    canaries: dict[str, str] = {}
    criteria = Path(inputs.get("external_task_criteria_file", DEFAULT_TASK))
    predicates = Path(inputs.get("external_predicates_file", DEFAULT_PREDICATES))
    if inputs.get("external_meds_dir"):
        meds = Path(inputs["external_meds_dir"])  # never modified: it may be shared (the MIMIC-IV demo)
    else:
        meds = build_icu_dataset(tmp_path / "meds", signal=signal)
        canaries = add_split_canaries(meds)
    labels = Path(
        inputs.get("external_labels_dir") or extract_labels(criteria, predicates, meds, tmp_path / "labels")
    )
    splits = list(inputs.get("splits", ["held_out"]))
    used = {
        "external_meds_dir": meds,
        "external_labels_dir": labels,
        "external_task_criteria_file": criteria,
        "external_predicates_file": predicates,
    }
    data, pretrained, predictions = tmp_path / "data", tmp_path / "pretrained", tmp_path / "predictions"
    task_args = {k: str(v) for k, v in used.items() if k != "external_meds_dir"}
    REPOSITORY.run(
        "preprocess_data",
        {
            "external_meds_dir": str(meds),
            "external_predicates_file": str(predicates),
            "output_data_dir": str(data),
            **TINY["preprocess_data"],
        },
    )
    REPOSITORY.run(
        "pretrain",
        {
            "input_data_dir": str(data),
            "output_pretrained_model_dir": str(pretrained),
            **TINY["pretrain"],
        },
    )
    predict_arguments = {
        "input_data_dir": str(data),
        "input_pretrained_model_dir": str(pretrained),
        "splits": splits,
        "output_predictions_dir": str(predictions),
        **task_args,
        **TINY["predict"],
    }
    REPOSITORY.run("predict", predict_arguments)
    artifacts = {"preprocess_data": data, "pretrain": pretrained, "predict": predictions}
    result = E2EResult(
        artifacts=artifacts,
        labels_dir=labels,
        splits=splits,
        inputs=used,
        predict_arguments=predict_arguments,
        canaries=canaries,
    )
    _CACHE[key] = result
    return result


def write_settings(tmp_path) -> dict[str, str]:
    """Write the tiny settings as YAML files and return the ``EQ_*_ARGS`` environment for ``model.yaml``."""
    import yaml

    env = {}
    for command, variable in (
        ("preprocess_data", "EQ_PREPROCESS_ARGS"),
        ("pretrain", "EQ_PRETRAIN_ARGS"),
        ("predict", "EQ_PREDICT_ARGS"),
    ):
        path = Path(tmp_path) / f"{command}.settings.yaml"
        path.write_text(yaml.safe_dump(TINY[command]))
        env[variable] = f"settings_file={path}"
    return env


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


def prepare_meds_dev_run(meds_dev, tmp_path):
    """``mode=full``: MEDS-DEV runs unsupervised train (preprocess + pretrain), then supervised predict
    (encode, EveryQuery inference, decode), threading ``model_initialization_dir``. The task reaches ``model.yaml`` as
    ``{task_criteria_path}`` (MEDS-DEV PR #330); test-scale settings through ``EQ_*_ARGS``."""
    from .synthetic_ehr import build_icu_dataset

    tmp_path = Path(tmp_path)
    dataset = build_icu_dataset(tmp_path / "dataset")
    labels_dir = extract_labels(DEFAULT_TASK, DEFAULT_PREDICATES, dataset, tmp_path / "labels")
    output_dir = tmp_path / "meds-dev-output"
    os.environ.update(write_settings(tmp_path))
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


def prepare_mimic_demo(meds_dev, tmp_path):
    """Return MEDS-DEV's ``(MIMIC demo, task labels, MIMIC predicates)`` paths.

    Use ``MEDS_DEMO_DIR`` when set; otherwise invoke MEDS-DEV's own demo builder. Pin an existing
    demo-compatible MEDS-DEV task rather than defining a task in this repository.
    """
    from .integration import RUN_TIMEOUT, run, venv_bin

    configured = os.environ.get("MEDS_DEMO_DIR")
    dataset_dir = Path(configured).resolve() if configured else tmp_path / "mimic-iv-demo"
    if not configured:
        run(
            [
                venv_bin(meds_dev) / "meds-dev-dataset",
                "dataset=MIMIC-IV",
                f"output_dir={dataset_dir}",
                "demo=true",
            ],
            timeout=RUN_TIMEOUT,
        )
    labels_dir = tmp_path / "mortality-in-icu-first-24h"
    run(
        [
            venv_bin(meds_dev) / "meds-dev-task",
            "task=mortality/in_icu/first_24h",
            "dataset=MIMIC-IV",
            f"dataset_dir={dataset_dir}",
            f"output_dir={labels_dir}",
        ],
        # MEDS-DEV's task runner launches venv-installed helpers by bare name.
        # Prepend the pinned checkout so an ambient MEDS-DEV install cannot win.
        env={"PATH": f"{venv_bin(meds_dev)}{os.pathsep}{os.environ['PATH']}"},
        timeout=RUN_TIMEOUT,
    )
    predicates_file = meds_dev / "src" / "MEDS_DEV" / "datasets" / "MIMIC-IV" / "predicates.yaml"
    return dataset_dir, labels_dir, predicates_file


def mimic_task_criteria(meds_dev) -> Path:
    """MEDS-DEV's own ACES criteria for the demo task: what a zero-shot model is asked to predict."""
    return meds_dev / "src" / "MEDS_DEV" / "tasks" / "mortality" / "in_icu" / "first_24h.yaml"
