"""EveryQuery under the zero_shot_materialized profile.

- ``preprocess_data``: ``EQ_process_data`` (MEDS-Transforms + MTD tensorization) and ``EQ_build_ontology``.
- ``pretrain``: ``EQ_generate_multitask_sequences`` on train/tuning, then ``EQ_train`` of the conditional
  multitask model. Self-supervised: no task, no labels.
- ``infer``: the task-conditioned step. The ACES task is planned as EveryQuery queries
  (``everyquery.aces_to_eq``), the plan is written as a ``QuerySeqSchema`` grid over the label-blind index,
  and ``EQ_predict_multitask`` scores it. Publishes the plan, grid, raw probabilities and ``relaxations.yaml``.
- ``predict``: checks the inference artifact answers this task, decodes one probability per index row,
  and only then attaches the index labels as ``boolean_value`` for meds-evaluation.

See docs/TASK_TRANSLATOR.md for every translation decision.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import polars as pl
import yaml

from meds_model_contract import (
    ArtifactType,
    Command,
    CommandName,
    RelaxationLedger,
    TaskSpec,
    check_decoded,
    measured_artifact,
    read_index,
    read_manifest,
)

from .aces_to_eq import (
    PROBABILITY,
    QUERY_LANGUAGE,
    EQVocabulary,
    Plan,
    decode,
    decoded_quantity,
    encode_task,
    scorable_index,
    write_grid,
)

IS_STUB = False

DATA_FORMAT = "everyquery-data/v1"
PRETRAINED_FORMAT = "everyquery-pretrained/v1"
INFERENCE_FORMAT = "everyquery-inference/v1"
PREDICTIONS_FORMAT = "meds-evaluation-binary/v1"
KEYS = ["subject_id", "prediction_time"]

# Production sampler settings are EveryQuery's own defaults; these keys are passed through verbatim.
SAMPLER_KEYS = (
    "num_training_examples",
    "num_bounds",
    "duration_min",
    "duration_max",
    "eventbound_fraction",
    "eventstart_fraction",
    "prediction_time_start_fraction",
    "start_duration_min",
    "start_duration_max",
    "min_prediction_times_per_subject",
    "max_workers",
    "label_chunk_rows",
    "seed",
)


def _bin(name: str) -> str:
    """An EveryQuery CLI from this interpreter's environment (MEDS-DEV runs us in an isolated venv)."""
    candidate = Path(sys.executable).parent / name
    return str(candidate) if candidate.exists() else name


def _run(cmd: list[Any], cwd: Path, env: Mapping[str, str] | None = None) -> None:
    """Run an EveryQuery CLI from ``cwd`` (the artifact's staging directory, where its logs belong)."""
    cmd = [str(part) for part in cmd]
    full_env = {
        **os.environ,
        "PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.environ.get('PATH', '')}",
    }
    result = subprocess.run(cmd, cwd=cwd, env={**full_env, **(env or {})}, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(
            f"{cmd[0]} failed ({result.returncode}): {' '.join(cmd)}\n"
            f"--- stdout ---\n{result.stdout[-6000:]}\n--- stderr ---\n{result.stderr[-6000:]}"
        )


def with_settings(arguments: Mapping[str, Any]) -> dict[str, Any]:
    """Merge ``settings_file=<yaml>`` under the explicit arguments (explicit wins).

    MEDS-DEV formats ``model.yaml`` with its own variables only and runs the result through a shell, so
    a YAML file is the robust way to hand a run extra settings (lists included).
    """
    merged = dict(arguments)
    if merged.get("settings_file"):
        settings = yaml.safe_load(Path(merged.pop("settings_file")).read_text()) or {}
        merged = {**settings, **merged}
    return merged


def _require(arguments: Mapping[str, Any], *names: str) -> None:
    missing = [name for name in names if not arguments.get(name)]
    if missing:
        raise ValueError(f"missing required arguments: {missing}")


def _list(value: Any) -> list[str]:
    """A list argument, also in the Hydra-style ``[a,b]`` form MEDS-DEV's ``splits=[{split}]`` produces.

    The template CLI parses values as JSON, so an unquoted ``[held_out]`` arrives as that string.

    >>> _list("[held_out]"), _list(["tuning"]), _list("held_out"), _list(None)
    (['held_out'], ['tuning'], ['held_out'], [])
    """
    if value in (None, ""):
        return []
    if isinstance(value, str) and value.startswith("[") and value.endswith("]"):
        return [item.strip().strip("'\"") for item in value[1:-1].split(",") if item.strip()]
    return [str(item) for item in (value if isinstance(value, list) else [value])]


def _expect(directory: Path, artifact_type: ArtifactType, payload_format: str) -> dict:
    manifest = read_manifest(directory)
    if (
        manifest["artifact"]["type"] != artifact_type.value
        or manifest["artifact"]["payload_format"] != payload_format
    ):
        raise ValueError(f"{directory} is not a {artifact_type.value} artifact in {payload_format}")
    return manifest


def _device(arguments: Mapping[str, Any]) -> str:
    if arguments.get("device"):
        return str(arguments["device"])
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


class PreprocessData(Command):
    name = CommandName.preprocess_data

    def run(self, arguments):
        arguments = with_settings(arguments)
        _require(arguments, "external_meds_dir", "output_data_dir")
        meds_dir = Path(arguments["external_meds_dir"]).resolve()
        thresholds = {
            "MIN_SUBJECTS_PER_CODE": str(arguments.get("min_subjects_per_code", 1000)),
            "MIN_EVENTS_PER_SUBJECT": str(arguments.get("min_events_per_subject", 10)),
        }
        output = Path(arguments["output_data_dir"]).resolve()
        with measured_artifact(
            output,
            artifact_type=ArtifactType.patients.value,
            command=self.name.value,
            producer="everyquery.commands.PreprocessData",
            payload_format=DATA_FORMAT,
            inputs={
                "external_meds_dir": str(meds_dir),
                "filters": thresholds,
                # MEDS-Transforms' aggregate stages (count_codes, fit_quantile_binning) fit on the train
                # split only, so the vocabulary, value bins and the ontology are train-split statistics.
                "fit_scope": "train split (MEDS-Transforms aggregate_code_metadata default)",
            },
            external_predicates_file=arguments.get("external_predicates_file"),
            overwrite=bool(arguments.get("do_overwrite", False)),
        ) as staging:
            _run(
                [
                    _bin("EQ_process_data"),
                    f"input_dir={meds_dir}",
                    f"intermediate_dir={staging / 'intermediate'}",
                    f"output_dir={staging / 'cohort'}",
                    f"do_reshard={str(bool(arguments.get('do_reshard', False))).lower()}",
                ],
                cwd=staging,
                env=thresholds,
            )
            _run(
                [
                    _bin("EQ_build_ontology"),
                    f"tensorized_cohort_dir={staging / 'cohort'}",
                    f"out_dir={staging / 'ontology'}",
                    "decay=0.5",
                    "subtree_suffix=ANY",
                ],
                cwd=staging,
            )
        return output


class Pretrain(Command):
    name = CommandName.pretrain

    def run(self, arguments):
        arguments = with_settings(arguments)
        _require(arguments, "input_data_dir", "output_pretrained_model_dir")
        data = Path(arguments["input_data_dir"]).resolve()
        _expect(data, ArtifactType.patients, DATA_FORMAT)
        output = Path(arguments["output_pretrained_model_dir"]).resolve()
        sampler = {key: arguments[key] for key in SAMPLER_KEYS if key in arguments}
        train_config = str(arguments.get("train_config", "conditional_multitask_ar_config"))
        train_overrides = _list(arguments.get("train_overrides"))
        with measured_artifact(
            output,
            artifact_type=ArtifactType.pretrained_model.value,
            command=self.name.value,
            producer="everyquery.commands.Pretrain",
            payload_format=PRETRAINED_FORMAT,
            inputs={
                "input_data_dir": str(data),
                "sampler": sampler,
                "train_config": train_config,
                "train_overrides": train_overrides,
            },
            overwrite=bool(arguments.get("do_overwrite", False)),
        ) as staging:
            # EQ_train records the cohort and ontology paths in its resolved config; both point at the
            # published data artifact, so the model stays loadable after this artifact is published.
            labels = staging / "sequences"
            for split in ("train", "tuning"):
                _run(
                    [
                        _bin("EQ_generate_multitask_sequences"),
                        f"data_dir={data / 'intermediate'}",
                        f"out_dir={labels}",
                        f"query_codes={data / 'cohort'}",
                        f"split={split}",
                        f"ontology_dir={data / 'ontology'}",
                        *(f"{key}={value}" for key, value in sampler.items()),
                    ],
                    cwd=staging,
                )
            _run(
                [
                    _bin("EQ_train"),
                    f"--config-name={train_config}",
                    f"output_dir={staging / 'run'}",
                    f"datamodule.config.tensorized_cohort_dir={data / 'cohort'}",
                    f"datamodule.config.task_labels_dir={labels}",
                    f"lightning_module.model.ontology_dir={data / 'ontology'}",
                    *train_overrides,
                ],
                cwd=staging,
            )
            if not arguments.get("keep_sequences", False):
                shutil.rmtree(labels)  # training-only; EQ_predict_multitask never reads them
            (staging / "pretrain.json").write_text(
                json.dumps(
                    {"train_config": train_config, "sampler": sampler, "train_overrides": train_overrides},
                    indent=2,
                )
            )
        return output


class Infer(Command):
    name = CommandName.infer

    def run(self, arguments):
        arguments = with_settings(arguments)
        task = TaskSpec.from_arguments(arguments)  # before any work: no task, nothing to infer
        _require(
            arguments,
            "input_data_dir",
            "input_pretrained_model_dir",
            "external_labels_dir",
            "output_inference_subdir",
        )
        data = Path(arguments["input_data_dir"]).resolve()
        pretrained = Path(arguments["input_pretrained_model_dir"]).resolve()
        _expect(data, ArtifactType.patients, DATA_FORMAT)
        _expect(pretrained, ArtifactType.pretrained_model, PRETRAINED_FORMAT)
        output = data / arguments["output_inference_subdir"]
        run_dir = pretrained / "run"
        resolved = yaml.safe_load((run_dir / "resolved_config.yaml").read_text())
        max_conditions = int(resolved["lightning_module"]["model"]["max_windows"]) - 1
        with measured_artifact(
            output,
            artifact_type=ArtifactType.inference.value,
            command=self.name.value,
            producer="everyquery.commands.Infer",
            payload_format=INFERENCE_FORMAT,
            inputs={
                "task": task.provenance(),
                "input_data_dir": str(data),
                "input_pretrained_model_dir": str(pretrained),
                "external_labels_dir": str(arguments["external_labels_dir"]),
            },
            semantics_digest=task.semantics_digest(),
            external_predicates_file=arguments.get("external_predicates_file"),
            overwrite=bool(arguments.get("do_overwrite", False)),
        ) as staging:
            splits = _list(arguments.get("splits")) or None
            index = read_index(arguments["external_labels_dir"], splits)
            vocab = EQVocabulary.from_dirs(data / "cohort", data / "ontology")
            plan = encode_task(
                task.criteria_file, task.predicates_file, vocab, staging / "task", max_conditions
            )
            flags = scorable_index(index, data / "intermediate" / "data")
            _check_splits(flags, splits)
            in_train = flags.filter(pl.col("split") == "train").height
            if in_train:
                raise ValueError(
                    f"{in_train} requested rows belong to the train split, EveryQuery's pretraining data, which "
                    "EQ_predict_multitask refuses to score; pass splits=[tuning] or splits=[held_out]"
                )
            raw_parts = []
            for split in write_grid(plan, flags, staging / "grid"):
                out = staging / "raw" / f"{split}.parquet"
                out.parent.mkdir(parents=True, exist_ok=True)
                _run(
                    [
                        _bin("EQ_predict_multitask"),
                        f"model_run_dir={run_dir}",
                        f"tasks_dir={staging / 'grid'}",
                        f"output_parquet={out}",
                        f"split={split}",
                        f"device={_device(arguments)}",
                        f"precision={arguments.get('precision', 'bf16-mixed')}",
                        "enable_progress_bar=false",
                        *([f"batch_size={arguments['batch_size']}"] if arguments.get("batch_size") else []),
                    ],
                    cwd=staging,
                )
                raw_parts.append(pl.read_parquet(out).select(*KEYS, "target_code", "prob"))
            raw = (
                pl.concat(raw_parts)
                if raw_parts
                else pl.DataFrame(
                    schema={
                        "subject_id": pl.Int64,
                        "prediction_time": pl.Datetime("us"),
                        "target_code": pl.String,
                        "prob": pl.Float32,
                    }
                )
            )
            raw.write_parquet(staging / "raw.parquet")
            flags.write_parquet(staging / "index.parquet")
            (staging / "plan.json").write_text(json.dumps(plan.to_dict(), indent=2))
            steps = list(plan.steps)
            unscored = flags.filter(~pl.col("scored")).height
            if unscored:
                steps.append(
                    {
                        "name": "unscorable_rows",
                        "kind": "model_assumption",
                        "direction": "unknown",
                        "detail": f"{unscored} of {flags.height} rows have no EveryQuery history at the prediction time "
                        "(subject filtered by preprocessing, or no event at or before it) and get the mean scored "
                        "probability",
                    }
                )
            RelaxationLedger(
                query_language=QUERY_LANGUAGE,
                decoded_quantity=decoded_quantity(plan),
                exact=all(s["direction"] == "exact" for s in steps),
                steps=steps,
            ).write(staging)
        return output


class Predict(Command):
    name = CommandName.predict

    def run(self, arguments):
        arguments = with_settings(arguments)
        task = TaskSpec.from_arguments(arguments)
        _require(
            arguments,
            "input_data_dir",
            "input_inference_subdir",
            "external_labels_dir",
            "output_predictions_dir",
        )
        inference = Path(arguments["input_data_dir"]).resolve() / arguments["input_inference_subdir"]
        manifest = _expect(inference, ArtifactType.inference, INFERENCE_FORMAT)
        if manifest["semantics_digest"] != task.semantics_digest():
            raise ValueError(
                f"{inference} answers task {manifest['semantics_digest']}, not {task.semantics_digest()}; "
                "re-run infer for this task"
            )
        splits = _list(arguments.get("splits")) or None
        output = Path(arguments["output_predictions_dir"]).resolve()
        with measured_artifact(
            output,
            artifact_type=ArtifactType.predictions.value,
            command=self.name.value,
            producer="everyquery.commands.Predict",
            payload_format=PREDICTIONS_FORMAT,
            inputs={"task": task.provenance(), "inference": str(inference), "splits": splits},
            semantics_digest=task.semantics_digest(),
            external_predicates_file=arguments.get("external_predicates_file"),
            overwrite=bool(arguments.get("do_overwrite", False)),
        ) as staging:
            index = read_index(arguments["external_labels_dir"], splits)
            flags = pl.read_parquet(inference / "index.parquet")
            requested = index.join(flags, on=KEYS, how="left")
            _check_splits(requested.filter(pl.col("split").is_not_null()), splits)
            if requested["scored"].null_count():
                raise ValueError(
                    f"{requested['scored'].null_count()} requested rows were not in the inference index"
                )
            plan = Plan.from_dict(json.loads((inference / "plan.json").read_text()))
            decoded = decode(plan, pl.read_parquet(inference / "raw.parquet"), requested)
            check_decoded(index, decoded)
            predictions = decoded.select(
                *KEYS,
                (pl.col(PROBABILITY) >= 0.5).alias("predicted_boolean_value"),
                pl.col(PROBABILITY).cast(pl.Float64),
            )
            # Evaluation pass-through, after the probabilities are final: meds-evaluation scores one
            # predictions file and requires the label in it (MEDS-DEV passes it nothing else).
            predictions = _attach_labels(predictions, arguments["external_labels_dir"], splits)
            predictions.write_parquet(staging / "predictions.parquet")
            shutil.copy2(inference / "relaxations.yaml", staging / "relaxations.yaml")
            (staging / "coverage.json").write_text(
                json.dumps(
                    {
                        "rows": decoded.height,
                        "scored_by_everyquery": int(decoded["eq_scored"].sum()),
                        "fallback": int((~decoded["eq_scored"]).sum()),
                    },
                    indent=2,
                )
            )
        return output


def _check_splits(rows: pl.DataFrame, splits: list[str] | None) -> None:
    """Refuse rows outside the requested splits.

    ``read_index`` falls back to every labels file when no path names a requested split, which would
    silently score the wrong rows; each row's split is known here from the MEDS data, so check it.
    """
    if splits and "split" in rows.columns:
        outside = rows.filter(~pl.col("split").is_in(splits))
        if outside.height:
            raise ValueError(
                f"{outside.height} rows read for splits {splits} belong to {sorted(set(outside['split']))}; "
                "the labels directory does not separate its splits by path"
            )


def _attach_labels(predictions: pl.DataFrame, labels_dir: str | Path, splits) -> pl.DataFrame:
    root = Path(labels_dir)
    files = sorted(root.rglob("*.parquet")) if root.is_dir() else [root]
    if splits and root.is_dir():
        chosen = [
            f for f in files if f.stem in splits or any(part in splits for part in f.relative_to(root).parts)
        ]
        files = chosen or files
    frames = [
        pl.read_parquet(f, columns=[*KEYS, "boolean_value"])
        for f in files
        if {*KEYS, "boolean_value"} <= set(pl.read_parquet_schema(f))
    ]
    if not frames:
        return predictions
    labels = pl.concat(frames).with_columns(pl.col("boolean_value").cast(pl.Boolean))
    return predictions.join(labels, on=KEYS, how="left").select(
        *KEYS, "boolean_value", "predicted_boolean_value", PROBABILITY
    )


COMMANDS = {
    CommandName.preprocess_data: PreprocessData,
    CommandName.pretrain: Pretrain,
    CommandName.infer: Infer,
    CommandName.predict: Predict,
}
