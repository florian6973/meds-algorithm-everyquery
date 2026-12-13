"""EveryQuery under the zero_shot_direct profile: it answers task-derived queries directly.

- ``preprocess_data``: ``EQ_process_data`` (MEDS-Transforms + MTD tensorization) and ``EQ_build_ontology``.
- ``pretrain``: ``EQ_generate_multitask_sequences`` on train/tuning, then ``EQ_train`` of the conditional
  multitask model. Self-supervised: no task, no labels.
- ``predict_zero_shot_direct``: encode -> infer -> decode. The ACES task is planned as EveryQuery queries
  (``everyquery.aces_to_eq``) and written as a ``QuerySeqSchema`` grid over the label-blind index;
  ``EQ_predict_multitask`` scores it; the per-query probabilities are decoded into one probability per
  index row. The plan, grid and raw probabilities are published in ``bundle/`` next to
  ``predictions.parquet`` and ``relaxations.yaml``, so decoding choices stay inspectable.

The runner owns the manifests, the published directories and the evaluation labels: these methods only
write their payload into ``request.output.directory``. See docs/TASK_TRANSLATOR.md for every translation
decision.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from importlib import resources
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import polars as pl
import yaml
from meds_algorithm import AlgorithmRepository, PayloadMetadata, RelaxationLedger, ZeroShotDirectAlgorithm
from meds_algorithm.requests import PredictZeroShotDirectRequest, PreprocessDataRequest, PretrainRequest

from .aces_to_eq import (
    PROBABILITY,
    QUERY_LANGUAGE,
    EQVocabulary,
    decode,
    decoded_quantity,
    encode_task,
    scorable_index,
    write_grid,
)
from .config import EveryQueryConfig

DATA = PayloadMetadata("everyquery-data", 1)
PRETRAINED = PayloadMetadata("everyquery-pretrained", 1)
PREDICTIONS = PayloadMetadata("meds-evaluation-binary", 1)
KEYS = ["subject_id", "prediction_time"]
_EXPECTED_INPUTS = {"input_data_dir": DATA, "input_pretrained_algorithm_dir": PRETRAINED}


#: The pretrained artifact's run directory: EQ_train's root, read back by EQ_predict_multitask.
RUN_DIR = "run"


def _check_run_dir(run_dir: Path) -> None:
    """Refuse a pretrained run that EQ_predict_multitask could not load, naming what is missing.

    Checked when pretraining ends, so a layout problem fails the one pretraining step rather than every
    prediction made from it.
    """
    missing = []
    if not (run_dir / "resolved_config.yaml").is_file():
        missing.append("resolved_config.yaml")
    # EQ_predict_multitask's loader reads best_model.ckpt, else checkpoints/last.ckpt.
    if not ((run_dir / "best_model.ckpt").is_file() or (run_dir / "checkpoints").is_dir()):
        missing.append("checkpoint")
    if missing:
        found = sorted(p.relative_to(run_dir).as_posix() for p in run_dir.rglob("resolved_config.yaml"))
        raise RuntimeError(
            f"the pretrained run at {run_dir} has no {' or '.join(missing)}"
            + (f"; resolved_config.yaml was written under {found}" if found else "")
            + ". EQ_train must be rooted at this directory (trainer.default_root_dir)."
        )


def _bin(name: str) -> str:
    """An EveryQuery CLI from this interpreter's environment (MEDS-DEV runs us in an isolated venv)."""
    candidate = Path(sys.executable).parent / name
    return str(candidate) if candidate.exists() else name


def _reshard_with_shard_size(meds_dir: Path, staging: Path, n_subjects_per_shard: int, env: Mapping[str, str]) -> None:
    """EveryQuery's re-sharding pre-MTD pipeline, with another shard size.

    ``EQ_process_data`` hardcodes ``n_subjects_per_shard: 10000`` in its ``_reshard_data.yaml``, and skips that
    pipeline when ``intermediate/.done`` exists. So this runs the same pipeline file, with only the shard size
    changed, into the same ``intermediate`` directory, and marks it done; ``EQ_process_data`` then tensorizes it.
    """
    source = resources.files("every_query.preprocessing") / "configs" / "_reshard_data.yaml"
    text = source.read_text()
    default = "n_subjects_per_shard: 10000"
    if text.count(default) != 1:
        raise RuntimeError(f"EveryQuery's _reshard_data.yaml no longer has exactly one {default!r}")
    intermediate = staging / "intermediate"
    intermediate.mkdir(parents=True, exist_ok=True)
    pipeline = staging / "_reshard_data.yaml"
    pipeline.write_text(text.replace(default, f"n_subjects_per_shard: {int(n_subjects_per_shard)}"))
    _run(
        [_bin("MEDS_transform-pipeline"), pipeline],
        cwd=staging,
        env={**env, "RAW_MEDS_DIR": str(meds_dir), "MTD_INPUT_DIR": str(intermediate)},
    )
    (intermediate / ".done").touch()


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


class EveryQuery(ZeroShotDirectAlgorithm):
    name = "everyquery"
    config_type = EveryQueryConfig

    def validate_inputs(self, request) -> None:
        """Besides the default same-algorithm, same-configuration rule, check the payload formats."""
        super().validate_inputs(request)
        for argument, artifact in request.artifact_inputs():
            expected = _EXPECTED_INPUTS[argument]
            found = artifact.read_manifest()["artifact"]["payload_format"]
            if found != f"{expected.format}/v{expected.version}":
                raise ValueError(f"{argument} has payload {found}; expected {expected.format}/v{expected.version}")

    def preprocess_data(self, request: PreprocessDataRequest) -> PayloadMetadata:
        """Tensorize the dataset and build the code ontology.

        MEDS-Transforms' aggregate stages (count_codes, fit_quantile_binning) fit on the train split only,
        so the vocabulary, the value bins and the ontology are train-split statistics.
        """
        staging = request.output.directory
        filters = {
            "MIN_SUBJECTS_PER_CODE": str(self.config.min_subjects_per_code),
            "MIN_EVENTS_PER_SUBJECT": str(self.config.min_events_per_subject),
        }
        if self.config.do_reshard and self.config.n_subjects_per_shard is not None:
            _reshard_with_shard_size(request.meds_dir, staging, self.config.n_subjects_per_shard, filters)
        _run(
            [
                _bin("EQ_process_data"),
                f"input_dir={request.meds_dir}",
                f"intermediate_dir={staging / 'intermediate'}",
                f"output_dir={staging / 'cohort'}",
                f"do_reshard={str(self.config.do_reshard).lower()}",
            ],
            cwd=staging,
            env=filters,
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
        return DATA

    def pretrain(self, request: PretrainRequest) -> PayloadMetadata:
        """Sample training query sequences on train and tuning, then train the conditional multitask model.

        The sampler and the trainer are seeded with the request's seed. EQ_train records the cohort and
        ontology paths in its resolved configuration; both point at the published data artifact, so the
        model stays loadable after this artifact is published.
        """
        staging = request.output.directory
        data = request.data.directory
        seed = request.execution.seed
        sequences = staging / "sequences"
        for split in ("train", "tuning"):
            _run(
                [
                    _bin("EQ_generate_multitask_sequences"),
                    f"data_dir={data / 'intermediate'}",
                    f"out_dir={sequences}",
                    f"query_codes={data / 'cohort'}",
                    f"split={split}",
                    f"ontology_dir={data / 'ontology'}",
                    f"seed={seed}",
                    *self.config.sampler.overrides(),
                ],
                cwd=staging,
            )
        _run(
            [
                _bin("EQ_train"),
                f"--config-name={self.config.train_config}",
                f"output_dir={staging / 'run'}",
                f"datamodule.config.tensorized_cohort_dir={data / 'cohort'}",
                f"datamodule.config.task_labels_dir={sequences}",
                f"lightning_module.model.ontology_dir={data / 'ontology'}",
                f"seed={seed}",
                *self.config.train_overrides,
                # Last, so it wins: the run directory is this artifact's `run/`, whatever the training
                # configuration says. EveryQuery's production configuration roots the run at Hydra's dated
                # output directory (`run/<date>/<time>`), where predict_zero_shot_direct never looks.
                f"trainer.default_root_dir={staging / RUN_DIR}",
            ],
            cwd=staging,
        )
        _check_run_dir(staging / RUN_DIR)
        if not self.config.keep_sequences:
            shutil.rmtree(sequences)  # training-only; EQ_predict_multitask never reads them
        return PRETRAINED

    def predict_zero_shot_direct(self, request: PredictZeroShotDirectRequest) -> PayloadMetadata:
        """Plan the task as EveryQuery queries, score them, and decode one probability per index row."""
        staging = request.output.directory
        data = request.data.directory
        run_dir = request.pretrained.directory / RUN_DIR
        _check_run_dir(run_dir)
        resolved = yaml.safe_load((run_dir / "resolved_config.yaml").read_text())
        max_conditions = int(resolved["lightning_module"]["model"]["max_windows"]) - 1
        splits = list(request.index.splits)
        bundle = staging / "bundle"
        # predictions.parquet must stay the artifact's only parquet (the runner and meds-evaluation read
        # every parquet below the directory), so EveryQuery's parquet I/O happens in a scratch directory and
        # the bundle keeps Arrow IPC copies.
        scratch = staging / ".scratch"
        index = request.index.read()

        # encode
        vocab = EQVocabulary.from_dirs(data / "cohort", data / "ontology")
        plan = encode_task(
            request.task.criteria_file, request.task.predicates_file, vocab, bundle / "task", max_conditions
        )
        flags = scorable_index(index, data / "intermediate" / "data")
        _check_splits(flags, splits)
        in_train = flags.filter(pl.col("split") == "train").height
        if in_train:
            raise ValueError(
                f"{in_train} requested rows belong to the train split, EveryQuery's pretraining data, which "
                "EQ_predict_multitask refuses to score; pass splits=[tuning] or splits=[held_out]"
            )

        # infer
        raw_parts = []
        for split in write_grid(plan, flags, scratch / "grid"):
            out = scratch / "raw" / f"{split}.parquet"
            out.parent.mkdir(parents=True, exist_ok=True)
            _run(
                [
                    _bin("EQ_predict_multitask"),
                    f"model_run_dir={run_dir}",
                    f"tasks_dir={scratch / 'grid'}",
                    f"output_parquet={out}",
                    f"split={split}",
                    f"device={self._device()}",
                    f"precision={self.config.precision}",
                    "enable_progress_bar=false",
                    *([f"batch_size={self.config.batch_size}"] if self.config.batch_size else []),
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
        raw.write_ipc(bundle / "raw.arrow")
        flags.write_ipc(bundle / "index.arrow")
        (bundle / "grid").mkdir(parents=True, exist_ok=True)
        for grid_file in sorted((scratch / "grid").glob("*/0.parquet")):
            pl.read_parquet(grid_file).write_ipc(bundle / "grid" / f"{grid_file.parent.name}.arrow")
        shutil.rmtree(scratch)
        (bundle / "plan.json").write_text(json.dumps(plan.to_dict(), indent=2))

        # decode
        decoded = decode(plan, raw, flags)
        steps = list(plan.steps)
        unscored = int((~decoded["eq_scored"]).sum())
        if unscored:
            steps.append(
                {
                    "name": "unscorable_rows",
                    "kind": "model_assumption",
                    "direction": "unknown",
                    "detail": f"{unscored} of {decoded.height} rows have no EveryQuery history at the prediction "
                    "time (subject filtered by preprocessing, or no event at or before it) and get the mean "
                    "scored probability",
                }
            )
        RelaxationLedger(
            query_language=QUERY_LANGUAGE,
            decoded_quantity=decoded_quantity(plan),
            exact=all(step["direction"] == "exact" for step in steps),
            steps=steps,
        ).write(staging)
        # No label column: the runner attaches the evaluation labels after it has checked these predictions.
        decoded.select(
            *KEYS,
            (pl.col(PROBABILITY) >= 0.5).alias("predicted_boolean_value"),
            pl.col(PROBABILITY).cast(pl.Float64),
        ).write_parquet(staging / "predictions.parquet")
        (staging / "coverage.json").write_text(
            json.dumps(
                {"rows": decoded.height, "scored_by_everyquery": decoded.height - unscored, "fallback": unscored},
                indent=2,
            )
        )
        return PREDICTIONS

    def _device(self) -> str:
        if self.config.device:
            return self.config.device
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"


def _check_splits(rows: pl.DataFrame, splits: list[str]) -> None:
    """Refuse rows outside the requested splits.

    The index reader selects files by the split named in their path. Each row's split is also known here
    from the MEDS data, so check that the two agree instead of scoring rows of another split.
    """
    if splits and "split" in rows.columns:
        outside = rows.filter(~pl.col("split").is_in(splits))
        if outside.height:
            raise ValueError(
                f"{outside.height} rows read for splits {splits} belong to {sorted(set(outside['split']))}; "
                "the index directory does not separate its splits by path"
            )


# Declarative implementation/completion metadata, never fitted algorithms or mutable runtime state.
IMPLEMENTATIONS = {
    "zero_shot_direct": EveryQuery,
}
PROFILES = tuple(IMPLEMENTATIONS)
STUB_PROFILES: set[str] = set()


def create_repository():
    return AlgorithmRepository(IMPLEMENTATIONS, repo=Path(__file__).resolve().parents[2])
