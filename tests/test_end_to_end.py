"""End-to-end contract test for this rendered repository's real implementation.

Replace ``run_e2e`` in `tests/e2e.py` with fixture preparation and command arguments appropriate to the
model. A completed port must have no `model_stub` skip.
"""

from pathlib import Path

import pytest

from meds_model_contract import MODEL_PROFILES, ZERO_SHOT_TASK_COMMANDS, RelaxationLedger, TaskSpec, read_manifest
from everyquery.commands import IS_STUB


def test_end_to_end(tmp_path: Path):
    if IS_STUB:
        pytest.skip("model_stub: implement commands and the repository-specific run_e2e adapter")
    from .e2e import run_e2e

    result = run_e2e(tmp_path)
    artifacts = result.artifacts
    assert list(artifacts) == [command.value for command in MODEL_PROFILES["zero_shot_materialized"]]
    for command, directory in artifacts.items():
        manifest = read_manifest(directory)
        assert manifest["command"]["name"] == command
        resources = manifest["resources"]
        assert resources["wall_seconds"] >= 0
        assert resources["memory"]["peak_process_tree_rss_bytes"] > 0
    prediction_manifest = read_manifest(artifacts["predict"])
    assert prediction_manifest["artifact"]["type"] == "predictions"
    from .integration import assert_prediction_keys

    assert_prediction_keys(artifacts["predict"], result.labels_dir, result.splits)



def _task_artifacts(result):
    return {command.value: result.artifacts[command.value] for command in ZERO_SHOT_TASK_COMMANDS["zero_shot_materialized"]}


def test_zero_shot_artifacts_name_their_task_and_relaxations(tmp_path: Path):
    if IS_STUB:
        pytest.skip("model_stub: implement commands and the repository-specific run_e2e adapter")
    from .e2e import run_e2e

    result = run_e2e(tmp_path)
    task = TaskSpec.from_arguments(result.inputs)
    for command, directory in _task_artifacts(result).items():
        manifest = read_manifest(directory)
        assert manifest["semantics_digest"] == task.semantics_digest(), f"{command} is not bound to the task"
        assert manifest["inputs"]["task"]["criteria_file"]["digest"].startswith("sha256:")
    ledgers = [path.parent for d in result.artifacts.values() for path in Path(d).rglob("relaxations.yaml")]
    assert ledgers, "encode must publish relaxations.yaml with the inference target"
    for directory in ledgers:
        RelaxationLedger.read(directory)  # raises unless query_language, decoded_quantity, and exact are set

