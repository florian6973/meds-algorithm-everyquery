import os
import subprocess
import sys
from pathlib import Path

import yaml

from meds_model_contract import MODEL_PROFILES

ROOT = Path(__file__).parents[1]


def test_model_yaml_is_a_meds_dev_descriptor():
    descriptor = yaml.safe_load((ROOT / "model.yaml").read_text())
    assert set(descriptor) == {"metadata", "commands"}
    assert "supervised" in descriptor["commands"]
    assert descriptor["commands"]["supervised"]["predict"]


def test_slurm_dry_run_is_non_mutating():
    before = {p.relative_to(ROOT) for p in ROOT.rglob("*")}
    result = subprocess.run(
        ["bash", "slurm/submit.sh", "--dry-run"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=True,
        env={
            **os.environ,
            "PYTHONDONTWRITEBYTECODE": "1",
            # submit.sh calls `meds-model` by bare name: resolve it from this interpreter's environment.
            "PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}",
            # slurm/config.sh refuses to describe a run without its inputs; a dry run names example ones.
            "MEDS_ROOT": os.environ.get("MEDS_ROOT", "/data/meds"),
            "LABELS_DIR": os.environ.get("LABELS_DIR", "/data/labels/task"),
            "TASK_CRITERIA_FILE": os.environ.get("TASK_CRITERIA_FILE", "/data/tasks/task.yaml"),
        },
    )
    after = {p.relative_to(ROOT) for p in ROOT.rglob("*")}
    assert before == after
    for command in MODEL_PROFILES["zero_shot_materialized"]:
        assert command.value in result.stdout
    assert "sbatch" in result.stdout
