"""The pretrained artifact's run/ layout is the adapter's, whatever the EQ_train configuration says.

EveryQuery's production training configuration roots the run at Hydra's dated output directory
(``run/<date>/<time>``); prediction reads ``run/``. A full-data run therefore pretrained for hours and then
failed every prediction with a missing ``run/resolved_config.yaml``.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from everyquery import everyquery as eq
from everyquery.config import EveryQueryConfig


@pytest.mark.parametrize("override", ["trainer.default_root_dir=/elsewhere", "output_dir=/elsewhere",
                                      "+trainer.default_root_dir=/x"])
def test_overrides_that_would_move_the_run_are_refused(override):
    with pytest.raises(ValueError, match="layout"):
        EveryQueryConfig(train_overrides=(override,)).validate()


def test_other_overrides_are_still_accepted():
    EveryQueryConfig(train_overrides=("trainer.logger=false", "trainer.max_epochs=2")).validate()


def _fake_pretrain(tmp_path, monkeypatch, *, write):
    calls = []

    def fake_run(cmd, cwd, env=None):
        calls.append([str(c) for c in cmd])
        if Path(str(cmd[0])).name == "EQ_train":
            write(tmp_path / "out" / "run")

    monkeypatch.setattr(eq, "_run", fake_run)
    algo = eq.EveryQuery.__new__(eq.EveryQuery)
    algo.config = EveryQueryConfig(train_overrides=("trainer.logger=false",), keep_sequences=True)
    request = SimpleNamespace(
        output=SimpleNamespace(directory=tmp_path / "out"),
        data=SimpleNamespace(directory=tmp_path / "data"),
        execution=SimpleNamespace(seed=1),
    )
    (tmp_path / "out").mkdir()
    return algo, request, calls


def _good_run(run):
    (run / "checkpoints").mkdir(parents=True)
    (run / "resolved_config.yaml").write_text("{}\n")


def test_pretrain_roots_the_run_at_run_after_the_users_overrides(tmp_path, monkeypatch):
    algo, request, calls = _fake_pretrain(tmp_path, monkeypatch, write=_good_run)
    algo.pretrain(request)
    train = next(c for c in calls if Path(c[0]).name == "EQ_train")
    assert train[-1] == f"trainer.default_root_dir={tmp_path / 'out' / 'run'}"
    assert train.index("trainer.logger=false") < len(train) - 1


def test_a_run_written_elsewhere_fails_pretraining_and_says_where(tmp_path, monkeypatch):
    def dated(run):  # what the production configuration does without the override
        _good_run(run / "2026-12-08" / "08-20-57")

    algo, request, _ = _fake_pretrain(tmp_path, monkeypatch, write=dated)
    with pytest.raises(RuntimeError, match=r"no resolved_config.yaml or checkpoint.*2026-12-08/08-20-57"):
        algo.pretrain(request)


def test_prediction_names_the_missing_file_up_front(tmp_path):
    (tmp_path / "run" / "checkpoints").mkdir(parents=True)
    with pytest.raises(RuntimeError, match="no resolved_config.yaml"):
        eq._check_run_dir(tmp_path / "run")
    (tmp_path / "run" / "resolved_config.yaml").write_text("{}\n")
    eq._check_run_dir(tmp_path / "run")
