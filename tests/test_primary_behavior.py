"""Zero-shot primary behavior: the pretrained model answers an ACES task it was never trained on.

The synthetic cohort's hidden risk state shows in the history (``RISK//HIGH``, low sodium, high heart
rate). With signal, it also drives ICU death; in the negative control, death is drawn independently of
everything recorded. EveryQuery is pretrained self-supervised on each cohort (no task, no labels) and then
asked MEDS-DEV's in-ICU mortality task through the translator. It must rank the signal cohort's deaths and
must not rank the control's.
"""

from pathlib import Path

import polars as pl


def _auroc(predictions_dir: Path) -> float:
    from sklearn.metrics import roc_auc_score

    predictions = pl.read_parquet(predictions_dir / "predictions.parquet")
    assert predictions["boolean_value"].n_unique() == 2, "the held-out cohort needs both classes"
    return roc_auc_score(predictions["boolean_value"], predictions["predicted_boolean_probability"])


def test_primary_behavior(profile, tmp_path_factory):
    from everyquery.aces_to_eq import EQVocabulary

    from .e2e import run_e2e
    from .synthetic_ehr import RISK_CODE

    signal = run_e2e(tmp_path_factory.mktemp("signal"), profile=profile, seed=0)
    control = run_e2e(tmp_path_factory.mktemp("control"), profile=profile, seed=0, synthetic_signal=False)

    # The signal reaches the model: the marker is in its vocabulary, and every row is scored by
    # EveryQuery rather than by the declared fallback.
    vocab = EQVocabulary.from_dirs(signal.artifacts["preprocess_data"] / "cohort")
    assert RISK_CODE in vocab.leaves
    predictions = signal.artifacts["predict_zero_shot_direct"]
    assert '"fallback": 0' in (predictions / "coverage.json").read_text()

    signal_auroc = _auroc(predictions)
    control_auroc = _auroc(control.artifacts["predict_zero_shot_direct"])
    assert signal_auroc >= 0.65, f"zero-shot AUROC {signal_auroc:.3f} on a learnable outcome"
    assert control_auroc <= 0.62, f"negative-control AUROC {control_auroc:.3f} on an unpredictable outcome"
    assert signal_auroc - control_auroc >= 0.1
