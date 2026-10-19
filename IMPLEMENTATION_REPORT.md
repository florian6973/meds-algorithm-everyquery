# Implementation report: EveryQuery

## Source

- Paper/repository: https://github.com/payalchandak/EveryQuery @ 13d7df8
- Exact revision/version: EveryQuery `13d7df8155429aa2c70d59ec26e35b5684d54ce2` (EQ-multitask,
  `ConditionalMultitaskARModel`); aces-relaxations `adf435787169047c6e0de662461b4c0d9932608e`. Both pinned
  in `pyproject.toml`; the resolved environment is `uv.lock`.

## Model profile choice

- Selected model profile: `zero_shot_direct`
- Justification: EveryQuery is pretrained self-supervised (`EQ_generate_multitask_sequences` +
  `EQ_train`) and is never trained on a task's labels, so it is zero-shot. It answers task-derived queries
  directly ("does code *c* occur in window *W*, given these answers about earlier windows?"); it does not
  generate futures. So it is `zero_shot_direct`, not `zero_shot_materialized`, which is for models that
  materialize futures with a task-independent `infer` (SPEC §3.1). `predict` runs encode →
  `EQ_predict_multitask` → decode. The per-query probabilities are the expensive, inspectable
  intermediate, so they are published under `bundle/` with the plan, grid and ledger
  (docs/TASK_TRANSLATOR.md §3).

## Source-element ledger

| Source element | Status: ported/adapted/omitted | Implementation evidence | Justification/deviation |
|---|---|---|---|
| `EQ_process_data` (MEDS-Transforms filtering, decile value binning, timeline tokens, MTD tensorization) | ported (called as is) | `PreprocessData` in `src/everyquery/commands.py` | Filter thresholds exposed as `min_subjects_per_code` / `min_events_per_subject` (EveryQuery's own environment variables); production defaults 1000 / 10 unchanged |
| `EQ_build_ontology` | ported | `PreprocessData` (decay 0.5, `subtree_suffix=ANY`) | Built in `preprocess_data`, not `pretrain`: it is a function of the vocabulary only, and EveryQuery records its absolute path, which must be the published data artifact |
| `EQ_generate_multitask_sequences` (train, tuning) | ported | `Pretrain` | Every sampler knob passes through (`SAMPLER_KEYS`); production uses EveryQuery's defaults. Sequences are deleted after training unless `keep_sequences=true` (prediction never reads them) |
| `EQ_train --config-name=conditional_multitask_ar_config` | ported | `Pretrain` | Default config is upstream's production one; tests use upstream's `_demo_train_conditional_multitask_ar` with the overrides in `tests/e2e.py:TINY` |
| `EQ_predict_multitask` | ported | `Predict` | Called once per requested split with the translator's grid. Only `tuning` / `held_out` can be scored (upstream refuses `train`) |
| `EQ_generate_evaluation_query_sequences` | omitted | — | It labels every grid row from the future of the data; a zero-shot grid must not, so the translator writes the grid itself (docs/TASK_TRANSLATOR.md §2) |
| `predict/external_tasks/aces_to_eq.py` | omitted | — | It copies ACES labels onto EveryQuery rows; it does not translate the task |
| `predict/external_tasks/process_composite.py` (or/max/sum aggregation) | adapted | `aces_to_eq/decode.py` | Noisy-OR over a label's nodes, recorded as a `model_assumption` step |
| `EQ_evaluate_multitask` | omitted | — | Evaluation is meds-evaluation over `predictions.parquet` (MEDS-DEV) |
| ACES → EveryQuery task translation | new | `src/everyquery/aces_to_eq/`, docs/TASK_TRANSLATOR.md | Model-specific adapter on aces-relaxations; separable into its own repository like aces-to-motor |

## Zero-shot task translation

- Query language of the model: `P(code or ontology node occurs in one open window | history, forced
  answers about earlier windows)`. A window opens at `t₀ + delay` or at the first start event after `t₀`,
  and closes at `start + duration` or at the first bound event after the start; both ends are open
  (docs/TASK_TRANSLATOR.md §2).
- Task → inference target: the criteria are rebased on the prediction time (`aces_to_eq/rebase.py`,
  label-preserving on the extracted cohort, tested against ACES), checked with
  `aces_relaxations.degeneracies` and `normalize`, then planned (`aces_to_eq/plan.py`):
  - the label branch becomes one EveryQuery window;
  - *never* / *ever* criteria become conditioning queries with forced answers;
  - an *ever* criterion implied by the label becomes the ratio rule's denominator.

  The plan is written as a `QuerySeqSchema` grid whose `answers[-1]` is a constant placeholder.
- Raw outputs and decoding: `EQ_predict_multitask` returns one probability per (row, node).
  `decode` takes a noisy-OR within a label group and a product across groups, applies the ratio rule
  `P(L)/P(S)`, and gives rows without history the mean scored probability (declared in `coverage.json`
  and `relaxations.yaml`).
- Relaxations per evaluated task:
  - `mortality/in_icu/first_24h`:
    - rebase, `exact`;
    - normalize, `exact`;
    - competing-risk bound, `strengthening` (ties only);
    - two *never* conditions, `exact`;
    - the bounding-event realizability criterion dropped, `unknown`.

    On the synthetic cohort the plan's label equals ACES's on every row (tests/test_translator.py).
  - `abnormal_lab/.../hyponatremia/first_24h`:
    - rebase, `exact`;
    - normalize, `exact`;
    - value bins straddling 135 mEq/L excluded, `strengthening`: 96 of 136 positives kept on the
      synthetic cohort;
    - noisy-OR over bins, `unknown`;
    - three *never* conditions, `exact`;
    - ratio rule for "at least one sodium", `exact` identity.
  - Neither task is `exact: true`.
- Tasks rejected as not posable: a label matching no vocabulary code raises `UnposableTask` (tested);
  so do tasks aces-relaxations finds degenerate or cannot normalize. Both MEDS-DEV tasks above become
  posable only after the rebase pass: unrebased, aces-relaxations rejects in-ICU mortality as "not
  guaranteeably future-only".

## Inputs and predicates

- MEDS assumptions: MEDS 0.4 (`meds==0.4.1`, EveryQuery's requirement); splits `train` / `tuning` /
  `held_out`. History is every event with `time <= prediction_time` (meds-torch-data), matching ACES's
  end-inclusive input window.
- Required predicate names: none; the model reads whatever predicates the task's criteria use. For MEDS-DEV
  tasks those are the dataset's `predicates.yaml` names (`icu_admission`, `icu_discharge`,
  `hospital_admission`, `hospital_discharge`, lab predicates, …).
- Predicate interpretation (`aces_to_eq/vocab.py`):
  - a vocabulary leaf matches a plain predicate when its base code (without the `//value_[lo,hi)` bin)
    matches the code, regex, or any-list;
  - value bounds keep only the bins wholly inside them;
  - matched leaves are covered by the maximal ontology nodes contained in them, preferring the most
    specific node when closures are equal;
  - static predicates and `other_cols` are unsupported and recorded.

## Intermediate artifacts

| Command | Payload format/version | Compatibility check | Inputs/provenance |
|---|---|---|---|
| preprocess_data | `everyquery-data/v1`: `intermediate/` (filtered, binned MEDS), `cohort/` (tensorized), `ontology/` | — | MEDS dir, filter thresholds, fit scope (train split), predicates digest |
| pretrain | `everyquery-pretrained/v1`: `run/` (checkpoints, resolved config), `pretrain.json` | data artifact type and format | sampler settings, train config and overrides |
| predict | `meds-evaluation-binary/v1`: `predictions.parquet`, `coverage.json`, `bundle/` (`plan.json`, `task/rebased_task.yaml`, `grid/*.arrow`, `raw.arrow`, `index.arrow`, `relaxations.yaml`) | data and pretrained artifact type and format | task provenance and `semantics_digest`, splits |

## Scientific deviations

- The task is answered as the decoded quantity in `relaxations.yaml`, not as the ACES label itself.
  Every difference is a ledger step.
- Conditioning answers are forced from the task's criteria rather than taken from the data
  (EveryQuery's evaluation grids teacher-force the truth). On the upstream-extracted cohort those
  answers are true by construction, which the tests check (`conditions_hold`).
- Rows with no history at their prediction time cannot be scored by EveryQuery's loader (it crashes
  on them) and get the mean scored probability.
- `predict` copies the index's `boolean_value` into `predictions.parquet` after the probabilities are
  computed, because meds-evaluation requires it and MEDS-DEV passes nothing else. The template's SPEC
  §2.4 should say so explicitly (reported upstream).

## Verification

### Primary behavior

- Signal and expected behavior: in `tests/synthetic_ehr.py` a hidden risk state shows in the history
  (`RISK//HIGH`, lower sodium, higher heart rate) and drives ICU death. Pretrained without any task,
  EveryQuery must rank deaths for MEDS-DEV's in-ICU mortality task, asked through the translator.
- How the signal enters the model: `RISK//HIGH` and the binned sodium and heart-rate codes are in the
  vocabulary (asserted). The label is posed on `MEDS_DEATH` with the conditions in the ledger, and every
  row is scored by EveryQuery, not by the fallback (asserted).
- Example generator used or adaptation made: replaced. `tests/signal.py`'s label-only cohort has no
  future to pretrain on, and no ACES task to translate.
- Positive-control result: held-out AUROC 0.713 (145 rows, 54 positive), every row scored by EveryQuery. Three repeated pretrainings on identical data gave 0.701–0.730.
- Negative-control result: in the control cohort death is drawn independently of everything recorded,
  so nothing in the history can rank it: AUROC 0.488 (139 rows, 42 positive). The test requires the control's
  AUROC to be at most 0.62 and at least 0.1 below the signal's.
- Test-scale training: the upstream demo config validates on 2 batches after every training batch and
  keeps the best of those noisy losses. That once selected an unlearned early checkpoint (AUROC 0.43 on a
  run otherwise identical to a 0.72 one). The tests validate the whole tuning split once per epoch
  instead (`tests/e2e.py:TINY`).

| Suite/run | Exact command | Pass/skip counts | Coverage/result |
|---|---|---|---|
| Local | `uv run pytest -rs` | 16 passed, 2 skipped (`meds_dev` / `real_data` markers not selected) | all held-out keys covered; signal AUROC 0.713, control 0.488 |
| Local, CPU only (`CUDA_VISIBLE_DEVICES= taskset -c 0-3`) | `uv run --locked pytest -rs` | 16 passed, 2 skipped, 29.5 min | same chain on 4 CPU cores; the two full pipelines take 872 s and 841 s |
| GitHub Actions (ubuntu-latest, x86_64, no GPU, no secrets) | `uv sync --locked --extra test && uv run --locked pytest -rs` | see the "Model contract" workflow | aces-relaxations (private) installed from `vendor/` |
| MEDS-DEV | `uv run pytest -m meds_dev -rs` | 1 passed | `mode=full` through MEDS-DEV @ 19a8aa3 (PR #330, `{task_criteria_path}`); predictions cover every held-out key |
| MIMIC-IV demo | `uv run pytest -m real_data -rs` | not run (requires human approval) | — |
| Full target dataset (name/revision: not selected) | not run | — | — |

## Review gates

| Gate | Evidence reviewed | Reviewer/approval | Date or reference |
|---|---|---|---|
| Before MIMIC-IV demo | Source fidelity, local/MEDS-DEV results, predicates, demo plan | awaiting human review | — |
| Before full target dataset | Demo result, target-dataset/task/predicate compatibility, access, full-run resources | not reached | — |

## Resource measurements

| Environment/command | Wall seconds | Peak tree PSS bytes | Peak tree RSS bytes | GPU bytes |
|---|---:|---:|---:|---:|
| preprocess_data, synthetic cohort (540 subjects), GB10 | 15.5 | 1,684,441,088 | 2,513,260,544 | not measured |
| pretrain, `tests/e2e.py:TINY` (6000 sequences, 5 epochs) | 62.6 | 3,151,422,464 | 3,748,282,368 | not measured |
| predict, in-ICU mortality, 145 held-out rows | 5.6 | 2,597,352,448 | 3,284,361,216 | not measured |

## Environment and provenance

- Model commit and dirty state: recorded per artifact in `manifest.yaml` (`code`).
- Dataset/task identifiers: synthetic cohort (`tests/synthetic_ehr.py`, seed 0); MEDS-DEV
  `mortality/in_icu/first_24h` and `abnormal_lab/blood_chemistry/hyponatremia/first_24h` copied verbatim
  from MEDS-DEV @ 19a8aa3 into `tests/tasks/`.
- Dataset, task, and predicate revisions: as above; synthetic predicates in `tests/tasks/predicates.yaml`.
- Full-data task-selection repository commit: not reached.
- Shared task-bundle identifier/path: not reached.
- Task-bundle `tasks.yaml` SHA-256: not reached.
- Cluster checkout commit and job IDs: not reached.
- Structured-result branch/PR: not reached.
- Dependency/platform/hardware summary: Python 3.12, torch 2.14.1+cu130, NVIDIA GB10 (aarch64), `uv.lock`.

## Template inconsistencies found (template @ a9b58dd, worked around here)

- The rendered `model.yaml` publishes `predict` into `{output_dir}`. The atomic artifact replace deletes
  MEDS-DEV's `cmd.sh` / `.done` there, so this repository uses `{output_dir}/predictions`.
- The rendered `tests/test_operations.py` dry run fails unless `MEDS_ROOT` / `LABELS_DIR` /
  `TASK_CRITERIA_FILE` are set and `meds-model` is on `PATH`; this repository sets both in the test.
- The template CLI parses values as JSON, so MEDS-DEV's `splits=[{split}]` arrives as the string
  `"[held_out]"`. `read_index` then matches no split and **silently falls back to every labels file**,
  train included. This repository parses Hydra-style lists and refuses rows outside the requested splits.
- The contract's key check (`assert_prediction_keys`) reads every parquet under the predictions
  directory, so a predictions artifact can hold only one keyed parquet. That is why `bundle/` uses Arrow
  IPC.
- SPEC §2.4 says zero-shot commands read only key columns, but meds-evaluation requires `boolean_value`
  in the predictions file and MEDS-DEV passes nothing else. The spec should allow an explicit
  evaluation pass-through after prediction, which is what `predict` does here.

## Known limitations

- Value thresholds that fall inside a decile bin lose that bin (`strengthening`). How much depends on the
  data: 30% of positives on the synthetic hyponatremia task. Weighting the straddling bin by the fraction
  below the threshold is the planned fix (docs/TASK_TRANSLATOR.md §9).
- An *ever* criterion over several nodes cannot be forced, and is dropped unless the ratio rule applies.
- Chains with more than one event hop fall back to `last_link_target` (stationarity, `unknown`).
- At most `max_windows − 1` conditions (4 with upstream's config); the rest are dropped and recorded.
- EveryQuery records the absolute paths of the data artifact at training time, so `data/` must not move
  between `pretrain` and `predict`. MEDS-DEV's `model_initialization_dir` threading satisfies this.
- The rebase pass and the competing-risk bound rule are model-independent and belong in
  aces-relaxations.
