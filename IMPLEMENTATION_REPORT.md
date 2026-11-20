# Implementation report: EveryQuery

## Source

- Paper/repository: https://github.com/payalchandak/EveryQuery @ v0.7.0 (13d7df8)
- Exact revision/version:
  - EveryQuery `0.7.0` from PyPI, which is commit `13d7df8155429aa2c70d59ec26e35b5684d54ce2` (EQ-multitask,
    `ConditionalMultitaskARModel`), the revision this package was written against.
  - aces-relaxations `0.1.0` from PyPI (tag `v0.1.0`). Its source is unchanged since
    `adf435787169047c6e0de662461b4c0d9932608e`, the revision used before; the commits in between only
    change CI and dependency pins.
  - meds-algorithm `0.4.0a5` (contract 4) at run time. The tests install it from commit `fa8cdfad1`, the
    first with the temporal-leakage conformance checks, through `[tool.uv.sources]`.
  - Template: `McDermottHealthAI/MEDS_algorithm_template@v0.4.0a2-4-g731e759` (`.copier-answers.yml`).
  - The resolved environment is `uv.lock`.

## Scientific assumptions and decisions

- Mode: confirmation required (default).
- Unresolved blocking questions: none.
- Provisional choices still requiring review before a faithful-reproduction claim: the seeding change in
  the first row below.

| Missing/conflicting detail | Sources consulted | Options and scientific consequences | Choice/rationale and status | User decision or source resolution | Affected code/tests/results |
|---|---|---|---|---|---|
| Seeds of the sampler and of `EQ_train` | `sample_multitask_sequences_config.yaml` (`seed: 1`), `conditional_multitask_ar_config.yaml` (`seed: 140799`), contract `ExecutionOptions.seed` | (a) keep EveryQuery's shipped seeds, so the request's seed has no effect and conformance reruns cannot vary it; (b) pass the request's seed to both | (b). The conformance suite reruns the lifecycle and compares predictions, which needs the run to be a function of its recorded seed. Awaiting confirmation | Not yet reviewed; introduced by the migration to the typed contract | `EveryQuery.pretrain`; every result below uses seed 0 |
| Conditioning answers | `multitask_eval_dataset.py`, `predict_multitask.py`, docs/TASK_TRANSLATOR.md section 5 | Teacher-force the truth (EveryQuery's evaluation grids, reads the future) or force the answers the task's criteria require | Forced from the criteria: every index row was extracted by ACES, so the criteria hold on it. Carried over unchanged from the pre-migration implementation | Carried over | `aces_to_eq/plan.py`; `conditions_hold` in tests/test_translator.py |
| Rows without history at the prediction time | EveryQuery's loader (fails on such rows) | Fail, or give them a data-free value | The mean scored probability, declared in `coverage.json` and `relaxations.yaml`. Carried over unchanged | Carried over | `aces_to_eq/decode.py` |
| Ontology construction arguments | `EQ_build_ontology` | Shipped defaults or explicit values | `decay=0.5`, `subtree_suffix=ANY`, fixed in `preprocess_data`. Carried over unchanged | Carried over | `EveryQuery.preprocess_data` |

## Profile choices

### zero_shot_direct

- Lifecycle justification: EveryQuery is pretrained self-supervised (`EQ_generate_multitask_sequences` +
  `EQ_train`) and is never trained on a task's labels, so it is zero-shot. It answers task-derived queries
  directly ("does code *c* occur in window *W*, given these answers about earlier windows?"); it does not
  generate futures. So it is `zero_shot_direct`, not `zero_shot_materialized`, which is for algorithms
  that materialize futures with a task-independent inference step.
- Implemented profile methods, algorithm-owned configuration and payload formats: `EveryQuery`
  (`src/everyquery/everyquery.py`) implements `preprocess_data` (`everyquery-data/v1`), `pretrain`
  (`everyquery-pretrained/v1`) and `predict_zero_shot_direct` (`meds-evaluation-binary/v1`), configured by
  the frozen `EveryQueryConfig` and its nested `SamplerConfig` (`src/everyquery/config.py`). Every default
  is EveryQuery's own.
- Frozen/fitted parameters and permitted label access: preprocessing fits the vocabulary, the value bins
  and the ontology on the train split. Pretraining fits the model on the train split and selects the
  checkpoint on the tuning split, without any task or label. Prediction fits nothing. No step reads a
  label: prediction receives the index keys only, and the runner attaches `boolean_value` after it has
  validated the probabilities.
- Local and MEDS-DEV evidence for this profile: see **Verification**.

## Source-element ledger

| Source element | Status: ported/adapted/omitted | Implementation evidence | Justification/deviation |
|---|---|---|---|
| `EQ_process_data` (MEDS-Transforms filtering, decile value binning, timeline tokens, MTD tensorization) | ported (called as is) | `EveryQuery.preprocess_data` in `src/everyquery/everyquery.py` | Filter thresholds exposed as `min_subjects_per_code` / `min_events_per_subject` (EveryQuery's own environment variables); production defaults 1000 / 10 unchanged |
| `EQ_build_ontology` | ported | `EveryQuery.preprocess_data` (decay 0.5, `subtree_suffix=ANY`) | Built in `preprocess_data`, not `pretrain`: it is a function of the vocabulary only, and EveryQuery records its absolute path, which must be the published data artifact |
| `EQ_generate_multitask_sequences` (train, tuning) | ported | `EveryQuery.pretrain` | Every sampler argument is a field of `SamplerConfig`; unset fields keep EveryQuery's defaults. The sampler's seed is the request's seed. Sequences are deleted after training unless `keep_sequences` is set (prediction never reads them) |
| `EQ_train --config-name=conditional_multitask_ar_config` | ported | `EveryQuery.pretrain` | Seeded with the request's seed. Default config is upstream's production one; tests use upstream's `_demo_train_conditional_multitask_ar` with the overrides in `tests/e2e.py:TINY` |
| `EQ_predict_multitask` | ported | `EveryQuery.predict_zero_shot_direct` | Called once per requested split with the translator's grid. Only `tuning` / `held_out` can be scored (upstream refuses `train`) |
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
| preprocess_data | `everyquery-data/v1`: `intermediate/` (filtered, binned MEDS), `cohort/` (tensorized), `ontology/` | — | Runner: MEDS dir, predicates digest, resolved configuration |
| pretrain | `everyquery-pretrained/v1`: `run/` (checkpoints, resolved config) | `validate_inputs`: the data artifact's type and payload format | Runner: manifest digest of the data artifact, resolved configuration, seed |
| predict_zero_shot_direct | `meds-evaluation-binary/v1`: `predictions.parquet`, `coverage.json`, `relaxations.yaml`, `bundle/` (`plan.json`, `task/rebased_task.yaml`, `grid/*.arrow`, `raw.arrow`, `index.arrow`) | `validate_inputs`: both input artifacts' type and payload format, and the default rule that the pretrained artifact was produced by this algorithm with the same configuration | Runner: task provenance and `semantics_digest`, index keys digest, splits |

The runner writes `manifest.yaml`, `config.json` and `request.json` into every artifact.

## Scientific deviations

- The task is answered as the decoded quantity in `relaxations.yaml`, not as the ACES label itself.
  Every difference is a ledger step.
- Conditioning answers are forced from the task's criteria rather than taken from the data
  (EveryQuery's evaluation grids teacher-force the truth). On the upstream-extracted cohort those
  answers are true by construction, which the tests check (`conditions_hold`).
- Rows with no history at their prediction time cannot be scored by EveryQuery's loader (it fails
  on them) and get the mean scored probability.
- The sampler and the trainer are seeded with the request's seed (0 by default), not with EveryQuery's
  shipped seeds (1 and 140799).

## Verification

### Primary behavior

- Signal and expected behavior: in `tests/synthetic_ehr.py` a hidden risk state shows in the history
  (`RISK//HIGH`, lower sodium, higher heart rate) and drives ICU death. Pretrained without any task,
  EveryQuery must rank deaths for MEDS-DEV's in-ICU mortality task, asked through the translator.
- How the signal enters the algorithm's selected codes/features: `RISK//HIGH` is in the vocabulary
  (asserted). The label is posed on `MEDS_DEATH` with the conditions in the ledger, and every row is
  scored by EveryQuery, not by the fallback (asserted).
- Example generator used or adaptation made: replaced. The core signal fixture's label-only cohort has no
  future to pretrain on, and no ACES task to translate.
- Positive-control result: held-out AUROC 0.736 (145 rows, 54 positive), every row scored by EveryQuery.
  The future-rewritten rerun reproduced the same predictions.
- Shuffled-label negative-control result: the control is not a label shuffle but a cohort in which death is
  drawn independently of everything recorded, so nothing in the history can rank it: AUROC 0.525 (139
  rows, 42 positive). The test requires the control's AUROC to be at most 0.62 and at least 0.1 below the
  signal's.
- Test-scale training: the upstream demo config validates on 2 batches after every training batch and
  keeps the best of those noisy losses. That once selected an unlearned early checkpoint (AUROC 0.43 on a
  run otherwise identical to a 0.72 one). The tests validate the whole tuning split once per epoch
  instead (`tests/e2e.py:TINY`).

### Contract checks

- Label leakage: `test_end_to_end` reruns the whole lifecycle on inputs with every label column removed.
  Predictions cover every key and equal the original run's.
- Temporal leakage: `test_end_to_end` reruns the whole lifecycle on a copy of the dataset in which every
  held-out subject's events after its latest prediction time are deleted and replaced by random events.
  The 145 predictions are identical bit for bit (tolerance 0). The null-world test is skipped by the suite
  for zero-shot profiles, for which this rerun is the temporal check.
- Transductive fitting: `add_split_canaries` adds one canary event to every tuning and held-out subject.
  `fitted_codes` (`tests/e2e.py`) reads the cohort vocabulary, the MEDS-Transforms code metadata including
  the value bins, and the ontology. No canary appears in any of them.

| Suite/run | Exact command | Pass/skip counts | Coverage/result |
|---|---|---|---|
| Local (WSL Ubuntu, 12 CPU cores, no GPU) | `pytest -rs` | 16 passed, 3 skipped, 11.6 min | all held-out keys covered; signal AUROC 0.736, control 0.525. Skips: the null-world test (zero-shot profile, by design) and the unselected `meds_dev` / `real_data` gates |
| MEDS-DEV | `pytest -m meds_dev -rs` | 1 passed, 3.2 min | `mode=full` through MEDS-DEV @ 19a8aa3 (the revision pinned by the conformance suite, with the four-slot `commands` format); predictions cover every held-out key |
| Distribution | `bash scripts/check_distribution.sh` | passed | wheel built from the sdist, `twine check --strict`, installed in a clean environment from PyPI dependencies only |
| MIMIC-IV demo | `pytest -m real_data -rs` | not rerun after the migration | last run before the migration: 1 passed (see **MIMIC-IV demo**) |
| Full target dataset (name/revision: not selected) | not run | — | — |

## Review gates

| Gate | Evidence reviewed | Reviewer/approval | Date or reference |
|---|---|---|---|
| Before MIMIC-IV demo | Source fidelity, local/MEDS-DEV results, predicates, demo plan | approved before the migration (2026-10-20); not requested again for the migrated code | 2026-10-20 |
| Before full target dataset | Demo result, target-dataset/task/predicate compatibility, access, full-run resources | awaiting human review; no full-data run started | — |

## Resource measurements

Synthetic cohort (540 subjects), `tests/e2e.py:TINY`, WSL Ubuntu on 12 CPU cores, no GPU, from the first
`test_end_to_end` run.

| Environment/command | Wall seconds | Peak tree PSS bytes | Peak tree RSS bytes | GPU bytes |
|---|---:|---:|---:|---:|
| preprocess_data | 30.9 | 1,872,044,032 | 2,543,161,344 | no GPU |
| pretrain (6000 sequences, 5 epochs) | 132.0 | 2,833,613,824 | 3,246,587,904 | no GPU |
| predict_zero_shot_direct, in-ICU mortality, 145 held-out rows | 9.1 | 1,681,671,168 | 2,096,336,896 | no GPU |

EveryQuery runs in subprocesses of each step; the manifests record whether the sampled memory includes
them.

## Environment and provenance

- Algorithm commit and dirty state: recorded per artifact in `manifest.yaml` (`code`).
- Dataset/task identifiers: synthetic cohort (`tests/synthetic_ehr.py`, seed 0); MEDS-DEV
  `mortality/in_icu/first_24h` and `abnormal_lab/blood_chemistry/hyponatremia/first_24h` copied verbatim
  from MEDS-DEV @ 19a8aa3 into `tests/tasks/`.
- Dataset, task, and predicate revisions: as above; synthetic predicates in `tests/tasks/predicates.yaml`.
- Task-bundle kind (clinical ACES tasks / sampled code-by-horizon tasks) and the commit of the tool that built it: not reached.
- Shared task-bundle identifier/path: not reached.
- Digest of the bundle's task definitions: not reached.
- Cluster checkout commit and job IDs: not reached.
- Structured-result branch/PR: not reached.
- Dependency/platform/hardware summary: Python 3.12.3, torch 2.15.0 (CPU), polars 1.44.2, es-aces 0.8.1,
  WSL Ubuntu x86_64, `uv.lock`.

## MIMIC-IV demo

This section reports the last demo run, made **before** the migration to the typed contract (EveryQuery at
the same commit, aces-relaxations at `adf4357`, the previous template). It has not been rerun on the
migrated code.

- Dataset: the shared MIMIC-IV demo built by MEDS-DEV's `meds-dev-dataset` (`dataset.json`: MIMIC-IV
  `3.1:0.1.0`, ETL `MEDS_transforms 0.6.2`, MEDS `0.4.1`), passed with `MEDS_DEMO_DIR`.
- Task and predicates: MEDS-DEV @ `19a8aa3417fae3586b2e8f0f17aba19ddb0560d4` (PR #330 head, pinned by
  the pre-migration `tests/integration.py`). `mortality/in_icu/first_24h.yaml` has digest `sha256:08f1a9fd…c800f`, and
  `datasets/MIMIC-IV/predicates.yaml` has digest `sha256:f51853db…b301d`. The task's semantics digest is
  `sha256:ea564f89…dad13`. Labels come from MEDS-DEV's own `meds-dev-task`.
- Cohort (ACES, upstream):

| Split | Rows | Positives | Subjects |
|---|---:|---:|---:|
| train | 60 | 8 | 47 |
| tuning | 8 | 1 | 5 |
| held_out | 6 | 0 | 4 |

- Key coverage: 6 of 6 held-out keys are predicted, all scored by EveryQuery with no fallback. Keys are
  unique and match the labels exactly (`assert_prediction_keys`). The predictions conform to
  meds-evaluation's `PredictionSchema`.
- AUROC (informational): undefined, because the held-out split has no positive. Predicted
  probabilities range from 0.155 to 0.292. The model is the `TINY` test-scale one, not a scientific
  result.
- Translation on real data: the plan is the design doc's worked example (§7.1). Against the ACES labels
  of all 74 cohort rows (every split), EveryQuery's window semantics give the same label on 74 of 74
  rows (9 positive), and every forced condition is true on 74 of 74 rows. There were no timestamp ties,
  so the competing-risk bound lost nothing on this cohort.
- `relaxations.yaml` (then under `predictions/bundle/`), `exact: false`:

| Step | Kind | Direction | Detail |
|---|---|---|---|
| `rebase_on_prediction_time` | label_preserving | exact | `gap`: (trigger, trigger + 2 days] → (input.end, input.end + 1 day] |
| `normalize` | label_preserving | exact | re-rooted at the prediction time |
| `competing_risk_bound` | approximation | strengthening | death removed from the bound `discharge_or_death`; exact except ties |
| `condition_never` | label_preserving | exact | `discharge_or_death` never in the first day: forced NO on `ICU_DISCHARGE`, `MEDS_DEATH` |
| `condition_never` | label_preserving | exact | `icu_admission` never in the first day: forced NO on `ICU_ADMISSION` |
| `dropped_criterion` | approximation | unknown | realizability "at least one `discharge_or_death`" spans two nodes |

  Decoded quantity: `P(MEDS_DEATH in (t0 + 1d, next ICU_DISCHARGE) | ICU_DISCHARGE=NO; MEDS_DEATH=NO;
  ICU_ADMISSION=NO)`.
- Failures and fixes: none in the demo run itself, and no change was needed between the synthetic
  gates and the demo. Without the rebase pre-pass, aces-relaxations rejects this task as not
  future-only.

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
- The MEDS-DEV descriptor (`algorithms/zero_shot_direct/model.yaml`) uses MEDS-DEV's four-slot `commands`
  format, which the template and its conformance test require. MEDS-DEV's `dev` branch has since replaced
  that format with `profile` and `steps`, so registering there needs a separately written descriptor.
