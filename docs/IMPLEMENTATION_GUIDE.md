# Implementation guide

## 1. Inspect the source

Source: `https://github.com/payalchandak/EveryQuery @ 13d7df8`

Read the paper, supplement, repository, configs, data preparation, checkpoints, and evaluation code.
Build a source-element inventory before implementation; do not infer the model solely from its headline
architecture.

## 2. Justify the model profile

This repository selected the `zero_shot_direct` model profile. Confirm that its commands match the source's actual
training and prediction lifecycle. Record the justification in `IMPLEMENTATION_REPORT.md`; do not change
graphs merely to avoid implementing a stage.

## 3. Map inputs

Document how MEDS events and task timepoints enter the model. If dataset predicates are useful, accept
`external_predicates_file`, declare which names are required, and implement their interpretation in
model-owned code. Reuse MEDS-DEV's MIMIC predicates for the demo test. Do not create a generic feature
format in the contract package.

The full-data target may be any suitable MEDS dataset, such as MIMIC-IV or NWICU. Record its name,
revision, and MEDS location. Validate its codes, units, task definitions, and label mappings; reuse its
MEDS-DEV predicates when available, or supply reviewed external predicates with recorded provenance.
Keep dataset-specific mappings in configuration or model-owned code. Passing the MIMIC-IV demo does not
establish compatibility with another dataset; keep the provided demo code and predicates unchanged.

## 4. Implement commands

Implement every class registered in `COMMANDS`. Preserve standard external arguments. Choose and version
intermediate payload formats, reject incompatible inputs before expensive work, publish atomically, and
record input digests and measurements. Frameworks, subprocesses, services, batching, and non-batched
systems are all allowed.

### Zero-shot: task in, probabilities out

This profile receives the task itself (SPEC.md sections 2.4 and 3.1). The contract requires only the task
argument, a label-blind index, the semantics digest, complete predictions, and `relaxations.yaml`. How
the model gets from the task to predictions is its own.

This profile is for models that **answer queries directly** (for example, MOTOR's time-to-event hazards or
EveryQuery's code-in-window probabilities). If the model instead generates futures and evaluates the task
on them, it belongs in `zero_shot_materialized`. The recommended shape is an `aces-to-<model>` adapter
built on [`aces-relaxations`](https://github.com/McDermottHealthAI/aces-relaxations), with three steps,
all inside `predict`:

```python
from abc import ABC, abstractmethod
from pathlib import Path

import polars as pl

from meds_model_contract import RelaxationLedger, TaskSpec


class ZeroShotTranslator(ABC):
    """A recommended shape for a zero-shot model; not part of the contract."""

    @abstractmethod
    def encode(self, task: TaskSpec, index: pl.DataFrame, model_dir: Path, output_dir: Path) -> RelaxationLedger:
        """Write the model's query for `task` over `index` (keys only) and return its ledger."""

    @abstractmethod
    def infer(self, encoded_dir: Path, data_dir: Path, model_dir: Path, output_dir: Path) -> None:
        """Run the pretrained model on the query and write its raw outputs."""

    @abstractmethod
    def decode(self, encoded_dir: Path, inference_dir: Path, index: pl.DataFrame) -> pl.DataFrame:
        """Return `index` with `predicted_boolean_probability` for every key, joined by key."""
```

1. **`encode`** turns the ACES task (`TaskSpec`: criteria plus predicates) and the label-blind index
   (`read_index`) into the model's query. Use aces-relaxations to reason about the task before any data is
   seen:
   - reject tasks that are not future-only (`validate_future_only`) or are degenerate (`degeneracies`);
   - apply the label-preserving rewrites (`require_bounding_events`, `normalize`);
   - then apply whichever approximations the model's query language needs (`simplify_constraints`,
     `last_link_target`), plus the model's own assumptions, such as restricting predicates to its
     vocabulary.

   Record each step in the ledger as it is applied; do not hard-code the ledger. aces-relaxations is
   pre-1.0, so pin the exact version or commit in `requirements.txt`.
2. **`infer`** runs the pretrained model on that query and writes its raw outputs.
3. **`decode`** turns raw outputs into `predicted_boolean_probability` for every index key. Validate with
   `check_decoded`.

The contract does not validate ledger steps. The recommended keys for each step are `name`, `kind`,
`direction`, and `detail`:

| `kind` | Meaning | `direction` |
|---|---|---|
| `label_preserving` | a rewrite that changes no label on extracted rows (`normalize`, `require_bounding_events`) | `exact` |
| `approximation` | a task rewrite with a known effect (`simplify_constraints`, `last_link_target`) | `exact`, `weakening` (superset of positives), or `strengthening` (subset) |
| `model_assumption` | what the query language forces (vocabulary restriction, dropping criteria, independence between codes) | usually `unknown` |

For example, [`aces-to-motor`](https://github.com/McDermottHealthAI/aces-to-motor) is a MOTOR adapter. It
is model-specific and not part of this template. Its fixed pipeline maps onto these steps:

| aces-to-motor step | `kind` | `direction` |
|---|---|---|
| `require_bounding_events`, `normalize` | `label_preserving` | `exact` |
| vocabulary restriction (unmatched predicate -> `marginal`) | `model_assumption` | `unknown` |
| `label_only`: drop inclusion/exclusion and bounding-event branches | `model_assumption` | `unknown` |
| `last_link_target` + TTE stationarity (label window promoted to start now) | `approximation` / `model_assumption` | `exact` only when `last_link_target` reports it and no window is discarded; otherwise `unknown` |
| decode `and`/`or` under independence; same-timestamp `and` -> within-window `and` | `model_assumption` | `unknown` / `weakening` |

Record the model's whole query language in `IMPLEMENTATION_REPORT.md`, and which MEDS-DEV and benchmark
tasks it can answer exactly, approximately, or not at all.

Publish the query, the raw outputs, and `relaxations.yaml` inside the predictions artifact (for example in
a `bundle/` subdirectory), so decode choices stay inspectable.

## 5. Complete operational interfaces

Finalize `model.yaml`, `requirements.txt`, `tests/e2e.py`, and `slurm/config.sh`. The local adapter runs the
real model profile. The MEDS-DEV adapter supplies its isolated invocation. The MIMIC adapter locates/builds the demo
and the pinned `mortality/in_icu/first_24h` task through MEDS-DEV and reuses its predicates.

`tests/test_end_to_end.py` also checks label leakage and transductive fitting on the same run, so the
local adapter must:

- return the exact `predict` arguments it used (`E2EResult.predict_arguments`). `predict` is rerun on an
  index with no label column and must still cover every key, so make `predict` work on unlabelled data.
  `attach_ground_truth` already does.
- apply `tests.signal.add_split_canaries` to its MEDS fixture before running the commands, and return the
  canaries (`E2EResult.canaries`).
- implement `fitted_codes`: every code the model fitted a population statistic for (vocabulary, frequency
  table, selected features, bins), read from its artifacts. No canary may appear there.

Complete `tests/test_primary_behavior.py`; its initial failure is intentional. The template provides the
small `tests.signal.build_signal_dataset` example, in which one code alone predicts a binary label while
history length and signal position do not leak the label. Use it unchanged, adapt its codes, or replace it
when the model requires a fixed vocabulary, selected codes, predicates, derived features, numeric values,
or another valid MEDS construction. The test must explicitly show that the signal survives the model's
real selection/featurization layer, exercise the real model profile, and include a shuffled-label negative control.
Use a profile-appropriate behavioral assertion: supervised/fine-tuned/probe models should learn the
signal, while zero-shot or packaged models should demonstrate their claimed response without pretending
to train.

## 6. Follow the staged verification workflow

Advance in this order. Each automated stage must pass before the next one starts.

1. **Local gate:** run `uv run pytest -rs`. This exercises the contract and the model-owned basic
   end-to-end adapter on a small synthetic fixture. Return `E2EResult` from that adapter so the test can
   compare actual prediction keys with the requested label index and evaluated splits. It also runs the
   required primary-behavior test; structural conformance alone does not pass this gate.
2. **MEDS-DEV gate:** run `uv run pytest -m meds_dev -rs`. This verifies installation and the command
   strings in `model.yaml` through MEDS-DEV's isolated execution path. Return `MEDSDevRun` from its adapter
   with the invocation, prediction directory, requested label index, and evaluated splits.
3. **Pre-demo report and human gate:** complete the source ledger, scientific deviations, input mapping,
   predicate interpretation, the results from the first two gates, and the proposed MIMIC-IV demo execution plan
   in `IMPLEMENTATION_REPORT.md`. Ask a human to review this evidence and the selected predicates before
   accessing or running MIMIC-IV.
4. **MIMIC-IV demo gate:** after approval, run `uv run pytest -m real_data -rs`. This builds or reuses the
   MEDS-DEV demo, derives labels with `mortality/in_icu/first_24h`, reuses MEDS-DEV's MIMIC-IV predicates,
   and runs the complete selected model profile. The purpose is to expose scale-dependent pipeline, resource,
   serialization, and key-coverage failures before a full-data run.
5. **Demo report and human gate:** add the exact demo revision, task and predicate provenance, cohort
   counts, prediction-key coverage, measurements, failures, and fixes to the report. A human decides
   whether the evidence is sufficient, reviews target-dataset/task/predicate compatibility and the shared
   full-data task bundle, and approves access, resources, and launch for the selected full dataset.
6. **Commit and synchronize:** before submitting cluster jobs, commit the implementation, configuration,
   and report-so-far; push the commit to GitHub; and record its immutable commit SHA. The cluster must run
   that SHA from a clean checkout. The external task bundle is not committed.
7. **Full target-dataset run:** run the approved shared task bundle for the selected dataset on the
   authorized full dataset, normally through the SLURM interface. The bundle is built once upstream, for
   every model alike. Its tasks are either clinical tasks defined and extracted with
   [ACES](https://eventstreamaces.readthedocs.io/), or randomly sampled code-by-horizon tasks (generated with
   [meds-random-task-sampler](https://github.com/florian6973/meds-random-task-sampler) and selected with
   [meds-task-selection](https://github.com/florian6973/meds-task-selection)). It contains each
   task's definition and its per-task index/labels; zero-shot models also need each task's ACES criteria.
   If a compatible bundle is not available, report that blocker before launching. Pass its path
   explicitly in configuration; do not copy it into the model repository. Record the commit of the tool
   that built the bundle, a digest of its task definitions, the bundle identifier/path, dataset
   name/revision, predicate provenance, model commit, exact command/configuration, job IDs, and structured
   run evidence. Every model comparison on the same dataset must use the same
   reviewed bundle. Do not treat the demo result as a scientific result.
8. **Final report and result synchronization:** add per-task and aggregate full-data cohort/output counts,
   measurements, scientific results, deviations, failures, and limitations. Run `scripts/github-sync.sh
   <run-id>` to publish the structured result on its isolated run branch and open a draft PR for human
   review. Raw dataset records, labels containing sensitive data, checkpoints, credentials, and raw logs remain
   outside Git.

Final predictions at every data gate must exactly cover the requested keys without relying on order. Do
not assert portable performance thresholds; record wall time, process-tree PSS/RSS, GPU metrics,
environment, and scale. Remove all placeholders and set `IS_STUB = False` only when the implemented model profile
passes the applicable pre-demo gates; real-data access remains separately human-approved.

### MIMIC-IV demo task scope

The required demo task is `mortality/in_icu/first_24h`. It exercises an ICU trigger, a 24-hour input
window, exclusions, binary labels, prediction-time alignment, and the MEDS-DEV predicate overlay while
remaining a single deterministic smoke test.

MEDS-DEV also currently declares these MIMIC-IV-supported candidates: anemia, leukocytosis,
thrombocytopenia, hypotension, hyponatremia, metabolic acidosis, and elevated creatinine, all under their
respective `abnormal_lab/.../first_24h` task paths. They are optional task-coverage tests, not required demo
gates. Add one only when it is relevant to the model and its task definition resolves cleanly against the
current MEDS-DEV MIMIC predicates and produces a non-degenerate demo cohort. Record the exact task revision
rather than copying its dataset knowledge into this repository. These demo tasks are independent of the
full-data task bundle: the demo validates execution and scale transition, while the frozen full-data
bundle supports consistent model evaluation.
