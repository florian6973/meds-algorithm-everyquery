# Changes

## 0.1.4

- Prediction no longer holds the whole dataset in memory to find which index rows have history at the prediction
  time (`scorable_index`). It grouped every subject's events of every split, train included, in memory: on
  MIMIC-IV each task's predict job peaked at ~27 GB, flat across tasks. It now reads only `subject_id` and `time`,
  keeps only the index's subjects before the group-by, and runs on Polars' streaming engine (synthetic 60M events:
  2.04 GB -> 0.43 GB, same output). Train rows are still labelled and refused.

## 0.1.3

- Criteria on ACES's built-in `_ANY_EVENT` (every event but `MEDS_BIRTH`) no longer crash the task translator
  (`KeyError: '_ANY_EVENT'`): it is not a predicate, and the planner looked it up as one. MEDS-DEV's FoMoH
  new-diagnosis tasks use it. Before the prediction time it is upstream cohort selection, as any such window; after
  it ("the record continues") it is a `dropped_criterion` step, since EveryQuery answers about one code or node
  and has no "any event" node to force. Every cohort row satisfies it anyway. A window bounded by `_ANY_EVENT` in a
  criterion is dropped the same way ("no window form").
- `n_subjects_per_shard` sets the shard size of the re-sharding (`do_reshard: true`); `None` keeps EveryQuery's
  10,000. Every MEDS-Transforms stage and pretraining's labeling (Stage 4M) hold one whole shard, so memory
  grows with events per shard. On HIRID (~775M events, ~23,000 per subject) 10,000 subjects is ~200M events per
  shard: preprocessing (`bin_numeric_values`) and, without re-sharding, labeling ran out of 256 GB. EveryQuery
  hardcodes the size in `_reshard_data.yaml`, so the wrapper runs that same pipeline file with only the size
  changed and marks it done; `EQ_process_data` then skips its own re-sharding and tensorizes the result.

## 0.1.2

- The rebase pre-pass handles a trigger-rooted window that ends exactly at the prediction time, MEDS-DEV's
  standard layout (`in_stay: (trigger, trigger + 24h]` with the label window starting at `in_stay.end`, and
  the prediction time at `trigger + 24h`). References to that window's end are re-pointed at the
  prediction-time node, which is the same timestamp on every row, so no label changes; the window itself is
  kept as upstream cohort selection. 0.1.1 only rebased windows longer than the prediction offset, so the
  label hung off a node the future-only check could not place, and these tasks were refused as "not posable
  from the prediction time": 16 of the 23 tasks of a full CDSL run.
- `publish.yml` takes `run_tests` (default true) to skip the test suite at release; the release metadata and
  distribution checks always run.

## 0.1.1

- `pretrain` roots `EQ_train` at the artifact's `run/` (`trainer.default_root_dir`, passed after
  `train_overrides`). EveryQuery's production training configuration roots it at Hydra's dated output
  directory (`run/<date>/<time>`), so a full-data pretraining completed and every `predict_zero_shot_direct`
  then failed on a missing `run/resolved_config.yaml`. The demo configuration was unaffected.
- `train_overrides` may no longer set `output_dir` or `trainer.default_root_dir`.
- `pretrain` and `predict_zero_shot_direct` check that `run/` holds `resolved_config.yaml` and a checkpoint,
  so a misplaced run fails the pretraining step and names where its configuration was written.

## 0.1.0

First release.

- **Algorithm:** EveryQuery (conditional multitask, `EveryQuery==0.7.0`) used zero-shot. An ACES task is
  translated into EveryQuery queries (`everyquery.aces_to_eq`, built on `aces-relaxations==0.1.0`), scored
  with `EQ_predict_multitask`, and decoded into one probability per prediction time. Every difference
  between the requested task and the answered quantity is recorded in `relaxations.yaml`.
- **Profile:** `zero_shot_direct` (`preprocess_data`, `pretrain`, `predict_zero_shot_direct`), implemented
  against `meds-algorithm==0.4.0a5` (contract 4).
- **Validation:** the shared conformance suite, including reruns with labels removed and with every
  evaluated subject's future rewritten (identical predictions), and a primary-behavior test with a negative
  control. See `IMPLEMENTATION_REPORT.md`.
- **Requires** Python 3.12.
