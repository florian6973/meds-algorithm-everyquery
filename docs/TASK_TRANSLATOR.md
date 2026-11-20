# ACES → EveryQuery task translator (`aces_to_eq`)

This document designs the translator that lets EveryQuery (EQ) answer an arbitrary ACES task zero-shot
under the MEDS model contract (`SPEC.md` §2.4 and §3.1). It is written before the code; the code in
`src/everyquery/aces_to_eq/` implements the v1 described here, and anything marked *roadmap* is not
implemented.

Sources read: EveryQuery @ `13d7df8` (`docs/MULTITASK.md`, `data/schema.py`, `data/multitask_eval_dataset.py`,
`model/conditional_multitask_ar_model.py`, `predict/predict_multitask.py`, `predict/external_tasks/*`,
`generate_tasks/*`), aces-relaxations @ `adf4357`, and aces-to-motor @ `0df3ccb` as the reference adapter.

## 1. The contract this translator serves

| Input | Where it comes from |
|---|---|
| ACES criteria + dataset predicates | `external_task_criteria_file` + `external_predicates_file` (`TaskSpec`) |
| index `(subject_id, prediction_time)` | `external_index_dir` and `splits` (`PredictionIndex`, keys only) |
| MEDS data, pretrained EQ | `preprocess_data` and `pretrain` artifacts |

| Output | |
|---|---|
| `predicted_boolean_probability` per index key | `predict_zero_shot_direct` |
| `relaxations.yaml` | every step between the requested ACES task and the quantity returned |

The cohort is never rebuilt: every index row was extracted by ACES upstream, so **every row already
satisfies all of the task's criteria**. This fact is used below (§5) and is the reason conditioning on
criteria is legitimate rather than leakage.

## 2. EveryQuery's query language

EQ-multitask (`ConditionalMultitaskARModel`) reads a patient's tokenized history up to the prediction time
`t₀`, then a sequence of `K ≤ max_windows` (default 5) windows:

```
[patient events ≤ t₀, W₀, C₀, A₀, W₁, C₁, A₁, …, W_{K-1}]
```

**A window** (`docs/MULTITASK.md` §1.2):

```
start = t₀ + start_duration                 (start_duration ≥ 0; 0 = t₀ itself)
      | first occurrence of start_event strictly after t₀       (none ⇒ the window is EMPTY)
end   = start + duration                    (measured from the RESOLVED start)
      | first occurrence of bound_event strictly after start    (none ⇒ end of record)
answer(code) = ∃ occurrence of code with start < time < end      (BOTH endpoints OPEN)
```

- An event that shares the boundary's timestamp is *outside* the window (load-bearing on MEDS data,
  where a discharge and everything charted with it share one instant).
- `start_event` / `bound_event` / condition codes / scored codes are vocabulary codes, or — when the
  model was trained with an ontology — **ontology nodes**: `MEDS//A//B` is an ancestor of every code
  under it, and an ancestor occurs whenever any descendant leaf occurs (`event_to_query_nodes.parquet`).
- Numeric values are not codes: `EQ_process_data` bins them into training-split deciles, so a lab
  becomes leaves `LAB//X//unit//value_[lo,hi)` under the node `LAB//X//unit`.
- **Conditioning.** `C_i` is a code asked about window `i` and `A_i` its answer. The scored window `W_{K-1}`
  estimates `P(code ∈ W_{K-1} | history, W₀..W_{K-1}, (C,A)₀..(C,A)_{K-2})`. On a `QuerySeqSchema` grid,
  `queries[:-1]`/`answers[:-1]` are the conditioning pairs, `forced_answers[j]` (when non-null) replaces
  `answers[j]` as the fed value, and `queries[-1]` is scored.
- **Censoring** is a query: `TIMELINE//END` is an ordinary code emitted at the record's last event.
- **Vocabulary limits.** Codes rarer than `min_subjects_per_code` (1000 by default) are filtered out at
  preprocessing; the model can say nothing about them.

### Label blindness — evidence

`answers[-1]` is the grid's *label*. In `predict_multitask.py` it is collated into `batch.labels` and only
compared, row by row, against the grid it came from (`predictions_to_df`); the probability comes from
`ConditionalMultitaskARModel.score_final_query`, whose docstring and body never read `batch.labels` or
`batch.targets`. `answers[:-1]` *are* model inputs (`multitask_eval_dataset.py`, `collate`:
`conditioning = item.get("condition_answers", item["answers"])`), overridden by `forced_answers`.

So the translator writes its own grid, never calling `EQ_generate_evaluation_query_sequences` (which
labels every row from the future of the data), and fills:

- `answers[-1] = False` — a placeholder, never read for scoring;
- `answers[:-1] = forced_answers[:-1] =` the values the task's criteria require (§5).

No value in the grid depends on data after `t₀`.

## 3. Pipeline

```
TaskSpec ─┐
          ├─ rebase (§4.1) ─ normalize ─ plan (§4–6) ─ grid ─ EQ_predict_multitask ─ raw probs ─ decode (§6)
index ────┘                                  │                                                     │
                                             └──────────────── relaxations.yaml ───────────────────┘
```

Profile: **`zero_shot_direct`** (`preprocess_data`, `pretrain`, `predict_zero_shot_direct`).

The two zero-shot profiles differ in how the model answers (SPEC §3.1):

- A **direct** model answers a query derived from the task, and returns a probability, hazard or score
  per query. EveryQuery answers "does code *c* occur in window *W*, given these answers about earlier
  windows?", and MOTOR answers time-to-event queries. Their inference needs the task, because the task
  decides which queries to ask.
- A **materialized** model generates possible futures, e.g. an autoregressive EHR generator. Its
  `infer_trajectories` is task-independent and can be reused across tasks, and its prediction step applies the task to the
  generated futures, for example by running ACES over each trajectory.

EveryQuery is direct. So `predict_zero_shot_direct` does encode → `EQ_predict_multitask` → decode in one
step. It
publishes the intermediates next to `predictions.parquet` so that decoding choices (§6) stay inspectable:

```
predictions/
├── predictions.parquet, coverage.json
├── relaxations.yaml             the ledger, where the runner requires it
├── manifest.yaml, config.json, request.json   written by the runner
└── bundle/
    ├── task/rebased_task.yaml   the task after the §4.1 pre-pass
    ├── plan.json                windows, conditions, scored nodes, ledger steps
    ├── grid/{split}.arrow       the QuerySeqSchema grid given to EveryQuery
    ├── raw.arrow                EveryQuery's probability per (row, scored node)
    └── index.arrow              each row's split and whether EveryQuery could score it
```

The bundle's tables are Arrow IPC (`polars.read_ipc`), not parquet. `predictions.parquet` must be the
artifact's only parquet, because the runner's prediction check and meds-evaluation read every parquet
below the directory.

The artifact carries the task's `semantics_digest`, as every task-conditioned artifact does.

## 4. Mapping the label branch to one EQ window

### 4.1 Pre-pass: rebase trigger-rooted windows on the prediction time

MEDS-DEV tasks anchor their criteria windows at the **trigger**, not at the prediction time. In
`mortality/in_icu/first_24h`, `input.end = trigger + 24h` is the prediction time while
`gap = (trigger, trigger + 48h]` and the label window hangs off `gap.end`:

```
trigger
├── (+1 day) input.end; **Prediction Time**
└── (+2 days) gap.end (no icu_admission, discharge_or_death)
    └── (next discharge_or_death) target.end; **Label: Presence of death**
```

aces-relaxations (`main`) rejects this: `is_future_only` is false because the `gap` window, rooted at the
trigger, straddles the prediction time. The prediction node is therefore not an ancestor of the label
window. Without the pre-pass below, `encode` raises `UnposableTask` on the MEDS-DEV demo task.

All 7 MEDS-DEV `abnormal_lab/*/first_24h` tasks are future-only, and `last_link_target` is exact on them.
But they share the same shape (`no_discharge = (trigger, trigger + 48h]`), and `normalize` silently drops
that window as pre-prediction-time cohort selection. On extracted rows this preserves the label, but the
window's future half — *no hospital admission, discharge or death in the next 24h* — is information the
model does not have from the history. Dropped, it would be a lost condition; the pre-pass keeps it.

`rebase_on_prediction_time` rewrites the raw config before `normalize`. Its precondition: the prediction
time is `trigger + Δ` through a single temporal window (MEDS-DEV's `input: end: trigger + 24h,
index_timestamp: end`). Then, for each window `W` rooted at the trigger with a temporal end
`trigger + L` and `L > Δ`:

- `W` becomes `W' = (t₀, t₀ + (L − Δ)]`: same end time, same end inclusivity, start exclusive. Windows
  chained off `W.end` are unchanged, because the absolute time of that node is unchanged.
- *never* constraints `(None, 0)` / `(0, 0)` are kept on `W'`. On a cohort row they hold over all of `W`,
  so they hold over its future part.
- other constraints (`(k, None)`, `(None, m)`, …) are dropped from `W'`. They may be satisfied by the
  past part, so they cannot be split.

On every row the original config extracts, the rewritten config gives the same label: only cohort
selection changes, and the cohort is fixed upstream. The test suite checks this against ACES itself
(`extract` vs `extract_at`). The pass is model-independent and should be upstreamed to aces-relaxations;
it lives here only until then. Windows that do not meet the precondition are left as they are, and
`normalize` then decides. In that case a trigger-rooted window that `normalize` drops still has a future
half the model was not told about. Recovering it is the pass's job, so the ledger lists every window the
pass rewrote (`rebase_on_prediction_time`), with the constraints it could not keep.

### 4.2 Label branch → `(start, end)`

After `normalize`, the label branch is a chain of edges `e₁ … e_k` from `t₀`, with the label on `e_k`.
EQ has one start specification and one end specification:

| Prefix `e₁ … e_{k−1}` | EQ start | Fidelity |
|---|---|---|
| empty | `start_duration = 0` | exact |
| only temporal edges | `start_duration = Σ offsets` | exact |
| exactly one forward event hop `→ X` | `start_event = X` | exact |
| temporal edges, then one event hop | `start_event = X` (offsets dropped) | approximation, `unknown`: an `X` inside the dropped offset opens the window early |
| one event hop, then temporal edges | `start_event = X`, trailing offsets merged into the label window's length (temporal label window only) | approximation, `weakening`: the window also covers the dropped offset |
| anything else (≥ 2 event hops, end-rooted edges) | fall back to `last_link_target`: label window re-rooted at `t₀` | approximation, `unknown` (stationarity, as in aces-to-motor) |

| Label window `e_k` | EQ end |
|---|---|
| `start + d` | `duration = d` (days) |
| `start → B` | `bound_event = B`, `duration = -1` |
| to end of record | `bound_event = TIMELINE//END` |

**Endpoints.** ACES windows carry inclusivity flags; EQ windows are always open.

- An inclusive temporal end uses the next float32 above `d`, so an event exactly at `start + d` is
  counted. This is exact up to float32 resolution: about 20 ms at 2 days, and the grid stores
  durations as float32.
- An inclusive start (`start_inclusive: true` on the label window) cannot be expressed. Recorded as
  `strengthening`.
- An event-bounded end with `end_inclusive: true` loses events that share the boundary's timestamp.
  Recorded as `strengthening`, except for the competing-risk case below, where it is part of an exact
  identity.

**Competing-risk bound subtraction.** In-ICU mortality asks for `death` in
`(start, first(icu_discharge ∪ death)]`. Read literally in EQ, death would always share the boundary's
timestamp and never count. ACES's label is true iff the first death comes no later than the first ICU
discharge. EQ can ask exactly that by **removing the label's codes from the bound**: death in
`(start, next icu_discharge)`. This is exact except when the first death and the first discharge are
tied, which is recorded as `strengthening`. General rule: if the bound is `or(…)` and contains the
label's codes, drop them from the bound.

### 4.3 Predicates → EQ codes and nodes

A plain predicate (`code: C`, `code: {regex: R}`, `code: {any: [...]}`, optional
`value_min/value_max`) resolves against the **base vocabulary** (`metadata/codes.parquet` of the
tensorized cohort):

1. A vocabulary leaf `v` matches when its *base code* matches. The base code is `v` with any
   `//value_[lo,hi)` suffix removed, so `C` matches `C` itself and all of its value bins.
2. With value bounds, only bins whose interval `[lo, hi)` lies inside the predicate's interval are kept.
   A bin that straddles the threshold is excluded (`strengthening`) and reported with its edges, so a
   reader can see how much of the threshold fell inside a bin.
3. The matched leaf set `S` is covered by ontology nodes: take every node whose closure is ⊆ `S`, and keep
   the maximal ones. Among nodes with the same closure (`LAB//NA` and `LAB//NA//mEq/L` when sodium has one
   unit), keep the most specific: it stays the predicate's own code if another unit is added later. A
   regex family like `^ICU_DISCHARGE//.*` becomes the single node `ICU_DISCHARGE`. Without an ontology,
   the cover is the leaves themselves.

A derived predicate is expanded with `aces_relaxations.predicate_expr` into an `and`/`or` tree over plain
predicates. `or` takes the union of the leaf sets. `and` (same timestamp in ACES) cannot be expressed; it
becomes "every part occurs in the window", recorded as `weakening`.

How a cover of several nodes is used depends on the role:

| Role | One node | Several nodes |
|---|---|---|
| scored label | one final query | one final query per node, combined in decode (§6) |
| `bound_event` / `start_event` | used directly | not expressible: use the node with the most occurrences in the training split. As a bound this is `weakening` (the window ends later); as a start it is `unknown` |
| condition, *never* | one condition | one condition per node, each forced `NO` — exact |
| condition, *ever* | one condition, forced `YES` | not expressible as conditioning: see the ratio rule in §5, otherwise dropped |

A predicate matching **no** vocabulary code:

- as the label → the task is rejected (`encode` raises), as the contract requires;
- as a condition → the condition is dropped and recorded;
- as a bound → the window runs to the end of the record (`weakening`).

## 5. Criteria branches → conditioning

Each criteria branch of the normal form ends in a window with `(predicate, (min, max))` constraints.
`aces_relaxations.simplify_constraints` first maps every count onto *ever*, *never*, or *dropped*, with its
own direction. The branch's window is then mapped like the label window (§4.2), and each remaining
constraint becomes conditioning pairs `(W, C, A)`, with `A` passed as a **forced answer**.

The cohort row satisfies every criterion (§1). So when the criterion's window and predicate map
exactly, the forced answer *is the truth for that row*: the model is told a fact about its
future that the task definition guarantees, not a counterfactual. The quantity asked is exactly ACES's
conditional label probability, `P(label | history, criteria)`. When the mapping is approximate, the
forced value may be false for some rows; that step is recorded with direction `unknown`.

The alternatives:

| Option | What it asks | Used |
|---|---|---|
| drop every criterion (aces-to-motor's `label_only`) | `P(label \| history)` | only when conditioning is impossible |
| condition with forced answers | `P(label \| history, criteria)` | **v1 default** |
| product of independent windows | `P(label) · Π P(criterion)` — a joint probability, the wrong quantity | never |
| ratio, when the label implies the criterion | `P(L \| S) = P(L) / P(S)` | **v1, for *ever* criteria with several nodes** |

**Ratio rule.** Abnormal-lab tasks require *at least one sodium measurement* (`(1, None)`, an *ever* over
three lab nodes) in the label window, and the label (a low sodium value) implies it. A disjunction cannot
be forced, but because `L ⇒ S`, `P(L | S) = P(L ∧ S) / P(S) = P(L) / P(S)`. Decode estimates both terms on
the same window (§6) and clips the result to `[0, 1]`.

Implication is decided at EveryQuery's leaf level: `L ⇒ S` when every leaf the label counts is one the
criterion counts. A low-sodium bin is a sodium bin. `aces_relaxations.predicates.implication` is accepted
as well, but it reasons by predicate name, and it cannot see that `abnormally_low_sodium_1` (code X with
`value < 135`) implies `sodium_1` (code X). The identity is exact; its estimate inherits the OR
aggregation's assumption.

**Budget.** `K ≤ max_windows` (5) leaves at most 4 conditions. If there are more, keep first the conditions
whose predicate shares codes with the label, since those are the ones that cannot be independent of it.
Then keep them in branch order, and record the rest as dropped.

**Bounding-event realizability branches** (`at least 1 B` up to the bound) become one *ever* condition
when `B` resolves to a single node. Otherwise they are dropped and recorded. Under the competing-risk
subtraction, rows whose bound never occurs are counted as the window running to the end of the record.

## 6. Decode

For index row `r`, the grid holds one row per final-query node: the label nodes `N_L`, plus the
denominator nodes `N_S` under the ratio rule, all with the same conditioning prefix. EQ returns
`p_n = P(node n occurs in the window | …)`.

| Quantity | v1 estimate | Recorded step |
|---|---|---|
| `P(L)` over `N_L` | noisy-OR `1 − Π(1 − p_n)`; equal to `p_n` when `\|N_L\| = 1` | `model_assumption`, `unknown` (independence between nodes); the bounds `max p_n ≤ P(L) ≤ min(1, Σ p_n)` are kept in the inference artifact |
| `and` of predicates | `Π` over parts | `model_assumption`, `unknown` |
| ratio rule | `P(L) / P(S)`, clipped | `label_preserving`, `exact` identity |

Rows EQ cannot score (subject dropped by EQ's preprocessing filters, or no history at `t₀`) still need a
prediction (SPEC §5). They get the mean probability of the scored rows of the same task. EveryQuery's
loader crashes on a row with no history, so such rows are never written to the grid. The data-free
fallback count is recorded in `coverage.json` and in `relaxations.yaml`; it is never silent.

`EQ_predict_multitask` scores only the `tuning` and `held_out` splits. Rows of the `train` split are
EveryQuery's pretraining data, and `predict_zero_shot_direct` refuses them with a message to pass `splits`.

**Evaluation pass-through.** meds-evaluation requires `boolean_value` in the predictions file, and MEDS-DEV
hands it nothing else. This package never reads a label: it writes predictions without `boolean_value`, and
the `meds-algorithm` runner joins the labels of `external_evaluation_labels_dir` by key *after* it has
validated the probabilities.

## 7. Worked examples (MEDS-DEV, MIMIC-IV predicates)

### 7.1 `mortality/in_icu/first_24h`

After the rebase pass (`Δ = 24h`; `gap` becomes `(t₀, t₀ + 24h]`, keeping its two *never* constraints):

```
label branch:  gap: start + 1 day -> target: start -> discharge_or_death; label=death
criteria:      gap: start + 1 day (icu_admission: (None, 0), discharge_or_death: (None, 0))
               target_bounding_event (discharge_or_death: (1, None))
```

| Pos | Window | Code (node) | Answer |
|---|---|---|---|
| 0 | `(t₀, t₀+1d)` (inclusive end, so float32 next-up duration) | `ICU_ADMISSION` | forced NO |
| 1 | same | `ICU_DISCHARGE` | forced NO |
| 2 | same | `MEDS_DEATH` | forced NO |
| 3 (scored) | start `t₀ + 1d`, bound `ICU_DISCHARGE` (death removed: competing risk) | `MEDS_DEATH` | placeholder |

Ledger: the `rebase`, `normalize`, `competing_risk_bound` (exact up to ties, `strengthening`), and
`drop_realizability` (`discharge_or_death` covers two nodes, `unknown`) steps, plus `endpoint` notes.
`exact: false`.

### 7.2 `abnormal_lab/blood_chemistry/hyponatremia/first_24h`

After the rebase (`no_discharge` becomes `(t₀, t₀ + 24h]`):

```
label branch:  target: start + 1 day; label=abnormally_low_sodium
criteria:      no_discharge: start + 1 day (hospital_admission: (None, 0), discharge_or_death: (None, 0))
               target: start + 1 day (sodium: (1, None))
```

- `abnormally_low_sodium` is the leaves of the three sodium labs whose bin lies below 135 mEq/L. The
  bin straddling 135 is excluded (`strengthening`, reported with its edges).
- `sodium` covers three nodes (`LAB//220645//mEq/L`, `LAB//RESULT//50983//mEq/L`,
  `LAB//RESULT//52623//mEq/L`). Low sodium implies sodium, so the ratio rule applies.
- Conditions are `HOSPITAL_ADMISSION` NO, `HOSPITAL_DISCHARGE` NO and `MEDS_DEATH` NO on `(t₀, t₀+1d)`:
  three conditions, so `K = 4`.
- Final queries per row: one per low-bin node (`N_L`) and one per sodium node (`N_S`).
- Prediction: `noisyOR(N_L) / noisyOR(N_S)`.

## 8. What is tested

- **Rebase is label-preserving.** On synthetic MEDS data, the original and rebased configs give identical
  labels on the original's extracted rows (`aces_relaxations.extract`, `extract_at`).
- **Window semantics.** For every construct claimed exact (§4.2, the competing-risk bound, *never*
  conditions), an EQ-semantics oracle evaluating the planned window on synthetic data agrees with ACES's
  label on every extracted row, apart from the ties the ledger declares.
- **Resolution.** Regex families resolve to a single node, value thresholds keep only the right bins,
  and unmatched labels raise.
- **Label blindness.** No grid value depends on data after `t₀`, and the grid's `answers[-1]` is a constant
  placeholder.
- **End to end.** A tiny EQ is pretrained on a synthetic dataset; `predict_zero_shot_direct` covers every
  index key, and its predictions are unchanged when the labels are removed or when every evaluated
  subject's events after its last prediction time are rewritten.

## 9. Roadmap (not in v1)

- Upstream the rebase pass and the competing-risk bound rule to aces-relaxations, since both are
  model-independent.
- Use an ancestor node for a whole value range when the ontology gains value-range nodes, which would
  remove the straddling-bin approximation.
- Express an *ever* criterion over several nodes by enumerating forced-YES variants, or with a
  mixture.
- Chains with several event hops: condition on the intermediate event's window instead of falling back
  to `last_link_target`.
- Read the pretraining sampler's ranges (durations, start delays, `K`) from its manifest, and flag queries
  outside them as out of distribution in the ledger.
- Batch several tasks over one index into one grid (as aces-to-motor's `encode_tasks` does).
