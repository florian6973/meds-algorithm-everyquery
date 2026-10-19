# Implementation report: EveryQuery

## Source

- Paper/repository: https://github.com/payalchandak/EveryQuery @ 13d7df8
- Exact revision/version: TODO

## Model profile choice

- Selected model profile: `zero_shot_materialized`
- Justification: TODO

## Source-element ledger

| Source element | Status: ported/adapted/omitted | Implementation evidence | Justification/deviation |
|---|---|---|---|
| TODO | TODO | TODO | TODO |

## Zero-shot task translation

- Query language of the model: TODO
- Task -> inference target (`encode`), including use of aces-relaxations: TODO
- Raw outputs (`infer`) and their decoding into probabilities (`decode`): TODO
- Relaxations per evaluated task (attach each `relaxations.yaml`; state which are `exact`): TODO
- Tasks rejected as not posable (not future-only, degenerate, outside the vocabulary): TODO

## Inputs and predicates

- MEDS assumptions: TODO
- Required predicate names: TODO
- Predicate interpretation and derived features: TODO

## Intermediate artifacts

| Command | Payload format/version | Compatibility check | Inputs/provenance |
|---|---|---|---|
| TODO | TODO | TODO | TODO |

## Scientific deviations

TODO

## Verification

### Primary behavior

- Signal and expected behavior: TODO
- How the signal enters the model's selected codes/features: TODO
- Example generator used or adaptation made: TODO
- Positive-control result: TODO
- Shuffled-label negative-control result: TODO

| Suite/run | Exact command | Pass/skip counts | Coverage/result |
|---|---|---|---|
| Local | `uv run pytest -rs` | TODO | TODO |
| MEDS-DEV | `uv run pytest -m meds_dev -rs` | TODO | TODO |
| MIMIC-IV demo | `uv run pytest -m real_data -rs` | TODO | TODO |
| Full target dataset (name/revision: TODO) | TODO | TODO | TODO |

## Review gates

| Gate | Evidence reviewed | Reviewer/approval | Date or reference |
|---|---|---|---|
| Before MIMIC-IV demo | Source fidelity, local/MEDS-DEV results, predicates, demo plan | TODO | TODO |
| Before full target dataset | Demo result, target-dataset/task/predicate compatibility, access, full-run resources | TODO | TODO |

## Resource measurements

| Environment/command | Wall seconds | Peak tree PSS bytes | Peak tree RSS bytes | GPU bytes |
|---|---:|---:|---:|---:|
| TODO | TODO | TODO | TODO | TODO |

## Environment and provenance

- Model commit and dirty state: TODO
- Dataset/task identifiers: TODO
- Dataset, task, and predicate revisions: TODO
- Full-data task-selection repository commit: TODO
- Shared task-bundle identifier/path: TODO
- Task-bundle `tasks.yaml` SHA-256: TODO
- Cluster checkout commit and job IDs: TODO
- Structured-result branch/PR: TODO
- Dependency/platform/hardware summary: TODO

## Known limitations

TODO
