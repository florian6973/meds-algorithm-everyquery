# Changes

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
