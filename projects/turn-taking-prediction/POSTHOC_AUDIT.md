# Reproducible audit of saved final-test decisions

This is a **post-hoc analysis**, not another independent test or a new training run.
The original development-selected models and waiting policies are unchanged. The
committed CSV contains 5,215 events from 22 final-test meetings with 30 previously
unseen people (7 independent meeting-series groups, as defined in the original protocol).
It contains rounded predictions and wait times; slight differences from the original
full-precision report are expected.

## Results

For the development-selected Whisper-small ensemble:

| Metric | Value |
|---|---:|
| Finished turns | 1,075 |
| Mid-turn pauses | 4,140 |
| Interrupted mid-turn pauses | 300 (7.25%) |
| Mean delay, finished turns | 1,179.5 ms |
| Exact-rate silence timer (expected delay) | 1,371.1 ms |
| Mean delay saved | **191.6 ms (13.97%)** |
| Paired meeting-series bootstrap 95% interval | 93.1–258.4 ms |
| Median / p95 policy delay | 1,060 / 2,240 ms |
| AUROC / average precision (finished turn) | 0.7919 / 0.4842 |

All seven leave-one-series-out estimates were positive (154.9–213.9 ms).
This does not establish seven independent statistically significant subgroup effects.

The timer comparator interpolates between the two adjacent distinct observed pause
lengths when ties prevent a single constant timer from matching the exact number
of interruptions. This is the expected wait of a randomized timer mixture, and
an oracle descriptive comparator chosen on final-test outcomes, not a deployable
timer tuned on test. Bootstrap resamples whole meeting series (2,000 draws), matching
the interruption count within each draw. As there are only seven independent
series and the original test has already been inspected, intervals are descriptive.
All delays exclude model inference, VAD and system overhead. No live latency claim
is made.

The audit additionally reports per-model Brier scores, 10-bin reliability/ECE,
and per-series outcomes without retuning on test.

## Run

From the project root (CPU; numpy, pandas and scikit-learn):

    python scripts/audit_saved_predictions.py
    python -m unittest discover -s tests -p test_saved_prediction_audit.py

Outputs: [machine-readable audit](reports/v2_posthoc_audit.json), including SHA-256
of the input. The test fixtures validate metric semantics only and do not contribute
to the research results.
