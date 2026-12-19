---
description: Scaffold, implement and evaluate a new driving-behavior detector
argument-hint: <failure_mode_snake_case> [signal] [threshold]
---
Build a new detector for the failure mode `$1` in this repo.

1. Run `PYTHONPATH=src python -m ded.scaffold $1 --signal ${2:-ah_f} --threshold ${3:-2.5}`.
2. Read `src/ded/rules.py` and `src/ded/signals.py`. Add the physics gates this failure
   mode needs to `src/ded/detectors/$1.py` (yaw gate, lockouts, merge window) and explain
   each gate in its docstring.
3. Add tests to `tests/test_$1.py` for one synthetic hard negative per gate.
4. If `$1` has labels in `src/ded/signals.py` LABEL_MAP, evaluate it leave-one-trip-out
   with `ded.evaluate.match` / `score_trips`, tuning only the main threshold on the
   training trips. Never tune on the held-out trip.
5. Run `make test`. Report event-level precision, recall and every false positive with
   its `fp_source`. Do not change the brake or swerve detectors.
