# driving-event-detection: notes for Claude Code

- Run everything with `PYTHONPATH=src`. `make all` rebuilds data, metrics, C++ parity, dbt and tests.
- Detectors must stay causal and O(1)-state so they can be ported to `cpp/detector.hpp`.
  Any change to `src/ded/rules.py` must be mirrored in C++ and `make parity` must pass.
- Evaluation is leave-one-trip-out. Only the primary threshold is tuned, on training trips.
  Never pick thresholds, gates or time constants by looking at held-out results.
- Report metrics at the event level (`ded.evaluate`), and count every unlabeled detection
  as a false positive; add triage notes instead of relabeling.
- New detector: `/new-detector <name> [signal] [threshold]` (`.claude/commands/new-detector.md`).
