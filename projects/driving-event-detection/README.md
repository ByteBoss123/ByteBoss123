# Driving-Event Detection: Hard Braking and Hard Swerving from Vehicle Sensor Logs

This project detects two undesired driving behaviors, **hard braking** and **hard swerving**, in real on-road inertial data. It covers the whole lifecycle of a detector: building it, evaluating it at the event level against triaged labels, tuning thresholds without leakage, and porting it to an onboard-style C++ streaming implementation that matches the Python reference. It also includes a DuckDB/dbt layer that recomputes the metrics in SQL and checks data quality.

## Data

The data is the **Driver Behavior Dataset** (Ferreira Júnior et al., *PLOS ONE* 2017, [github.com/jair-jr/driverBehaviorDataset](https://github.com/jair-jr/driverBehaviorDataset)):

- **Recording setup:** a smartphone was fixed to the windshield of a 2011 Honda Civic and recorded 4 real trips (about 51 minutes in total). Linear acceleration and gyroscope readings are in the earth frame, sampled at about 51 Hz.
- **Labels:** each event was labeled by reviewing a synchronized video of the cabin and road. That review is the triage ground truth used here.
- **Labeled events:**
  - 12 hard brakes
  - 9 aggressive lane changes (these are the hard swerves)
  - 22 hard turns
  - 12 hard accelerations
  - 14 non-aggressive events

The raw data is not redistributed here. `scripts/fetch_data.sh` clones it at a pinned commit.

## Results

Results are pooled leave-one-trip-out at the event level. Each trip is held out once. The rules threshold is tuned on the other three trips, and the ML model is trained on the other three with its threshold fixed at 0.5.

| Detector | Failure mode | Precision | Recall | F1 | Emitted after the maneuver ends (median / max) |
|---|---|---|---|---|---|
| Rules | Hard brake | **0.909** (10/11) | **0.833** (10/12) | 0.870 | 1.80 s / 3.20 s |
| ML (gradient boosting) | Hard brake | 0.700 (7/10) | 0.583 (7/12) | 0.636 | 1.66 s / 2.52 s |
| Rules | Hard swerve | **0.615** (8/13) | **0.889** (8/9) | 0.727 | 0.01 s / 0.40 s |
| ML (gradient boosting) | Hard swerve | 0.500 (5/10) | 0.556 (5/9) | 0.526 | 1.32 s / 2.10 s |

Notes on these numbers:

- **Hard negatives held up.** The tuned rules produced:
  - no hard-brake alarms from the 12 labeled hard accelerations,
  - no hard-brake alarms on the two trips with no labeled brakes (about 31 minutes),
  - no swerve alarms from the 22 labeled hard turns.
- **Rules beat ML here.** That's expected with this little data: the folds that matter train on as few as 6 hard-brake events or 5 swerves. The physics-based gates generalize better than a model learned from so few positives.
- **Triage of the false positives** (`outputs/triage_queue.csv`):
  - The rules raised 5 swerve false positives. 4 of them occur within 3.4 s of a labeled aggressive lane change and carry the same lateral load. They are probably the unlabeled return lane change of the same maneuver (see the second panel of `outputs/event_signatures.png`).
  - The only rules brake false positive is a 5.3 m/s² deceleration in unlabeled driving in trip 21, and the ML model flags it too.
  - These are hypotheses for a reviewer to confirm against video, not confirmed relabels. The precision figures above count every one of them as a false positive.
- **Emit latency is a design trade-off.** The brake detector holds each event for 1.5 s, so a brake whose signal dips briefly is reported once instead of in pieces.

![threshold sweeps](outputs/pr_sweeps.png)

## How the detectors work

Both detectors run on causal (onboard-realizable) signals: a 2nd-order Butterworth low-pass at 1 Hz on a 25 Hz grid.

**Hard brake:** a hysteresis state machine on horizontal acceleration magnitude.
- **Yaw gate:** the event's |yaw rate| must stay under 0.15 rad/s. This separates braking from cornering and lane-change load.
- **Post-turn lockout:** onsets within 1.5 s of a turn are ignored, which rejects turn-exit dynamics.
- **Merge window:** re-openings within 1.5 s are merged into the same event.
- **Tuned knob:** the onset threshold, which leave-one-trip-out tuning picks at 3.75–4.25 m/s².
- **Why magnitude and not direction:** the data is in the earth frame, so its sign along the vehicle's heading is unknown. A Civic cannot accelerate at the ~0.4 g it can brake at, so magnitude is enough to keep hard accelerations out.

**Hard swerve:** an S-shaped yaw signature.
- A yaw-rate lobe must be followed within 2 s by an opposite-sign lobe.
- The net heading change across the pair must be at most 0.35 rad.
- At least one lobe must carry at least 2.5 m/s² of lateral load.
- **Rejecting turns:** a turn is a single lobe with about 90° of heading change, so the lobe-area gate (0.9 rad) rejects it.
- **Tuned knob:** the lobe threshold, which tuning picks at 0.30 rad/s.

**ML detector:**
- 13 features over 3 s windows with a 0.5 s stride: peak, mean and p90 acceleration, jerk, yaw extremes, net and absolute yaw, sign changes, lobe spacing, vibration and rise time.
- One class-balanced `HistGradientBoostingClassifier` per failure mode.
- Windows above the threshold are merged into events.

## Vehicle-frame extension: comma2k19 CAN + IMU

The labeled dataset uses a phone's motion sensors. To work with vehicle-frame data, `ded.comma` and `ded.vehicle` add **comma2k19**:

- **Data:** real highway commute driving from comma.ai (MIT license). This uses the dataset's Hugging Face preview files: 64 one-minute segments from 21 drives, 62.9 minutes in total.
- **Signals:** CAN wheel speed and steering angle, plus the comma device's accelerometer and gyroscope.
- **Axis mapping, checked on the data:**
  - The IMU's x axis is forward: it tracks the derivative of CAN speed (r up to 0.99).
  - Gyro z is minus the yaw rate: it tracks steering angle × speed (r between −0.97 and −0.99).
- **No human labels.** comma2k19 has none, so the reference events come from a second, independent sensor: braking episodes found in CAN wheel speed alone.

**Mount and grade compensation.**
- **The problem:** the IMU's forward axis carries a constant offset from how the device is mounted (median −0.74 m/s²). On top of that, gravity leaks in as the road grade changes.
- **Baseline:** estimate the offset against CAN over each segment's first 10 s, then freeze it.
- **Fused version:** keep tracking (IMU − CAN) through a slow first-order filter. Braking transients still come from the IMU; only the slow drift comes from CAN.
- **Choosing the filter speed:** the time constant τ was chosen on 11 drives (τ = 5 s, picked from 5, 10, 20 and 40 s). Results are reported on the other 10 drives (28 segments).

| Held-out drives | Frozen 10 s offset | Tracked offset (τ = 5 s) |
|---|---|---|
| Median RMSE vs CAN acceleration | 0.30 m/s² | **0.17 m/s²** |
| IMU braking detections vs CAN-only reference, pooled over thresholds 1.0–2.0 m/s² | precision 0.68 (49/72), recall 0.94 (49/52) | precision **0.82** (49/60), recall 0.94 (49/52) |

The improvement is not uniform across thresholds; at 1.5 m/s² the tracked version is slightly worse (`outputs/vehicle_frame_metrics.json` has the full sweep). Counts are small.

**False alarms on normal driving.** The hard-brake (3.75 m/s²) and hard-swerve (0.30 rad/s) detectors use the thresholds tuned on the labeled dataset. Across all 62.9 minutes they raised **0 alarms**.
- In vehicle frame the brake detector uses signed deceleration, so hard acceleration can no longer trigger it.
- The largest CAN deceleration anywhere in the data is 3.06 m/s². That means these segments test false alarms only: they contain no hard brakes to test recall.

![vehicle frame](outputs/vehicle_frame_agreement.png)

## Simulation validation (highway-env)

`ded.sim` runs the detectors on **highway-env**, an open-source autonomous-driving simulator:
- **Setup:** a kinematic bicycle model on a 4-lane highway with IDM traffic, at 25 Hz.
- **Size:** 60 one-minute episodes.
- **Ground truth:** each episode gets a random schedule of scripted maneuvers, and the labels come from what was injected, not from any threshold on the measured signal.
  - Targets: hard brakes and aggressive lane changes.
  - Hard negatives: gentle brakes, hard accelerations and normal lane changes.
- **Sensor model:** the detectors see a simulated phone IMU. Its noise is matched to the real recordings (0.53 m/s² acceleration and 0.057 rad/s gyro, both above 1 Hz), plus a slow random-walk bias.
- **No re-tuning:** thresholds stay at the values tuned on the real labeled trips (3.75 m/s² and 0.30 rad/s). This is a transfer test.

**Lane-change models.**
- **Primary (quintic):** a standard human-like quintic lateral path, with steer and counter-steer.
  - Its durations were set so the simulated maneuvers match the real labeled ones: peak yaw 0.28–0.44 rad/s and 4.4–6.2 m/s² lateral, against 0.29–0.53 rad/s and 3.9–6 m/s² in the real data.
  - That calibration looked only at signal magnitudes, never at detector output.
- **Stress test:** highway-env's own lane controller, whose recovery has a counter-steer lobe of only about 30% of the first lobe. In real aggressive lane changes it is 58–99%.

| Simulation (60 episodes, 60 min) | Precision | Recall | False positives |
|---|---|---|---|
| Hard brake | 0.974 (76/78) | 0.987 (76/77) | 2, both on hard accelerations |
| Hard swerve, quintic lane changes | 1.000 (52/52) | 0.776 (52/67) | 0 (76 normal lane changes ignored) |
| Hard swerve, highway-env controller | no detections | 0.000 (0/67) | 0 |

**A failure mode the simulator found.** The swerve detector requires a counter-steer lobe above its threshold. A lane change that ends with a slow, controller-style recovery is invisible to it. The quintic misses are the slowest aggressive lane changes, which peak below the 0.30 rad/s threshold.

## Onboard C++ port

`cpp/detector.hpp` is a header-only C++17 port of the filter and both state machines. It keeps O(1) state and makes no allocation per sample.

- **Parity:** `python -m ded.parity` runs the binary and the Python reference on all 4 trips at 3 threshold settings. The 120 events from the two implementations are identical, with a maximum absolute deviation of 4.9e-10.
- **Speed:** 13–17 ns per sample on an x86 development machine (it varies from run to run) and 16.8 ns per sample on AWS Graviton3 (aarch64, see below). Both are millions of times faster than the 25 Hz input requires. It has not been run on an actual vehicle computer.

## ROS 2 node on ARM (onboard middleware)

`ros2/ded_ros` wraps `cpp/detector.hpp` in a ROS 2 Humble node:
- It subscribes to `sensor_msgs/Imu` on `/imu`.
- It publishes each detected event as JSON on `/driving_events`.
- Thresholds are ROS parameters.
- `replay_trip.py` replays each labeled trip as stamped IMU messages, like a rosbag replay.

`ros2/buildspec-ros2.yml` ran this on an AWS CodeBuild ARM container (Graviton3, aarch64) using the official `ros:humble-ros-base` image:
- `colcon build`, then replay of all 4 trips (76,808 IMU messages, none dropped).
- **Result, Dec 19, 2026:** all 25 events the node published matched the Python reference, maximum deviation 4.8e-10.
- Artifacts are in `outputs/aws_ros2_aarch64_run/`.
- The first attempt hung because `ros2 run` wasn't handling signals. The fix was running the binaries directly with `ROS_LOCALHOST_ONLY=1` and timeouts.

## Detector tooling and AI-assisted workflow

`python -m ded.scaffold <name> --signal ah_f --threshold 2.5` generates a new streaming detector, with the same `step()` interface, plus its tests.
- `.claude/commands/new-detector.md` is a Claude Code slash command. It runs the scaffold, then has Claude Code add the physics gates and synthetic hard-negative tests, and evaluate leave-one-trip-out under the rules in `CLAUDE.md`. Those rules: causal detectors, C++ parity, and no tuning on held-out data.
- The scaffold itself is covered by `tests/test_scaffold.py`.

## Cloud run on ARM (AWS CodeBuild, Graviton3)

`buildspec.yml` runs the whole project on an AWS CodeBuild ARM container. The CPU reported part 0xd40, Neoverse-V1, which is Graviton3. The run:

1. Fetched both datasets from source.
2. Ran the labeled-data pipeline and the vehicle-frame evaluation.
3. Compiled the C++ detector for aarch64 and ran the parity check and benchmark.
4. Ran the dbt build and pytest.

**Result, Dec 19, 2026** (artifacts in `outputs/aws_aarch64_run/`):
- The metrics and the vehicle-frame sweep are identical to the local x86 run.
- C++ parity: 120 of 120 events matched, maximum deviation 4.9e-10.
- Speed: 16.8 ns per sample.
- Checks: 24 of 24 dbt checks and 18 of 18 pytest tests passed (the scaffold test was added after this run; the local suite is now 19).
- Build time: about 2 minutes.
- Cleanup: the CodeBuild project and its least-privilege IAM role were deleted after the run.

## SQL layer (DuckDB + dbt)

`dbt/` reads the pipeline's parquet outputs into DuckDB and **re-implements the event matching in SQL**, independently of the Python matcher.

- **Models:**
  - `fct_detection_matches`
  - `fct_detector_metrics`
  - `triage_queue`
  - `signal_quality` (cadence, gaps and nulls per trip)
- **Tests:** 17 dbt data tests, covering unique/not-null keys, accepted values, the relationship to ground truth, at most one true positive per event, bounded metrics, and no gaps in the 25 Hz grid.
- **Cross-check:** `tests/test_outputs.py` asserts that the SQL metrics equal the Python metrics exactly.

## Run it

```bash
pip install -r requirements.txt
make all      # fetch both datasets, pipeline, vehicle-frame eval, simulation, C++ build + parity, dbt, figures, pytest
```

## Limitations

- **Small data.** There are 4 trips, 2 drivers, 1 car and 1 phone, with only 12 brake and 9 swerve events. Every metric has wide uncertainty; a single event moves recall by 8–11 points.
- **Design choices were made with all trips in view.** The rule gates (yaw gate, merge window, post-turn lockout, lateral-load gate) were designed while inspecting all 4 trips. Only the primary threshold is tuned out-of-sample, so the rules numbers are optimistic. The ML features and its 0.5 threshold were fixed in advance.
- **The labels are incomplete.** They come from a scripted protocol and only cover the requested maneuvers. Unlabeled hard events in normal driving are counted as false positives.
- **No real vehicle computer.** The detectors ran in ROS 2 on an ARM server (Graviton3), not on a vehicle's onboard computer with live sensors.
- **Simulation is idealized.** highway-env is a kinematic model with no tire dynamics, pitch or roll, and its noise model is Gaussian plus drift. The simulated results measure transfer to cleaner conditions; they don't estimate on-road accuracy.
- **Phone IMU in the labeled data.** The labeled dataset is a phone's IMU in the earth frame. The comma2k19 extension adds vehicle-frame CAN and IMU data, but it has no human labels, and the vehicle-frame logic runs in Python only (the C++ port covers the earth-frame detectors).
