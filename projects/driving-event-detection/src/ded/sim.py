"""Simulation validation with highway-env (autonomous-driving simulator).

    python -m ded.sim --episodes 100 --out outputs

The ego vehicle runs highway-env's kinematic bicycle model on a 4-lane highway
with IDM traffic, at 25 Hz. Each 60 s episode gets a random schedule of
scripted maneuvers. Ground truth comes from the injected maneuver, not from any
threshold on the measured signal:

  target events   hard_brake   (commanded -4.5 to -7 m/s^2 for 1.2-2.5 s)
                  hard_swerve  (lane change along a quintic path in 1.8-2.3 s)
  hard negatives  gentle brake (-1 to -2.5 m/s^2), hard acceleration (+2 to +3.5 m/s^2),
                  normal lane change (quintic path, 3.5-5 s)

Lane-change models. 'quintic' (primary) is a standard human-like lateral path
with symmetric steer and counter-steer; its durations were set so the simulated
maneuvers match the real labeled ones (aggressive: peak yaw ~0.28-0.44 rad/s,
4.4-6.2 m/s^2 lateral; real 0.29-0.53 rad/s and 3.9-6; real counter-steer lobes
are 58-99% of the first). 'highway_env' (stress test) is the simulator's own
cascade controller, whose recovery has a counter-steer lobe of only ~30%.
Calibration looked at signal magnitudes only, never at detector output. Speed is
15 m/s, the urban range of the real trips.

The detector sees a simulated phone IMU in the earth frame (the same input as
the labeled dataset): true kinematics plus white noise matched to the real
recordings above 1 Hz (accel std 0.53 m/s^2, gyro std 0.057 rad/s) and a slow
random-walk bias. The detectors run with the thresholds tuned on the real
labeled trips, unchanged: this is a transfer test, nothing is tuned on simulation.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from .evaluate import match, score_trips
from .rules import BrakeParams, SwerveParams, run_brake, run_swerve
from .signals import FS, add_filtered

DT = 1.0 / FS
EP_S = 60.0
ACC_NOISE, GYRO_NOISE = 0.53, 0.057      # measured on the real phone recordings
TUNED_BRAKE, TUNED_SWERVE = 3.75, 0.30   # from leave-one-trip-out on real data
V0 = 15.0                                # m/s (54 km/h), the real trips' urban speed range
GAINS = {True: (1 / 1.1, 1 / 0.3), False: (1 / 2.5, 1 / 0.5)}   # (KP_LATERAL, KP_HEADING)

KINDS = ["hard_brake", "gentle_brake", "hard_accel", "aggressive_lane_change",
         "normal_lane_change", "cruise"]
LABEL = {"hard_brake": "hard_brake", "aggressive_lane_change": "hard_swerve",
         "gentle_brake": "gentle_brake", "hard_accel": "hard_accel",
         "normal_lane_change": "normal_lane_change", "cruise": "cruise"}


def _make_env(seed: int):
    import gymnasium as gym
    import highway_env  # noqa: F401  (registers the envs)
    env = gym.make("highway-v0", config={
        "lanes_count": 4, "vehicles_count": 12, "simulation_frequency": int(FS),
        "policy_frequency": int(FS), "duration": EP_S + 5, "ego_spacing": 2,
        "vehicles_density": 0.8})
    env.reset(seed=seed)
    return env


def _quintic_steer(ego, act: dict, el: float) -> float:
    """Track y(t) = y0 + W*(10u^3 - 15u^4 + 6u^5), u = t/T, on a straight road:
    feedforward from the bicycle model plus light heading/offset feedback."""
    T, W = act["dur"], act["y1"] - act["y0"]
    u = min(max(el / T, 0.0), 1.0)
    y = act["y0"] + W * (10 * u**3 - 15 * u**4 + 6 * u**5)
    yd = W * (30 * u**2 - 60 * u**3 + 30 * u**4) / T
    ydd = W * (60 * u - 180 * u**2 + 120 * u**3) / T**2
    v = max(ego.speed, 1.0)
    psi_des = np.arctan2(yd, v)
    psi_rate = ydd / v * np.cos(psi_des) ** 2
    beta = np.arcsin(np.clip(psi_rate * (ego.LENGTH / 2) / v, -0.9, 0.9))
    delta_ff = np.arctan(2 * np.tan(beta))
    delta = delta_ff + 2.0 * (psi_des - ego.heading) + 0.3 * (y - ego.position[1]) / v
    return float(np.clip(delta, -ego.MAX_STEERING_ANGLE, ego.MAX_STEERING_ANGLE))


def simulate_episode(seed: int, lc_model: str = "quintic") -> tuple[pd.DataFrame, pd.DataFrame]:
    """lc_model='quintic': human-like lane change along a quintic lateral path
    (symmetric steer / counter-steer). lc_model='highway_env': the simulator's
    built-in cascade lane controller, which recovers with little counter-steer."""
    from highway_env.vehicle.controller import ControlledVehicle
    from highway_env.vehicle.kinematics import Vehicle

    rng = np.random.default_rng(seed)
    env = _make_env(seed)
    road = env.unwrapped.road
    old = env.unwrapped.vehicle
    ego = ControlledVehicle(road, old.position.copy(), heading=old.heading, speed=V0,
                            target_lane_index=old.lane_index, target_speed=V0)
    ego.MIN_SPEED, ego.MAX_SPEED = 0.0, 40.0
    road.vehicles[road.vehicles.index(old)] = ego
    # traffic must not crash into a scripted ego: keep a wide berth
    for v in road.vehicles:
        if v is not ego:
            v.position[0] += 40.0 if v.position[0] > ego.position[0] else -40.0

    # maneuver schedule: start times at least 7 s apart
    sched, t = [], 4.0
    while t < EP_S - 8:
        kind = rng.choice(KINDS, p=[.2, .15, .15, .2, .2, .1])
        if kind in ("hard_brake",):
            dur, val = rng.uniform(1.2, 2.5), rng.uniform(-7.0, -4.5)
        elif kind == "gentle_brake":
            dur, val = rng.uniform(1.5, 3.0), rng.uniform(-2.5, -1.0)
        elif kind == "hard_accel":
            dur, val = rng.uniform(1.5, 3.0), rng.uniform(2.0, 3.5)
        elif kind == "aggressive_lane_change":
            dur, val = rng.uniform(1.8, 2.3), 0.0    # quintic duration T
        elif kind == "normal_lane_change":
            dur, val = rng.uniform(3.5, 5.0), 0.0
        else:
            dur, val = 3.0, 0.0
        sched.append({"kind": str(kind), "start": t, "dur": dur, "val": val})
        t += max(dur, 3.0) + rng.uniform(4.0, 7.0)

    rows, events = [], []
    active, k = None, 0
    kp_lat, kp_head = ControlledVehicle.KP_LATERAL, ControlledVehicle.KP_HEADING
    lanes = road.network.graph[ego.lane_index[0]][ego.lane_index[1]]
    n_steps = int(EP_S * FS)
    prev_heading = ego.heading
    for i in range(n_steps):
        now = i * DT
        if active is None and k < len(sched) and now >= sched[k]["start"]:
            active = dict(sched[k]); k += 1
            active["t0"] = now
            if "lane_change" in active["kind"]:
                li = ego.lane_index[2]
                nxt = li + (1 if li < len(lanes) - 1 and (li == 0 or rng.random() < .5) else -1)
                ego.target_lane_index = (ego.lane_index[0], ego.lane_index[1], nxt)
                aggressive = active["kind"] == "aggressive_lane_change"
                # gains chosen so the lane change finishes in ~dur seconds
                ControlledVehicle.KP_LATERAL, ControlledVehicle.KP_HEADING = GAINS[aggressive]
                lane1 = road.network.get_lane(ego.target_lane_index)
                active["y0"] = float(ego.position[1])
                active["y1"] = lane1.position(0, 0)[1]
        accel = 0.3 * (V0 - ego.speed)                       # cruise control
        if active is not None:
            el = now - active["t0"]
            if active["kind"] in ("hard_brake", "gentle_brake", "hard_accel"):
                accel = active["val"] if el < active["dur"] else accel
                done = el >= active["dur"]
            elif "lane_change" in active["kind"] and lc_model == "quintic":
                done = el >= active["dur"] + 0.3
            elif "lane_change" in active["kind"]:
                lane = road.network.get_lane(ego.target_lane_index)
                _, lat = lane.local_coordinates(ego.position)
                done = abs(lat) < 0.2 and abs(ego.heading - lane.heading_at(0)) < 0.01 and el > 0.5
                if el > 10:
                    done = True
            else:
                done = el >= active["dur"]
            if done:
                lab = LABEL[active["kind"]]
                if lab != "cruise":
                    events.append({"label": lab, "start": active["t0"], "end": now,
                                   "commanded": active["val"]})
                ControlledVehicle.KP_LATERAL, ControlledVehicle.KP_HEADING = kp_lat, kp_head
                active = None
        if (lc_model == "quintic" and active is not None and "lane_change" in active["kind"]
                and now - active["t0"] <= active["dur"]):
            steer = _quintic_steer(ego, active, now - active["t0"])
        else:
            steer = ego.steering_control(ego.target_lane_index)
        ego.follow_road()
        Vehicle.act(ego, {"acceleration": float(accel), "steering": float(steer)})
        ego.clip_actions()
        a_true = ego.action["acceleration"]
        for v in road.vehicles:
            if v is not ego:
                v.act()
        road.step(DT)
        yaw = (ego.heading - prev_heading) / DT
        prev_heading = ego.heading
        rows.append({"t": round(now, 4), "speed": ego.speed, "heading": ego.heading,
                     "a_long": a_true, "yaw": yaw})
    ControlledVehicle.KP_LATERAL, ControlledVehicle.KP_HEADING = kp_lat, kp_head
    env.close()

    s = pd.DataFrame(rows)
    a_lat = s.speed * s.yaw
    ax = s.a_long * np.cos(s.heading) - a_lat * np.sin(s.heading)
    ay = s.a_long * np.sin(s.heading) + a_lat * np.cos(s.heading)
    bias_a = np.cumsum(rng.normal(0, 0.002, (len(s), 2)), axis=0)
    bias_g = np.cumsum(rng.normal(0, 0.0002, len(s)))
    sig = pd.DataFrame({
        "t": s.t,
        "ax": ax + rng.normal(0, ACC_NOISE, len(s)) + bias_a[:, 0],
        "ay": ay + rng.normal(0, ACC_NOISE, len(s)) + bias_a[:, 1],
        "az": 0.0,
        "gz": s.yaw + rng.normal(0, GYRO_NOISE, len(s)) + bias_g,
    })
    ev = pd.DataFrame(events, columns=["label", "start", "end", "commanded"])
    tid = f"sim{seed:03d}"
    ev.insert(0, "trip_id", tid)
    ev.insert(1, "event_id", [f"{tid}_{i:02d}" for i in range(len(ev))])
    return sig, ev


def evaluate(episodes: int, lc_model: str) -> tuple[dict, pd.DataFrame]:
    ms = {"hard_brake": [], "hard_swerve": []}
    gts, all_ev = [], []
    for seed in range(episodes):
        sig, ev = simulate_episode(seed, lc_model)
        f = add_filtered(sig)
        gts.append(ev)
        all_ev.append(ev)
        ms["hard_brake"].append(match(run_brake(f, replace(BrakeParams(), on_thr=TUNED_BRAKE)), ev, "hard_brake"))
        ms["hard_swerve"].append(match(run_swerve(f, replace(SwerveParams(), lobe_thr=TUNED_SWERVE)), ev, "hard_swerve"))
    evs = pd.concat(all_ev, ignore_index=True)
    res = {"events": evs.label.value_counts().to_dict()}
    for tgt, m in ms.items():
        s = score_trips(m, gts, tgt)
        fps = pd.concat(m)
        s["fp_sources"] = fps[fps.matched_event_id.isna()].fp_source.value_counts().to_dict()
        res[tgt] = s
    return res, evs


def run(episodes: int, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    res = {"simulator": "highway-env 1.12 (kinematic bicycle model, IDM traffic)",
           "episodes": episodes, "minutes": episodes * EP_S / 60,
           "thresholds": {"hard_brake": TUNED_BRAKE, "hard_swerve": TUNED_SWERVE},
           "noise": {"accel_std": ACC_NOISE, "gyro_std": GYRO_NOISE}}
    res["quintic_lane_change_model"], evs = evaluate(episodes, "quintic")
    res["highway_env_controller_stress_test"], _ = evaluate(episodes, "highway_env")
    (out / "sim_metrics.json").write_text(json.dumps(res, indent=2, default=float))
    evs.to_csv(out / "sim_events.csv", index=False)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=60)
    ap.add_argument("--out", default="outputs")
    a = ap.parse_args()
    print(json.dumps(run(a.episodes, Path(a.out)), indent=1, default=float))


if __name__ == "__main__":
    main()
