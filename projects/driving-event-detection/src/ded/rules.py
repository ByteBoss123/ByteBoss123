"""Rules-based streaming detectors (Python reference implementation).

Both detectors consume one filtered sample at a time and keep O(1) state, so
they can run onboard. cpp/detector.cpp is a line-for-line port; the parity
test (tests/test_parity.py) checks that the two emit identical events.

Hard brake : sustained horizontal deceleration with almost no yaw.
             (Earth-frame data: the sign along the heading is unknown, so the
             detector keys on magnitude. Aggressive *acceleration* is the main
             hard negative and is kept apart by magnitude: a 2011 Civic cannot
             accelerate at the ~0.4 g it can brake at.)
Hard swerve: an S-shaped yaw-rate signature, i.e. a yaw lobe followed quickly by
             an opposite-sign lobe whose integrals cancel (net heading change ~0).
             A turn is a single large lobe with ~90 deg net heading change, so it
             is rejected by the net-yaw and lobe-area gates.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import pandas as pd

from .signals import DT


@dataclass
class BrakeParams:
    on_thr: float = 3.0        # m/s^2, horizontal accel to open an event
    off_ratio: float = 0.5     # close when accel < on_thr * off_ratio
    yaw_gate: float = 0.15     # rad/s, max |yaw rate| allowed during a brake
    min_dur: float = 0.3       # s
    merge_gap: float = 1.5     # s, re-openings within this gap extend the same event
    turn_lockout: float = 1.5  # s, ignore onsets this soon after a turn (|yaw| > turn_yaw)
    turn_yaw: float = 0.3      # rad/s


@dataclass
class SwerveParams:
    lobe_thr: float = 0.25     # rad/s, |yaw rate| that opens a lobe
    off_ratio: float = 0.5     # lobe closes when |yaw| < lobe_thr * off_ratio
    max_gap: float = 2.0       # s between the two opposite lobes
    net_max: float = 0.35      # rad, |net heading change| over the pair
    lobe_area_max: float = 0.9 # rad, any single lobe bigger than this is a turn
    min_lobe_dur: float = 0.2  # s
    min_peak_ah: float = 2.5   # m/s^2, the pair must carry real lateral load (rejects gentle weaving)


class BrakeDetector:
    """Hysteresis state machine. An event closes when accel drops below the off
    level, but is held for merge_gap seconds so that a brake whose signal dips
    briefly is reported once, not as fragments. The yaw gate is applied to the
    whole merged event, so a brake that turns into a corner is rejected."""

    def __init__(self, p: BrakeParams):
        self.p = p
        self.active = False
        self.pending = False
        self.start = self.end = self.peak = self.max_yaw = 0.0
        self.last_turn_t = -1e9

    def _emit(self):
        self.pending = False
        if self.end - self.start >= self.p.min_dur and self.max_yaw < self.p.yaw_gate:
            return {"start": self.start, "end": self.end, "score": self.peak}
        return None

    def step(self, t: float, ah: float, gz: float):
        p = self.p
        out = None
        if abs(gz) > p.turn_yaw:
            self.last_turn_t = t
        if self.active:
            self.peak = max(self.peak, ah)
            self.max_yaw = max(self.max_yaw, abs(gz))
            if ah < p.on_thr * p.off_ratio:
                self.active, self.pending, self.end = False, True, t
            return None
        if self.pending:
            if ah > p.on_thr and t - self.end <= p.merge_gap:
                self.active, self.pending = True, False
                self.peak = max(self.peak, ah)
                self.max_yaw = max(self.max_yaw, abs(gz))
                return None
            self.max_yaw = max(self.max_yaw, abs(gz)) if t - self.end <= p.merge_gap else self.max_yaw
            if t - self.end > p.merge_gap:
                out = self._emit()
                if out:
                    out["emit_t"] = t
        if (not self.active and not self.pending and ah > p.on_thr
                and t - self.last_turn_t > p.turn_lockout):
            self.active, self.start, self.peak, self.max_yaw = True, t, ah, abs(gz)
        return out


class SwerveDetector:
    def __init__(self, p: SwerveParams):
        self.p = p
        self.in_lobe = False
        self.sign = 0
        self.l_start = self.l_peak = self.l_area = 0.0
        self.prev = None  # (sign, start, end, peak, area, peak_ah)
        self.l_ah = 0.0

    def _close_lobe(self, t: float):
        p = self.p
        self.in_lobe = False
        lobe = (self.sign, self.l_start, t, self.l_peak, self.l_area, self.l_ah)
        if t - self.l_start < p.min_lobe_dur:
            return None
        if abs(self.l_area) > p.lobe_area_max:     # a turn, not a swerve
            self.prev = None
            return None
        prev, self.prev = self.prev, lobe
        if prev is None:
            return None
        if (prev[0] != lobe[0] and lobe[1] - prev[2] <= p.max_gap
                and abs(prev[4] + lobe[4]) <= p.net_max
                and max(prev[5], lobe[5]) >= p.min_peak_ah):
            self.prev = None
            return {"start": prev[1], "end": t, "emit_t": t, "score": min(prev[3], lobe[3])}
        return None

    def step(self, t: float, gz: float, ah: float):
        p = self.p
        out = None
        if self.in_lobe:
            same_sign = (gz > 0) == (self.sign > 0)
            if abs(gz) < p.lobe_thr * p.off_ratio or not same_sign:
                out = self._close_lobe(t)
            else:
                self.l_peak = max(self.l_peak, abs(gz))
                self.l_area += gz * DT
                self.l_ah = max(self.l_ah, ah)
                return None
        if not self.in_lobe and abs(gz) > p.lobe_thr:
            self.in_lobe = True
            self.sign = 1 if gz > 0 else -1
            self.l_start, self.l_peak, self.l_area, self.l_ah = t, abs(gz), gz * DT, ah
        # expire a stale first lobe
        if self.prev is not None and not self.in_lobe and t - self.prev[2] > p.max_gap:
            self.prev = None
        return out


def run_brake(df: pd.DataFrame, p: BrakeParams) -> pd.DataFrame:
    det, out = BrakeDetector(p), []
    for t, ah, gz in zip(df.t.to_numpy(), df.ah_f.to_numpy(), df.gz_f.to_numpy()):
        e = det.step(float(t), float(ah), float(gz))
        if e:
            out.append(e)
    return pd.DataFrame(out, columns=["start", "end", "emit_t", "score"])


def run_swerve(df: pd.DataFrame, p: SwerveParams) -> pd.DataFrame:
    det, out = SwerveDetector(p), []
    for t, gz, ah in zip(df.t.to_numpy(), df.gz_f.to_numpy(), df.ah_f.to_numpy()):
        e = det.step(float(t), float(gz), float(ah))
        if e:
            out.append(e)
    return pd.DataFrame(out, columns=["start", "end", "emit_t", "score"])


def params_dict(p) -> dict:
    return asdict(p)
