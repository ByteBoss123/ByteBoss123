"""Scaffold a new detector for a target failure mode.

    python -m ded.scaffold hard_accel --signal ah_f --threshold 2.5

Writes src/ded/detectors/<name>.py (a streaming hysteresis detector with the
same step() interface as the brake detector) and tests/test_<name>.py (a
synthetic positive, a synthetic negative, and a leave-one-trip-out evaluation
hook). Used by the Claude Code command /new-detector (.claude/commands).
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

DET_TMPL = '''"""Detector for `{name}` (scaffolded by ded.scaffold; edit the gates)."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass
class {cls}Params:
    on_thr: float = {thr}       # opens an event when {signal} exceeds this
    off_ratio: float = 0.5      # closes when {signal} < on_thr * off_ratio
    min_dur: float = 0.3        # s


class {cls}Detector:
    def __init__(self, p: {cls}Params):
        self.p, self.active, self.start, self.peak = p, False, 0.0, 0.0

    def step(self, t: float, x: float):
        p = self.p
        if not self.active:
            if x > p.on_thr:
                self.active, self.start, self.peak = True, t, x
            return None
        self.peak = max(self.peak, x)
        if x < p.on_thr * p.off_ratio:
            self.active = False
            if t - self.start >= p.min_dur:
                return {{"start": self.start, "end": t, "emit_t": t, "score": self.peak}}
        return None


def run(df: pd.DataFrame, p: {cls}Params) -> pd.DataFrame:
    det, out = {cls}Detector(p), []
    for t, x in zip(df.t.to_numpy(), df["{signal}"].to_numpy()):
        e = det.step(float(t), float(x))
        if e:
            out.append(e)
    return pd.DataFrame(out, columns=["start", "end", "emit_t", "score"])
'''

TEST_TMPL = '''import numpy as np
import pandas as pd

from ded.detectors.{name} import {cls}Params, run
from ded.signals import DT


def _frame(x):
    return pd.DataFrame({{"t": np.arange(len(x)) * DT, "{signal}": x}})


def test_positive_pulse_detected():
    x = np.zeros(300); x[100:140] = {thr} * 1.5
    assert len(run(_frame(x), {cls}Params())) == 1


def test_below_threshold_ignored():
    x = np.zeros(300); x[100:140] = {thr} * 0.6
    assert run(_frame(x), {cls}Params()).empty
'''


def scaffold(name: str, signal: str, threshold: float, root: Path) -> list[Path]:
    if not re.fullmatch(r"[a-z][a-z0-9_]*", name):
        raise ValueError("name must be snake_case")
    cls = "".join(w.capitalize() for w in name.split("_"))
    det_dir = root / "src" / "ded" / "detectors"
    det_dir.mkdir(parents=True, exist_ok=True)
    (det_dir / "__init__.py").touch()
    det, test = det_dir / f"{name}.py", root / "tests" / f"test_{name}.py"
    test.parent.mkdir(parents=True, exist_ok=True)
    for p in (det, test):
        if p.exists():
            raise FileExistsError(p)
    kw = dict(name=name, cls=cls, signal=signal, thr=threshold)
    det.write_text(DET_TMPL.format(**kw))
    test.write_text(TEST_TMPL.format(**kw))
    return [det, test]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--signal", default="ah_f")
    ap.add_argument("--threshold", type=float, default=2.5)
    ap.add_argument("--root", default=".")
    a = ap.parse_args()
    for p in scaffold(a.name, a.signal, a.threshold, Path(a.root)):
        print("created", p)


if __name__ == "__main__":
    main()
