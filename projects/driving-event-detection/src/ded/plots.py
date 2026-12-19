"""Figures for the README: threshold sweeps and example signatures."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .signals import add_filtered, load_all


def main(raw="data/raw", out="outputs"):
    out = Path(out)
    cur = pd.read_csv(out / "pr_curves.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, tgt in zip(axes, ["hard_brake", "hard_swerve"]):
        for det, style in [("rules", "o-"), ("ml", "s--")]:
            c = cur[(cur.target == tgt) & (cur.detector == det)].dropna(subset=["precision"])
            ax.plot(c.recall, c.precision, style, ms=4, label=det)
        ax.set(title=tgt.replace("_", " "), xlabel="recall (event level)", ylabel="precision",
               xlim=(0, 1.05), ylim=(0, 1.05))
        ax.grid(alpha=.3); ax.legend()
    fig.suptitle("Threshold sweeps (rules: all trips; ML: out-of-fold probabilities). Diagnostic only.",
                 fontsize=9)
    fig.tight_layout(); fig.savefig(out / "pr_sweeps.png", dpi=130)

    trips = {t.trip_id: t for t in load_all(raw)}
    picks = [("21", "hard_brake"), ("16", "hard_swerve"), ("16", "hard_turn"), ("17", "hard_accel")]
    fig, axes = plt.subplots(len(picks), 1, figsize=(9, 9), sharex=False)
    twins = []
    for ax, (tid, lab) in zip(axes, picks):
        tr = trips[tid]
        e = tr.events[tr.events.label == lab].iloc[0]
        f = add_filtered(tr.signals)
        w = f[(f.t >= e.start - 3) & (f.t <= e.end + 3)]
        ax.plot(w.t, w.ah_f, label="horizontal accel, filtered (m/s²)")
        ax2 = ax.twinx()
        ax2.plot(w.t, w.gz_f, color="tab:red", label="yaw rate, filtered (rad/s)")
        ax2.set_ylim(-1.5, 1.5)
        ax2.set_ylabel("rad/s", fontsize=8); ax.set_ylabel("m/s²", fontsize=8)
        twins.append(ax2)
        ax.axvspan(e.start, e.end, color="grey", alpha=.2)
        ax.set_title(f"trip {tid}: labeled {lab.replace('_', ' ')}", fontsize=9)
        ax.set_ylim(0, 7)
    axes[0].legend(loc="upper left", fontsize=7)
    twins[0].legend(loc="upper right", fontsize=7)
    axes[-1].set_xlabel("trip time (s)")
    fig.tight_layout(); fig.savefig(out / "event_signatures.png", dpi=130)




def vehicle_plot(out="outputs"):
    """IMU vs CAN longitudinal acceleration on the hardest-braking held-out segment."""
    import json
    out = Path(out)
    p = out / "vehicle_frame_signals.parquet"
    if not p.exists():
        return
    from .vehicle import prepare  # noqa: F401  (signals already prepared)
    df = pd.read_parquet(p)
    test = df[df.split == "test"] if "split" in df else df
    sid = test.groupby("segment_id").decel_can.max().idxmax()
    g = df[df.segment_id == sid]
    tau = json.loads((out / "vehicle_frame_metrics.json").read_text())[
        "tau_selection_on_tune_drives"]["chosen_tau_s"]
    fig, ax = plt.subplots(figsize=(9, 3.4))
    ax.plot(g.t, g.a_can, label="CAN wheel-speed derivative (reference)", lw=2, color="black")
    ax.plot(g.t, g.a_long_frozen, label="IMU, frozen 10 s bias", alpha=.8)
    ax.plot(g.t, g.a_long, label=f"IMU, tracked bias (tau={tau:.0f} s)", alpha=.9)
    ax.axvspan(0, 10, color="grey", alpha=.15)
    ax.set(xlabel="segment time (s)", ylabel="longitudinal accel (m/s²)",
           title=f"comma2k19 held-out segment {sid.split('|')[-1]}")
    ax.legend(fontsize=7); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(out / "vehicle_frame_agreement.png", dpi=130)


if __name__ == "__main__":
    main()
    vehicle_plot()
