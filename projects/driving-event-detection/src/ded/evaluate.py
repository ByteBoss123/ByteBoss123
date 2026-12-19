"""Event-level matching and precision / recall against triaged ground truth.

A detection matches a ground-truth event of the target class when their
intervals overlap (with a tolerance). Each ground-truth event is matched at
most once, highest-scoring detection first; extra detections on an already
matched event count as duplicates (false positives).

Every false positive is attributed to what it fired on:
  * a labeled event of another class (e.g. a hard turn firing the swerve detector)
  * an unlabeled stretch of driving. The dataset only labels the scripted
    maneuvers, so some of these may be real but unlabeled events; they are
    still counted as false positives (the strict reading).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TOL = 0.5  # s, interval-overlap tolerance


def _overlap(a0, a1, b0, b1, tol=TOL):
    return (a0 <= b1 + tol) and (b0 <= a1 + tol)


def match(dets: pd.DataFrame, gt: pd.DataFrame, target: str, tol: float = TOL) -> pd.DataFrame:
    """dets/gt for ONE trip. Returns dets with columns matched_event_id, fp_source."""
    dets = dets.sort_values("score", ascending=False).copy()
    tgt = gt[gt.label == target]
    used: set[str] = set()
    m_ids, src = [], []
    for _, d in dets.iterrows():
        hit = None
        for _, g in tgt.iterrows():
            if _overlap(d.start, d.end, g.start, g.end, tol):
                hit = g.event_id
                break
        if hit is not None and hit not in used:
            used.add(hit)
            m_ids.append(hit)
            src.append(None)
            continue
        m_ids.append(None)
        if hit is not None:
            src.append("duplicate")
            continue
        other = gt[(gt.label != target)]
        o = [g.label for _, g in other.iterrows() if _overlap(d.start, d.end, g.start, g.end, tol)]
        src.append(o[0] if o else "unlabeled")
    dets["matched_event_id"] = m_ids
    dets["fp_source"] = src
    return dets.sort_values("start").reset_index(drop=True)


def prf(n_tp: int, n_det: int, n_gt: int) -> dict:
    p = n_tp / n_det if n_det else float("nan")
    r = n_tp / n_gt if n_gt else float("nan")
    f = 2 * p * r / (p + r) if n_det and n_gt and (p + r) > 0 else 0.0
    return {"tp": n_tp, "detections": n_det, "gt_events": n_gt,
            "precision": p, "recall": r, "f1": f}


def score_trips(matched: list[pd.DataFrame], gts: list[pd.DataFrame], target: str) -> dict:
    n_tp = sum(int(m.matched_event_id.notna().sum()) for m in matched)
    n_det = sum(len(m) for m in matched)
    n_gt = sum(int((g.label == target).sum()) for g in gts)
    return prf(n_tp, n_det, n_gt)


def latency(matched: pd.DataFrame, gt: pd.DataFrame, ref: str = "end") -> np.ndarray:
    """Seconds from the labeled event's start or end to the moment the detector emitted."""
    tp = matched[matched.matched_event_id.notna()].merge(
        gt[["event_id", "start", "end"]], left_on="matched_event_id", right_on="event_id",
        suffixes=("", "_gt"))
    return (tp.emit_t - tp[f"{ref}_gt"]).to_numpy()
