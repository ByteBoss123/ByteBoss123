"""Post-hoc audit of the committed v2 final predictions, no training or threshold changes.

Exact-rate timer: a randomized mixture of the adjacent distinct gap thresholds
when ties prevent a deterministic timer from matching the interruption count.
All timing is policy delay only, not end-to-end inference latency.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

MODELS = ("Prosody features", "Speaker's earlier pauses", "Smart Turn v3.2",
          "Whisper-small, frozen", "Whisper-small, fine-tuned", "Average of the two")
CHOSEN = MODELS[-1]


def matched_timer(gap, count):
    """Return expected wait of shortest timer mixture matching count exactly."""
    gap = np.sort(np.asarray(gap, dtype=float))
    if not len(gap) or not 0 <= count <= len(gap) or not np.isfinite(gap).all():
        raise ValueError("Invalid hold gaps or interruption count")
    thresholds = np.unique(np.r_[0.2, gap[gap >= 0.2]])
    # Interruption is strict: wait < gap.
    counts = len(gap) - np.searchsorted(gap, thresholds, side="right")
    if count > counts[0]:
        raise ValueError("Cannot match interruption rate with a minimum 200 ms wait")
    exact = np.flatnonzero(counts == count)
    if len(exact):
        return float(thresholds[exact[0]])
    j = np.flatnonzero(counts < count)[0]
    a, b = counts[j-1], counts[j]
    fraction = (count-b)/(a-b)
    return float(fraction*thresholds[j-1] + (1-fraction)*thresholds[j])


def metrics(h, g, p, w):
    finished = ~h
    if not h.any() or not finished.any():
        raise ValueError("Both hold and finished events are required")
    k = int(np.sum(w[h] < g[h]))
    t = matched_timer(g[h], k)
    delay = float(w[finished].mean())
    y = finished.astype(int)
    return {
        "events": len(h), "holds": int(h.sum()), "finished": int(finished.sum()),
        "interruptions": k, "interruption_rate": k/int(h.sum()),
        "mean_wait_ms": delay*1000, "median_wait_ms": float(np.median(w[finished]))*1000,
        "p95_wait_ms": float(np.quantile(w[finished], .95))*1000,
        "exact_rate_timer_expected_ms": t*1000, "saved_ms": (t-delay)*1000,
        "relative_saved": (t-delay)/t if t else None,
        "auroc": float(roc_auc_score(y, p)), "average_precision": float(average_precision_score(y,p)),
        "brier": float(np.mean((p-y)**2)),
    }


def calibrate(y,p):
    bins = np.minimum((p*10).astype(int), 9)
    out=[]
    for i in range(10):
        m=bins==i
        if m.any():
            out.append({"bin":i, "n":int(m.sum()), "confidence":float(p[m].mean()), "observed_finished":float(y[m].mean())})
    return {"ece":sum(x["n"]*abs(x["confidence"]-x["observed_finished"]) for x in out)/len(y),"bins":out}


def audit(df, draws=2000, seed=0):
    if df.duplicated(["meeting","speaker","start","end"]).any():
        raise ValueError("Duplicate decision rows")
    if not df.hold.isin([0,1]).all():
        raise ValueError("Invalid hold label")
    h=df.hold.to_numpy(bool)
    g=df.resume_gap.to_numpy(float)
    if not np.isfinite(g[h]).all() or (g[h]<.2).any():
        raise ValueError("Invalid hold gaps")
    groups=df.meeting.str[:6].replace({"EN2009":"EN2005"}).to_numpy()
    unique=np.unique(groups)
    idx={group:np.flatnonzero(groups==group) for group in unique}
    rng=np.random.default_rng(seed)
    res={"events":len(df),"meetings":int(df.meeting.nunique()),"meeting_series":len(unique),
         "bootstrap_draws":draws,"seed":seed,"design":"post-hoc audit; v2 development-selected policies unchanged",
         "models":{}}
    # Precompute one paired cluster sample per draw for the chosen model.
    samples=[np.concatenate([idx[c] for c in rng.choice(unique,len(unique))]) for _ in range(draws)]
    for name in MODELS:
        p=df["p_finished: "+name].to_numpy(float)
        w=df["wait_10%: "+name].to_numpy(float)
        if not (np.isfinite(p).all() and np.isfinite(w).all() and ((p>=0)&(p<=1)).all() and ((w>=.2)&(w<=3)).all()):
            raise ValueError("Invalid score or wait for "+name)
        m=metrics(h,g,p,w)
        m["calibration"]=calibrate(~h,p)
        if name==CHOSEN:
            # Same resamples for timer and model; only the wait-matching comparator changes.
            paired=[]
            for j in samples:
                hj, gj, wj=h[j],g[j],w[j]
                k=int(np.sum(wj[hj]<gj[hj]))
                paired.append((matched_timer(gj[hj],k)-wj[~hj].mean())*1000)
            m["saved_ms_ci95"]=np.percentile(paired,[2.5,97.5]).tolist()
            m["by_series"]={c:metrics(h[j],g[j],p[j],w[j]) for c,j in idx.items()}
            m["leave_one_series_out"]={c:metrics(h[groups!=c],g[groups!=c],p[groups!=c],w[groups!=c])["saved_ms"] for c in unique}
        res["models"][name]=m
    return res


def main():
    root=Path(__file__).resolve().parents[1]
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scores", type=Path, default=root/"reports/v2_final_scores.csv")
    ap.add_argument("--out", type=Path, default=root/"reports/v2_posthoc_audit.json")
    ap.add_argument("--draws", type=int, default=2000)
    a=ap.parse_args()
    if a.draws<1: ap.error("--draws must be positive")
    res=audit(pd.read_csv(a.scores),a.draws)
    res["source_sha256"]=hashlib.sha256(a.scores.read_bytes()).hexdigest()
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(res,indent=2,allow_nan=False)+"\n")
    print(json.dumps({k:v for k,v in res["models"][CHOSEN].items() if k not in ("calibration","by_series")},indent=2))
if __name__=="__main__":
    main()
