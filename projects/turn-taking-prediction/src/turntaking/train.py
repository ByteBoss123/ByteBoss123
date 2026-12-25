"""Train on train meetings, choose everything on dev, score test once, write reports/results.json."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .policy import auc, draws, evaluate, outcome

TARGETS = (0.05, 0.10, 0.20)


def load(root: Path):
    ev, arr = [], {k: [] for k in ("mid", "pooled", "prosody", "smart_turn")}
    for f in sorted((root / "feats").glob("*.npz")):
        if "tmp" in f.name:
            continue
        e = pd.read_parquet(root / "clips" / f"{f.stem}.parquet").reset_index(drop=True)
        z = np.load(f)
        for k in arr:
            arr[k].append(z[k] if len(z[k]) else np.full(len(e), np.nan, np.float32))
        ev.append(e)
    return pd.concat(ev, ignore_index=True), {k: np.concatenate(v) for k, v in arr.items()}


class Tuned(torch.nn.Module):
    """Whisper-tiny's top two encoder layers plus an attention-pooling head."""

    def __init__(self):
        super().__init__()
        from transformers import WhisperModel
        e = WhisperModel.from_pretrained("openai/whisper-tiny", attn_implementation="sdpa").encoder
        self.layers, self.norm = e.layers[2:], e.layer_norm
        self.score = torch.nn.Linear(384, 1)
        self.head = torch.nn.Sequential(torch.nn.Linear(768, 128), torch.nn.GELU(), torch.nn.Dropout(0.2), torch.nn.Linear(128, 1))

    def forward(self, h):
        for layer in self.layers:
            h = layer(h, attention_mask=None)
            h = h[0] if isinstance(h, tuple) else h
        h = self.norm(h)
        w = self.score(h).softmax(1)
        return self.head(torch.cat([(w * h).sum(1), h[:, -10:].mean(1)], 1))[:, 0]


def predict(m, X, idx):
    m.eval()
    with torch.inference_mode():
        return np.concatenate([m(torch.from_numpy(X[idx[i:i + 64]].astype(np.float32))).sigmoid().numpy() for i in range(0, len(idx), 64)])


def fine_tune(X, y, tr, de, epochs=4, seed=0):
    torch.manual_seed(seed)
    rng, m = np.random.default_rng(seed), Tuned()
    groups = [{"params": [*m.layers.parameters(), *m.norm.parameters()], "lr": 5e-5}, {"params": [*m.score.parameters(), *m.head.parameters()], "lr": 5e-4}]
    opt = torch.optim.AdamW(groups, weight_decay=0.01)
    steps = epochs * (len(tr) // 32)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [g["lr"] for g in groups], total_steps=steps + 1, pct_start=0.15)
    best, log = (0, None), []
    for ep in range(epochs):
        m.train()
        order, t, tot = rng.permutation(tr), time.time(), 0.0
        for i in range(0, len(order) - 31, 32):
            b = np.sort(order[i:i + 32])
            loss = torch.nn.functional.binary_cross_entropy_with_logits(m(torch.from_numpy(X[b].astype(np.float32))), torch.from_numpy(y[b].astype(np.float32)))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item() * 32
        a = roc_auc_score(y[de], predict(m, X, de))
        log.append({"epoch": ep + 1, "train_loss": round(tot / len(order), 4), "dev_auroc": round(a, 4)})
        print(log[-1], f"{time.time() - t:.0f}s", flush=True)
        if a > best[0]:
            best = (a, {k: v.clone() for k, v in m.state_dict().items()})
    m.load_state_dict(best[1])
    return m, log


def main():
    root = Path(__file__).resolve().parents[2]
    ev, A = load(root / "data")
    y = 1 - ev.hold.to_numpy()                                   # 1 = finished
    tr, de, te = (np.flatnonzero(ev.part == p) for p in ("train", "dev", "test"))
    people = {p: set(ev.person[ev.part == p]) for p in ("train", "dev", "test")}
    assert not people["train"] & people["test"] and not people["dev"] & people["test"] and not people["train"] & people["dev"]
    print({p: (len(i), round(ev.hold.to_numpy()[i].mean(), 3)) for p, i in (("train", tr), ("dev", de), ("test", te))}, flush=True)
    dt, S, choices = np.concatenate([de, te]), {"Silence timer": None}, {}

    def put(name, s):
        full = np.full(len(ev), np.nan)
        full[dt] = s
        S[name] = full

    def pick(name, models, X):
        d = {k: roc_auc_score(y[de], m.fit(X[tr], y[tr]).predict_proba(X[de])[:, 1]) for k, m in models.items()}
        b = max(d, key=d.get)
        choices[name] = {"chosen": b, "dev_auroc": {k: round(v, 4) for k, v in d.items()}}
        put(name, models[b].predict_proba(X[dt])[:, 1])

    lr = lambda C: make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000))
    pick("Prosody features", {"logistic": lr(1.0), "boosted trees": HistGradientBoostingClassifier(max_leaf_nodes=8, learning_rate=0.05, max_iter=200, l2_regularization=5, random_state=0)}, A["prosody"])
    choices["Smart Turn v3.2"] = {"dev_auroc": round(roc_auc_score(y[de], A["smart_turn"][de]), 4)}
    put("Smart Turn v3.2", A["smart_turn"][dt])
    pick("Whisper-tiny, frozen", {f"C={c}": lr(c) for c in (1e-4, 1e-3, 1e-2)}, A["pooled"])
    tail = ev.text.fillna("").str.lower().map(lambda t: " ".join(("^ " * 3 + t).split()[-3:]))
    vec = TfidfVectorizer(ngram_range=(1, 3), min_df=3, token_pattern=r"\S+").fit(tail.iloc[tr])
    T = vec.transform(tail)
    pick("Last words (manual transcript)", {f"C={c}": LogisticRegression(C=c, max_iter=3000) for c in (0.3, 1, 3)}, T)
    m, log = fine_tune(A["mid"], y, tr, de)
    choices["Whisper-tiny, fine-tuned"] = log
    put("Whisper-tiny, fine-tuned", np.concatenate([predict(m, A["mid"], de), predict(m, A["mid"], te)]))
    torch.save(m.state_dict(), root / "data" / "tuned.pt")

    hold, gap = ev.hold.to_numpy(), ev.resume_gap.to_numpy(float)
    D = draws(ev.meeting.to_numpy()[te])
    q = lambda v: [round(float(x), 4) for x in np.percentile(v, [2.5, 97.5])]
    res, whens = {}, {}
    for name, s in S.items():
        r = {"policy": {}}
        if s is not None:
            b = [auc(hold[te][i], s[te][i]) for i in D]
            r.update(auroc=round(auc(hold[te], s[te]), 4), auroc_ci95=q(b), _b=b)
        for t in TARGETS:
            o = evaluate(*({"hold": hold[i], "gap": gap[i], "score": None if s is None else s[i]} for i in (de, te)), t)
            w = whens[name, t] = o.pop("when")
            bs = [outcome(hold[te][i], gap[te][i], w[i]) for i in D]
            r["policy"][str(t)] = {k: round(v, 4) if np.isfinite(v) else None for k, v in o.items()} | {"interrupted_ci95": q([a for a, _ in bs]), "wait_ci95": q([b for _, b in bs]), "_w": [b for _, b in bs]}
        res[name] = r
    main_ = "Whisper-tiny, fine-tuned"
    diff = {}
    for o in S:
        if o != main_:
            diff[o] = {"wait_seconds": q(np.array(res[main_]["policy"]["0.1"]["_w"]) - np.array(res[o]["policy"]["0.1"]["_w"]))}
            if "_b" in res[o]:
                diff[o]["auroc"] = q(np.array(res[main_]["_b"]) - np.array(res[o]["_b"]))
    for r in res.values():
        r.pop("_b", None)
        for p in r["policy"].values():
            p.pop("_w")
    rep = {"events": {p: {"n": len(i), "hold_share": round(float(hold[i].mean()), 3), "meetings": int(ev.meeting.iloc[i].nunique()), "people": len(people[p]),
                          "lapse_share_of_finished": round(float(ev.lapse.to_numpy()[i].sum() / (1 - hold[i]).sum()), 3)} for p, i in (("train", tr), ("dev", de), ("test", te))},
           "hold_pause_seconds_test": {k: round(float(np.nanpercentile(gap[te], v)), 2) for k, v in (("p25", 25), ("median", 50), ("p75", 75), ("p90", 90))},
           "choices_on_dev": choices, "test": res, "fine_tuned_minus_other_ci95": diff}
    (root / "reports" / "results.json").write_text(json.dumps(rep, indent=2))
    ev.iloc[te][["meeting", "speaker", "start", "end", "hold", "resume_gap", "lapse", "text"]].assign(**{n: s[te] for n, s in S.items() if s is not None}).to_csv(root / "reports" / "test_scores.csv", index=False, float_format="%.4f")
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    torch.set_num_threads(2)
    main()
