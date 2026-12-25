from __future__ import annotations

import time

import numpy as np
import torch
from torch import nn

from .policy import GRID


def fit_head(X, Y, tr, hidden=0, wd=1e-2, drop=0.3, epochs=12, lr=1e-3, seed=0, X2=None):
    """Linear or one-hidden-layer network on fixed features, one output per wait in GRID. Returns a predict function."""
    torch.manual_seed(seed)
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-5
    Z = torch.from_numpy(((X - mu) / sd).clip(-6, 6).astype(np.float32))
    if hidden:
        m = nn.Sequential(nn.Dropout(drop), nn.Linear(X.shape[1], hidden), nn.GELU(), nn.Dropout(drop), nn.Linear(hidden, len(GRID)))
    else:
        m = nn.Sequential(nn.Dropout(drop), nn.Linear(X.shape[1], len(GRID)))
    base = torch.from_numpy(np.clip(Y[tr].mean(0), 1e-3, 1 - 1e-3))
    m[-1].bias.data = torch.log(base / (1 - base)).float()
    m[-1].weight.data *= 0.1
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=wd)
    n = epochs * (len(tr) // 128)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, n)
    T, rng = torch.from_numpy(Y), np.random.default_rng(seed)
    for _ in range(epochs):
        o = rng.permutation(tr)
        for i in range(0, len(o) - 127, 128):
            b = o[i:i + 128]
            loss = nn.functional.binary_cross_entropy_with_logits(m(Z[b]), T[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sch.step()
    m.eval()
    with torch.inference_mode():
        return m(Z).sigmoid().numpy()


class Tuned(nn.Module):
    """Top four Whisper-small encoder layers, attention pooling, plus prosody and speaker history."""

    def __init__(self, extra, name="openai/whisper-small", cut=8, drop=0.3):
        super().__init__()
        from transformers import WhisperModel
        e = WhisperModel.from_pretrained(name, attn_implementation="sdpa").encoder
        d = e.config.d_model
        self.layers, self.norm = e.layers[cut:], e.layer_norm
        self.score = nn.Linear(d, 1)
        self.extra = nn.Sequential(nn.Linear(extra, 64), nn.GELU())
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(2 * d + 64, 128), nn.GELU(), nn.Dropout(drop), nn.Linear(128, len(GRID)))

    def forward(self, h, x):
        with torch.autocast("cpu", dtype=torch.bfloat16):
            for layer in self.layers:
                h = layer(h, attention_mask=None)
                h = h[0] if isinstance(h, tuple) else h
        h = self.norm(h.float())
        w = self.score(h).softmax(1)
        return self.head(torch.cat([(w * h).sum(1), h[:, -10:].mean(1), self.extra(x)], 1))


class Mid:
    """Reads the cached layer-8 frames from disk, a batch at a time."""

    def __init__(self, folder, files):
        self.folder, self.files, self.open = folder, files, {}

    def __getitem__(self, idx):
        out = []
        for i in idx:
            m, k = self.files[i]
            if m not in self.open:
                self.open[m] = np.load(self.folder / f"{m}.mid.npy", mmap_mode="r")
            out.append(self.open[m][k])
        return torch.from_numpy(np.stack(out).astype(np.float32))


def predict(m, mid, Z, idx):
    m.eval()
    with torch.inference_mode():
        return np.concatenate([m(mid[idx[i:i + 32]], Z[idx[i:i + 32]]).sigmoid().numpy() for i in range(0, len(idx), 32)])


def fine_tune(mid, X, Y, tr, de, report, epochs=3, lr=2e-5, seed=0, batch=32):
    torch.manual_seed(seed)
    Z = torch.from_numpy(((X - X[tr].mean(0)) / (X[tr].std(0) + 1e-5)).clip(-6, 6).astype(np.float32))
    T, rng, m = torch.from_numpy(Y), np.random.default_rng(seed), Tuned(X.shape[1])
    g = [{"params": [*m.layers.parameters(), *m.norm.parameters()], "lr": lr}, {"params": [*m.score.parameters(), *m.extra.parameters(), *m.head.parameters()], "lr": 5e-4}]
    opt = torch.optim.AdamW(g, weight_decay=0.05)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, [q["lr"] for q in g], total_steps=epochs * (len(tr) // batch) + 1, pct_start=0.15)
    preds = []
    for ep in range(epochs):
        m.train()
        o, t, tot = rng.permutation(tr), time.time(), 0.0
        for i in range(0, len(o) - batch + 1, batch):
            b = o[i:i + batch]
            loss = nn.functional.binary_cross_entropy_with_logits(m(mid[b], Z[b]), T[b])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            sch.step()
            tot += loss.item() * batch
        p = predict(m, mid, Z, de)
        preds.append(({k: v.clone() for k, v in m.state_dict().items()}, p))
        print("epoch", ep + 1, "loss", round(tot / len(o), 4), report(p), f"{time.time() - t:.0f}s", flush=True)
    return m, preds
