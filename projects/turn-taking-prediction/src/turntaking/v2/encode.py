"""Whisper-small encoder features, prosody and (dev/final only) Smart Turn scores for each clip."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..features import SR, prosody

LAYERS, CUT, KEEP = (4, 6, 8, 10, 12), 8, 200          # pooled layers; layer whose last 4 s feed the fine-tuned part


class Encoder:
    def __init__(self, name="openai/whisper-small"):
        from transformers import WhisperFeatureExtractor, WhisperModel
        self.fx = WhisperFeatureExtractor(feature_size=80, chunk_length=8)
        self.enc = WhisperModel.from_pretrained(name, attn_implementation="sdpa").encoder.eval()

    def mel(self, clips):
        return self.fx(list(clips.astype(np.float32) / 32768), sampling_rate=SR, return_tensors="np", padding="max_length",
                       max_length=8 * SR, truncation=True, do_normalize=True).input_features.astype(np.float32)

    def run(self, mel):
        e, pooled, mid = self.enc, [], None
        with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16):
            h = torch.nn.functional.gelu(e.conv2(torch.nn.functional.gelu(e.conv1(torch.from_numpy(mel))))).permute(0, 2, 1)
            h = h + e.embed_positions.weight[: h.shape[1]]
            for i, layer in enumerate(e.layers, 1):
                h = layer(h, attention_mask=None)
                h = h[0] if isinstance(h, tuple) else h
                if i == CUT:
                    mid = h[:, -KEEP:].float().half().numpy()
                if i in LAYERS:
                    g = (e.layer_norm(h) if i == len(e.layers) else h).float()
                    pooled.append(torch.cat([g[:, -100:].mean(1), g[:, -25:].mean(1), g[:, -10:].mean(1)], 1))
        return mid, torch.stack(pooled, 1).half().numpy()


def run(m, root, enc, smart):
    out, ev = root / "feats2" / f"{m}.npz", pd.read_parquet(root / "clips2" / f"{m}.parquet")
    clips, score = np.load(root / "clips2" / f"{m}.npy"), ev.part.iloc[0] != "train"
    pro = np.array([prosody(c, r.start, r.end) for c, r in zip(clips, ev.itertuples())], np.float32)
    mids, pooled, turn = [], [], []
    for i in range(0, len(ev), 16):
        c = clips[i:i + 16]
        a, b = enc.run(enc.mel(c))
        mids.append(a)
        pooled.append(b)
        if score:
            c = c.copy()
            for k, t in enumerate(ev.turn_length.to_numpy()[i:i + 16]):
                c[k, : max(0, 8 * SR - int((t + 0.1) * SR))] = 0
            turn.append(smart.run(None, {"input_features": enc.mel(c)})[0][:, 0])
    np.save(root / "feats2" / f"{m}.mid.npy", np.concatenate(mids))
    np.savez(root / "feats2" / f"{m}.tmp.npz", pooled=np.concatenate(pooled), prosody=pro, smart_turn=np.concatenate(turn) if score else np.full(len(ev), np.nan))
    (root / "feats2" / f"{m}.tmp.npz").rename(out)
    return len(ev)


if __name__ == "__main__":
    import onnxruntime as ort
    torch.set_num_threads(int(sys.argv[1]) if len(sys.argv) > 1 else 2)
    root = Path(__file__).resolve().parents[3] / "data"
    (root / "feats2").mkdir(exist_ok=True)
    so = ort.SessionOptions()
    so.intra_op_num_threads = torch.get_num_threads()
    smart, enc = ort.InferenceSession(str(root / "smart-turn-v3.2-gpu.onnx"), so), Encoder()
    idle = 0
    while idle < 12:
        todo = [f.stem for f in sorted((root / "clips2").glob("*.npy")) if not (root / "feats2" / f"{f.stem}.npz").exists()]
        idle = 0 if todo else idle + 1
        if not todo:
            time.sleep(5)
        for m in todo[:1]:
            t = time.time()
            n = run(m, root, enc, smart)
            print(time.strftime("%H:%M:%S"), m, n, f"{(time.time() - t) / n * 1000:.0f} ms/event", flush=True)
