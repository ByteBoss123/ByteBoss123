"""Per-event inputs, computed once per meeting and cached. Everything sees only audio up to 200 ms after speech stops."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

SR, KEEP = 16000, 200          # KEEP: encoder frames (4 s) kept for the fine-tuned layers


def prosody(x: np.ndarray, start: float, end: float) -> list[float]:
    """Pitch, loudness and rhythm of the last second of speech. x ends 200 ms after speech stops."""
    import parselmouth
    n = len(x)
    x = x.astype(np.float64) / 32768
    sp = x[: n - int(0.2 * SR)]
    dur = min(end - start, 8.0)
    sp = sp[-int(max(dur, 1.0) * SR):]
    f = 160
    rms = 20 * np.log10(np.sqrt((sp[: len(sp) // f * f].reshape(-1, f) ** 2).mean(1)) + 1e-5)
    pit = parselmouth.Sound(sp[-2 * SR:], SR).to_pitch(time_step=0.01, pitch_floor=70, pitch_ceiling=400).selected_array["frequency"]
    v = np.flatnonzero(pit > 0)
    st = np.full(len(pit), np.nan)
    st[v] = 12 * np.log2(pit[v] / 100)
    med = np.nanmedian(st) if len(v) else 0.0
    last = v[-30:]
    slope = float(np.polyfit(last * 0.01, st[last], 1)[0]) if len(last) >= 8 else 0.0
    final = float(np.nanmean(st[v[-10:]]) - med) if len(v) >= 10 else 0.0
    run = 0                                                       # length of the final voiced run, a lengthening cue
    while run < len(v) and (run == 0 or v[-run - 1] == v[-run] - 1):
        run += 1
    lo, hi = np.percentile(rms, [10, 90])
    e = rms[-30:]
    return [dur, slope, final, run * 0.01, (len(pit) - 1 - v[-1]) * 0.01 if len(v) else 2.0, len(v) / max(len(pit), 1),
            float(np.nanstd(st)) if len(v) else 0.0, hi - lo, float(rms[-10:].mean() - hi), float(np.polyfit(np.arange(len(e)) * 0.01, e, 1)[0]),
            float((rms < lo + 0.25 * (hi - lo)).mean())]


PROSODY = ["speech_length", "pitch_slope", "final_pitch", "final_voiced_run", "unvoiced_tail", "voiced_share", "pitch_sd",
           "loudness_range", "final_loudness", "loudness_slope", "quiet_share"]


class Encoder:
    def __init__(self):
        from transformers import WhisperFeatureExtractor, WhisperModel
        self.fx = WhisperFeatureExtractor(feature_size=80, chunk_length=8)
        self.enc = WhisperModel.from_pretrained("openai/whisper-tiny", attn_implementation="sdpa").encoder.eval()

    def mel(self, clips):
        return self.fx(list(clips.astype(np.float32) / 32768), sampling_rate=SR, return_tensors="np", padding="max_length",
                       max_length=8 * SR, truncation=True, do_normalize=True).input_features.astype(np.float32)

    @torch.inference_mode()
    def run(self, mel):
        e = self.enc
        h = torch.nn.functional.gelu(e.conv1(torch.from_numpy(mel)))
        h = torch.nn.functional.gelu(e.conv2(h)).permute(0, 2, 1)
        h = h + e.embed_positions.weight[: h.shape[1]]
        mid = None
        for i, layer in enumerate(e.layers):
            h = layer(h, attention_mask=None)
            h = h[0] if isinstance(h, tuple) else h
            if i == 1:
                mid = h[:, -KEEP:]
        h = e.layer_norm(h)
        pooled = torch.cat([h[:, -100:].mean(1), h[:, -25:].mean(1), h[:, -10:].mean(1)], 1)
        return mid.half().numpy(), pooled.numpy()


def run(meeting: str, root: Path, enc: Encoder, smart):
    """Smart Turn is a comparison system, so it is only scored on dev and test meetings."""
    out = root / "feats" / f"{meeting}.npz"
    if out.exists():
        return 0
    ev = pd.read_parquet(root / "clips" / f"{meeting}.parquet").reset_index(drop=True)
    clips = np.load(root / "clips" / f"{meeting}.npz")["clips"]
    tl = ev.turn_length.to_numpy()
    score = ev.part.iloc[0] != "train"
    pro = np.array([prosody(c, r.start, r.end) for c, r in zip(clips, ev.itertuples())], np.float32)
    mids, pooled, turn = [], [], []
    for i in range(0, len(ev), 16):
        c = clips[i:i + 16]
        m = enc.mel(c)
        a, b = enc.run(m)
        mids.append(a)
        pooled.append(b)
        if not score:
            continue
        c = c.copy()                                              # Smart Turn's docs ask for the current turn only
        for k, t in enumerate(tl[i:i + 16]):
            c[k, : max(0, 8 * SR - int((t + 0.1) * SR))] = 0
        turn.append(smart.run(None, {"input_features": enc.mel(c)})[0][:, 0])
    out.parent.mkdir(exist_ok=True)
    np.savez(out.with_suffix(".tmp.npz"), mid=np.concatenate(mids), pooled=np.concatenate(pooled), prosody=pro,
             smart_turn=np.concatenate(turn) if score else [], turn_length=tl.astype(np.float32))
    out.with_suffix(".tmp.npz").rename(out)
    return len(ev)


if __name__ == "__main__":
    import onnxruntime as ort
    torch.set_num_threads(int(sys.argv[1]) if len(sys.argv) > 1 else 2)
    root = Path(__file__).resolve().parents[2] / "data"
    so = ort.SessionOptions()
    so.intra_op_num_threads = torch.get_num_threads()
    smart = ort.InferenceSession(str(root / "smart-turn-v3.2-gpu.onnx"), so)
    enc = Encoder()
    idle = 0
    while idle < 40:                                              # keeps up with prepare.py while it is still downloading
        todo = [f for f in sorted((root / "clips").glob("*.npz")) if "tmp" not in f.name and not (root / "feats" / f.name).exists()]
        idle = 0 if todo else idle + 1
        if not todo:
            time.sleep(5)
        for f in todo[:1]:
            t = time.time()
            n = run(f.stem, root, enc, smart)
            if n:
                print(time.strftime("%H:%M:%S"), f.stem, n, f"{(time.time() - t) / n * 1000:.0f} ms/event", flush=True)
