"""Find each meeting's decision points and keep the 8 s of audio before each one.

Audio: AMI Mix-Headset recordings (all close-talking microphones mixed to one channel), from the Hugging Face copy
diarizers-community/ami, config ihm."""
from __future__ import annotations

import io
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import soundfile as sf
import torch

from .events import GAP, meeting_events, people, spans, stretches, words

SR, WINDOW, CHUNK = 16000, 8, 512
USED = set((Path(__file__).parent / "meetings.txt").read_text().split())      # the 77 meetings in the reported run
CAP = {"train": 150, "dev": 150, "test": 150}          # events drawn at random per meeting, to bound the run time


def speech_of(prob, ws):
    out = []
    for a, b in spans(ws):
        i, j = int(a * SR / CHUNK), int(np.ceil(b * SR / CHUNK))
        out += stretches(prob[i:j], ws, start=i * CHUNK / SR, hop=CHUNK / SR)
    return sorted(out)


def run(meeting, blob, table, root, model):
    out = root / "clips" / f"{meeting}.npz"
    if out.exists():
        return
    x, sr = sf.read(io.BytesIO(blob), dtype="float32")
    assert sr == SR and x.ndim == 1
    with torch.inference_mode():
        prob = model.audio_forward(torch.from_numpy(x)[None], sr=SR)[0].numpy()
    t = table[table.meeting == meeting]
    speech = {s: speech_of(prob, words(root / "ann" / "words" / f"{meeting}.{s}.words.xml")) for s in t.speaker
              if (root / "ann" / "words" / f"{meeting}.{s}.words.xml").exists()}
    ev = pd.DataFrame(meeting_events(speech))
    ev["turn_length"] = turn_length(ev)
    total = len(ev)
    ev = ev.sample(min(total, CAP[t.part.iloc[0]]), random_state=0).sort_values("end").reset_index(drop=True)
    clips = np.zeros((len(ev), WINDOW * SR), np.int16)
    for i, r in enumerate(ev.itertuples()):
        e = int((r.end + GAP) * SR)
        c = x[max(0, e - WINDOW * SR):e]
        clips[i, -len(c):] = np.clip(c * 32767, -32768, 32767)
    ev = ev.merge(t.drop(columns="channel"), on="speaker", how="left").assign(meeting_total=total)
    ev.to_parquet(root / "clips" / f"{meeting}.parquet")
    np.savez(out.with_suffix(".tmp.npz"), clips=clips)
    out.with_suffix(".tmp.npz").rename(out)
    print(time.strftime("%H:%M:%S"), meeting, t.part.iloc[0], total, "events, hold", round(ev.hold.mean(), 2), flush=True)


def turn_length(ev: pd.DataFrame) -> np.ndarray:
    """Seconds since this speaker's current turn began: chained back through pauses that were holds."""
    out = np.zeros(len(ev))
    for _, g in ev.sort_values("end").groupby("speaker"):
        begin, prev = None, None
        for r in g.itertuples():
            linked = prev is not None and prev.hold == 1 and abs(prev.end + prev.resume_gap - r.start) < 0.05
            begin = begin if linked else r.start
            out[ev.index.get_loc(r.Index)] = r.end + GAP - begin
            prev = r
    return out


if __name__ == "__main__":
    from silero_vad import load_silero_vad
    torch.set_num_threads(1)
    root = Path(__file__).resolve().parents[2] / "data"
    (root / "clips").mkdir(exist_ok=True)
    table, model = people(root / "ann"), load_silero_vad(onnx=True)
    k, n = int(sys.argv[1]), int(sys.argv[2])
    for f in sorted((root / "pq").glob("*.parquet"), key=lambda f: (f.name.startswith("train"), f.name))[k::n]:
        for b in pq.ParquetFile(f, memory_map=True).iter_batches(1, columns=["audio.path", "audio.bytes"]):    # one meeting in memory at a time
            a = b.to_pylist()[0]["audio"]
            m = a["path"].split(".")[0]
            if m not in USED:
                continue
            try:
                run(m, a["bytes"], table, root, model)
            except Exception as e:  # noqa: BLE001
                print("FAILED", m, repr(e)[:200], flush=True)
