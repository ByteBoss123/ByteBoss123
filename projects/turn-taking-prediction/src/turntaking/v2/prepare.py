"""Second study: split, events with causal speaker history, and 8 s clips (audio up to 200 ms after speech stops)."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import io
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import soundfile as sf
import torch

from ..events import GAP, HORIZON, meeting_events, people, words
from ..prepare import SR, WINDOW, speech_of, turn_length

FINAL = ("EN2003", "EN2004", "EN2005", "EN2009", "ES2003", "ES2006", "ES2014", "TS3012")
CAP = {"train": 150, "dev": 150, "final": 250}
HISTORY = ["turn_length", "earlier_pauses", "earlier_hold_share", "earlier_median_pause", "pauses_this_turn"]


def split(ann: Path) -> pd.DataFrame:
    t = people(ann)
    t["part"] = np.where(t.meeting.str[:6].isin(FINAL), "final", t.part.replace("test", "dev"))
    dev = set(t.person[t.part == "dev"])
    clash = set(t.meeting[(t.part == "train") & t.person.isin(dev)])
    t = t[~t.meeting.isin(clash)].reset_index(drop=True)
    P = {p: set(g) for p, g in t.groupby("part").person}
    assert not P["train"] & P["dev"] and not P["train"] & P["final"] and not P["dev"] & P["final"]
    return t


def history(ev: pd.DataFrame) -> pd.DataFrame:
    """What was already known about this speaker's pauses at the moment of each decision. Only resolved earlier events count."""
    out = ev.copy()
    for c in HISTORY[1:]:
        out[c] = 0.0
    for _, g in ev.sort_values("end").groupby("speaker"):
        past, run = [], 0
        for r in g.itertuples():
            now = r.end + GAP
            known = [(h, x) for e, h, x in past if (h and e + x <= now) or e + HORIZON <= now]
            holds = [x for h, x in known if h]
            linked = past and past[-1][1] and abs(past[-1][0] + past[-1][2] - r.start) < 0.05
            run = run + 1 if linked else 0
            out.loc[r.Index, HISTORY[1:]] = [len(known), (len(holds) + 8) / (len(known) + 10), float(np.median(holds + [0.5] * 3)), run]
            past.append((r.end, r.hold, r.resume_gap))
    return out


def run(meeting, blob, table, root, model):
    out = root / "clips2" / f"{meeting}.npy"
    if out.exists():
        return
    x, sr = sf.read(io.BytesIO(blob), dtype="float32")
    assert sr == SR and x.ndim == 1
    with torch.inference_mode():
        prob = model.audio_forward(torch.from_numpy(x)[None], sr=SR)[0].numpy()
    t = table[table.meeting == meeting]
    W = {s: root / "ann" / "words" / f"{meeting}.{s}.words.xml" for s in t.speaker}
    ev = pd.DataFrame(meeting_events({s: speech_of(prob, words(p)) for s, p in W.items() if p.exists()}))
    ev["turn_length"] = turn_length(ev)
    ev = history(ev)
    n = len(ev)
    ev = ev.sample(min(n, CAP[t.part.iloc[0]]), random_state=0).sort_values("end").reset_index(drop=True)
    clips = np.zeros((len(ev), WINDOW * SR), np.int16)
    for i, r in enumerate(ev.itertuples()):
        e = int((r.end + GAP) * SR)
        c = x[max(0, e - WINDOW * SR):e]
        clips[i, -len(c):] = np.clip(c * 32767, -32768, 32767)
    ev.merge(t.drop(columns="channel"), on="speaker", how="left").assign(meeting_total=n).to_parquet(out.with_suffix(".parquet"))
    tmp = out.with_name(meeting + ".tmp")
    with open(tmp, "wb") as f:
        np.save(f, clips)
    tmp.rename(out)
    print(time.strftime("%H:%M:%S"), meeting, t.part.iloc[0], n, round(ev.hold.mean(), 2), flush=True)


if __name__ == "__main__":
    from silero_vad import load_silero_vad
    torch.set_num_threads(1)
    root = Path(__file__).resolve().parents[3] / "data"
    (root / "clips2").mkdir(exist_ok=True)
    table, model = split(root / "ann"), load_silero_vad(onnx=True)
    keep, k, n = set(table.meeting), int(sys.argv[1]), int(sys.argv[2])
    for f in sorted((root / "pq").glob("*.parquet"))[k::n]:
        for b in pq.ParquetFile(f, memory_map=True).iter_batches(1, columns=["audio.path", "audio.bytes"]):
            a = b.to_pylist()[0]["audio"]
            m = a["path"].split(".")[0]
            if m in keep:
                try:
                    run(m, a["bytes"], table, root, model)
                except Exception as e:  # noqa: BLE001
                    print("FAILED", m, repr(e)[:200], flush=True)
