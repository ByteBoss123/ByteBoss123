"""Find every point where a speaker falls silent, and label what happened next.

Speech is located in the mixed meeting recording with a voice activity detector (Silero) and assigned to a person where the
manual transcript says they are talking. The word timings in the corpus can't be used alone: they run words together and hide
most pauses under a second.

Every silence of 200 ms or more, with nobody else talking, is one decision for a voice assistant: has this person
finished, or are they just pausing?

  hold      the same speaker continues within 3 s, before anyone else takes the floor
  finished  someone else takes the floor first, or the speaker stays silent for 3 s

Short acknowledgements by listeners ("mm-hmm", "yeah") don't count as taking the floor.
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

GAP, HORIZON, MIN_SPEECH, MAX_BC = 0.2, 3.0, 1.0, 1.0
BACKCHANNEL = {"yeah", "mm-hmm", "mm", "hmm", "uh-huh", "okay", "ok", "right", "yep", "yes", "oh", "ah", "sure", "mhm", "mm-mm", "alright", "cool", "true", "exactly", "wow"}
NITE = "{http://nite.sourceforge.net/}"
# AMI "Full-corpus-ASR" partition
TEST = ["ES2004", "IS1009", "TS3003", "EN2002"]
DEV = ["ES2011", "IS1008", "TS3004", "IB4001", "IB4002", "IB4003", "IB4004", "IB4010", "IB4011"]


def words(path: Path) -> list[tuple[float, float, str]]:
    out = []
    for w in ET.parse(path).getroot().iter("w"):
        if w.get("punc") == "true" or not w.text or w.get("starttime") is None or w.get("endtime") is None:
            continue
        s, e = float(w.get("starttime")), float(w.get("endtime"))
        if e > s:
            out.append((s, e, w.text.strip()))
    return sorted(out)


def spans(ws, pad=0.15, join=0.6):
    """Where the transcript places this speaker, slightly widened."""
    out = []
    for s, e, _ in ws:
        if out and s - pad - out[-1][1] < join:
            out[-1][1] = max(out[-1][1], e + pad)
        else:
            out.append([max(0.0, s - pad), e + pad])
    return out


def stretches(prob, ws, start=0.0, hop=0.032, on=0.5, off=0.35):
    """Voice-activity probabilities (one per hop) -> [(start, end, words)], split at silences of GAP or longer."""
    raw, talking, t0 = [], False, 0.0
    for i, p in enumerate(prob):
        t = start + i * hop
        if not talking and p >= on:
            talking, t0 = True, t
        elif talking and p < off:
            talking = False
            raw.append([t0, t])
    if talking:
        raw.append([t0, start + len(prob) * hop])
    merged = []
    for s, e in raw:
        if merged and s - merged[-1][1] < GAP:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    return [(s, e, [t for a, b, t in ws if s <= (a + b) / 2 < e]) for s, e in merged if e - s >= 0.1]


def is_backchannel(st) -> bool:
    toks = [re.sub(r"[^a-z\-]", "", t.lower()) for t in st[2]]
    return st[1] - st[0] <= MAX_BC and bool(toks) and all(t in BACKCHANNEL for t in toks)


def meeting_events(speech: dict[str, list]) -> list[dict]:
    """speech maps speaker -> stretches of speech."""
    out = []
    for spk, sts in speech.items():
        others = [(s, e, is_backchannel((s, e, t))) for o, v in speech.items() if o != spk for s, e, t in v]
        for i, (s, e, toks) in enumerate(sts):
            if e - s < MIN_SPEECH:
                continue
            t = e + GAP                                    # the moment a decision can first be made
            if any(a < t and b > e - 0.05 for a, b, _ in others):
                continue                                   # someone else is already talking
            resume = sts[i + 1][0] if i + 1 < len(sts) else float("inf")
            other = min((a for a, b, bc in others if a >= t and not bc), default=float("inf"))
            hold = resume <= e + HORIZON and resume < other
            out.append({"speaker": spk, "start": s, "end": e, "hold": int(hold),
                        "resume_gap": resume - e if hold else None, "lapse": int(not hold and other > e + HORIZON),
                        "text": " ".join(w for w in toks)})
    return out


def people(ann: Path) -> pd.DataFrame:
    rows = []
    for m in ET.parse(ann / "corpusResources" / "meetings.xml").getroot().iter("meeting"):
        name = m.get("observation")
        part = next((p for p, g in (("dev", DEV), ("test", TEST)) if name[:6] in g), "train")
        rows += [(part, name, sp.get("nxt_agent"), sp.get("channel"), sp.get("global_name")) for sp in m.iter("speaker")]
    return pd.DataFrame(rows, columns=["part", "meeting", "speaker", "channel", "person"])
