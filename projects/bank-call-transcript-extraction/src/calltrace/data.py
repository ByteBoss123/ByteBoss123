"""Load Harper Valley calls and split them so no speaker is in two splits."""
import json, random
from pathlib import Path

# Constant-valued fields (branch hours, password destination) are left out: they would inflate accuracy.
SCHEMA = {
    "check balance": {"account balance": "amount", "balance check account type": "account"},
    "get branch hours": {},
    "replace card": {"replacement card type": "card"},
    "pay bill": {"company name": "company", "money amount": "amount", "company address": "address"},
    "order checks": {"home address": "address"},
    "schedule appointment": {"day": "day", "time": "time"},
    "transfer money": {"transfer amount": "amount", "transfer source account": "account",
                       "transfer destination account": "account"},
    "reset password": {"phone": "phone"},
}

def load(root):
    root, out = Path(root), []
    for f in sorted((root / "metadata").glob("*.json")):
        m = json.loads(f.read_text())
        task = m["tasks"][0]
        segs = json.loads((root / "transcript" / f.name).read_text())
        def text(key):
            rows = []
            for s in segs:
                t = s[key].replace("[noise]", "").replace("<unk>", "").strip()
                if t:
                    rows.append(f"{s['speaker_role']}: {t}")
            return "\n".join(rows)
        out.append({"id": f.stem, "asr": text("transcript"), "human": text("human_transcript"),
                    "speakers": (m["agent"]["speaker_id"], m["caller"]["speaker_id"]),
                    "reason": task["task_type"],
                    "fields": {k: str(task[k]) for k in SCHEMA[task["task_type"]]}})
    return out

def split(calls, seed=13):
    spk = sorted({s for c in calls for s in c["speakers"]})
    random.Random(seed).shuffle(spk)
    n = len(spk)
    group = {s: "train" if i < .5 * n else "dev" if .68 * n <= i < .84 * n else "test" for i, s in enumerate(spk)}
    out = {"train": [], "dev": [], "test": []}
    for c in calls:
        g = {group[s] for s in c["speakers"]}
        if len(g) == 1 and c["asr"]:
            out[g.pop()].append(c)       # calls that mix groups are dropped
    return out
