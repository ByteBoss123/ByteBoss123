import json, sys, time, os
from pathlib import Path
import numpy as np
from .data import load, split, SCHEMA
from .rules import Rules
from .values import norm
from .pipeline import Pipeline
from . import tracing

def marks(c, d):
    ok = d.get("reason") == c["reason"]
    return [ok] + [ok and norm(k2, d["fields"].get(k)) == norm(k2, c["fields"][k]) for k, k2 in SCHEMA[c["reason"]].items()]

def main(which, limit, data, dl, out):
    sp = split(load(data)); test = sp[which][:limit]
    trn = {s for c in sp["train"] for s in c["speakers"]}
    assert not trn & {s for c in test for s in c["speakers"]}
    out = Path(out); out.mkdir(exist_ok=True); f = out / f"{which}_rows.jsonl"
    done = {json.loads(l)["id"] for l in f.read_text().splitlines()} if f.exists() else set()
    print({k: len(v) for k, v in sp.items()}, "done", len(done), flush=True)
    rules = Rules().fit(sp["train"]); p = Pipeline(dl, sp["train"], rules)
    client, _ = tracing.start(out / f"{which}_traces.db")
    end = time.time() + float(os.environ.get("BUDGET", 1e9))
    for c in test:
        if c["id"] in done: continue
        if time.time() > end: break
        t = time.time(); z = p.ask(c["asr"]); t1 = time.time(); g = p.run(c["id"], c["asr"]); client.finish()
        with f.open("a") as h: h.write(json.dumps({"id": c["id"], "gold": {"reason": c["reason"], "fields": c["fields"]}, "speakers": c["speakers"],
            "rules": rules(c["asr"]), "zero": z, "graph": g, "sec_zero": t1 - t, "sec_graph": time.time() - t1}) + "\n")
    print("rows", len(f.read_text().splitlines()), "of", len(test))

if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), *sys.argv[3:6])
