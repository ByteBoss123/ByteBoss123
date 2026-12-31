import json, sys
import numpy as np
from .evaluate import marks
def report(path):
    R = [json.loads(l) for l in open(path)]
    G = [r["gold"] for r in R]; sysm = {"rules": [r["rules"] for r in R], "zero_shot": [r["zero"] for r in R],
        "three_examples": [r["graph"]["first"] for r in R], "graph_final": [r["graph"]["draft"] for r in R]}
    out = {"calls": len(R)}; M = {}
    for n, D in sysm.items():
        M[n] = [marks(g, d) for g, d in zip(G, D)]; fl = [x for m in M[n] for x in m[1:]]
        out[n] = {"reason_acc": np.mean([m[0] for m in M[n]]), "field_acc": np.mean(fl), "fields": len(fl), "call_all_correct": np.mean([all(m) for m in M[n]])}
    acc = np.array([r["graph"]["route"] == "accept" for r in R]); allok = np.array([all(m) for m in M["graph_final"]])
    out["accepted_share"] = acc.mean(); out["accepted_all_correct"] = allok[acc].mean(); out["reviewed_all_correct"] = allok[~acc].mean() if (~acc).any() else None
    out["wrong_calls_caught"] = f"{(~allok & ~acc).sum()} of {(~allok).sum()}"
    out["accepted"] = f"{(allok & acc).sum()} of {acc.sum()}"
    rng = np.random.default_rng(0); n = len(R); a = lambda s, i: (lambda q: sum(map(sum, q)) / sum(map(len, q)))([M[s][j][1:] for j in i])
    for b in ("zero_shot", "rules"):
        d = [a("graph_final", i) - a(b, i) for i in (rng.integers(0, n, n) for _ in range(2000))]
        out[f"field_gain_vs_{b}_ci95"] = np.percentile(d, [2.5, 97.5]).tolist()
    out["median_sec_graph"] = np.median([r["sec_graph"] for r in R]); out["repaired"] = int(sum(r["graph"]["tries"] > 1 for r in R))
    return out
if __name__ == "__main__": print(json.dumps(report(sys.argv[1]), indent=1, default=float))
