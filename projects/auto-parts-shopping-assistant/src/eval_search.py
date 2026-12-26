"""Full-catalog search quality on real shopper queries with human labels. The hybrid weight is picked on the
train split, then frozen. Unjudged products count as not relevant, so absolute scores are conservative."""
import json, time
import numpy as np, pandas as pd
from search import build, search, embed
GAIN = {"E": 1.0, "S": 0.1, "C": 0.01, "I": 0.0}
def ndcg(ids, g, k=10):
    d = 1 / np.log2(np.arange(2, k + 2)); got = np.array([g.get(i, 0) for i in ids[:k]] + [0] * (k - len(ids[:k])))
    best = np.sort(list(g.values()))[::-1][:k]; ideal = (best * d[:len(best)]).sum()
    return (got * d).sum() / ideal if ideal else np.nan
def run(j, **kw):
    q = j.drop_duplicates("query_id"); V = embed(q["query"].tolist()); G = {i: d for i, d in j.groupby("query_id")}; out = []; lat = []
    for (qid, text), v in zip(q[["query_id", "query"]].itertuples(index=False), V):
        t = time.perf_counter(); ids = [h["id"] for h in search(text, k=50, vec=v, **kw)]; lat.append((time.perf_counter() - t) * 1e3)
        g = dict(zip(G[qid].product_id, G[qid].esci_label.map(GAIN))); E = {i for i, x in g.items() if x == 1}
        out.append((qid, ndcg(ids, g), len(E & set(ids)) / len(E) if E else np.nan))
    return pd.DataFrame(out, columns=["query_id", "ndcg10", "recall50"]).set_index("query_id"), lat
if __name__ == "__main__":
    t = time.time(); n = build(); print(n, "indexed", round(time.time() - t, 1), "s")
    j = pd.read_parquet("data/judgments.parquet"); tr, te = j[j.split == "train"], j[j.split == "test"]
    grid = {w: run(tr, mode="hybrid", w=w)[0].ndcg10.mean() for w in range(1, 10)}; w = max(grid, key=grid.get)
    res = {m: run(te, mode=m, w=w) for m in ("bm25", "vector", "hybrid")}
    out = dict(products=n, test_queries=int(te.query_id.nunique()), bm25_weight=w / 10, train_grid={str(k / 10): round(v, 4) for k, v in grid.items()})
    for m, (d, l) in res.items(): out[m] = dict(ndcg10=round(d.ndcg10.mean(), 4), recall50=round(d.recall50.mean(), 4), p50_ms=round(np.median(l), 1), p95_ms=round(np.percentile(l, 95), 1))
    rng = np.random.default_rng(0)
    for met in ("ndcg10", "recall50"):
        diff = (res["hybrid"][0][met] - res["bm25"][0][met]).dropna().values
        b = [rng.choice(diff, len(diff)).mean() for _ in range(5000)]
        out[f"hybrid_minus_bm25_{met}"] = [round(x, 4) for x in (diff.mean(), *np.percentile(b, [2.5, 97.5]))]
    json.dump(out, open("outputs/search.json", "w"), indent=1); print(json.dumps(out, indent=1))
