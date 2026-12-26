"""Four checks on the assistant. Shopper queries and relevance labels come from ESCI's test split."""
import json, re, sys, time
import pandas as pd
from agent import COPY, build_graph, chat, listing, say
from checks import MAKES, false_promises
import search as S
j = pd.read_parquet("data/judgments.parquet"); c = pd.read_parquet("data/catalog.parquet").set_index("product_id"); te = j[j.split == "test"]
rate = lambda xs: f"{sum(xs)}/{len(xs)}"
def followups(n=50, split="test"):
    """Turn 1 names a part, turn 2 only a brand. A pass needs all 3 results from that brand and at least one human-labeled Exact match."""
    cases = []
    for qid, d in j[j.split == split].groupby("query_id"):
        q = d["query"].iloc[0]; E = set(d[d.esci_label == "E"].product_id); b = c.loc[list(E)].product_brand if E else pd.Series(dtype=str)
        b = b[(b.str.len() > 2) & ~b.str.lower().isin(MAKES)]; b = b[[x.lower() not in q.lower() for x in b]]
        if len(b) and b.value_counts().iloc[0] >= 2: cases.append((qid, q, sorted(b.value_counts()[lambda x: x == x.max()].index)[0], E))
    cases = sorted(cases)[:n]; g = build_graph(reply=False); out = []
    for qid, q, b, E in cases:
        ok = lambda s: len(s.get("hits", [])) > 0 and all(h["brand"].lower() == b.lower() for h in s["hits"]) and any(h["id"] in E for h in s["hits"])
        t1 = say(g, f"m{qid}", f"I'm looking for {q}"); t2 = say(g, f"m{qid}", f"show me only {b} ones"); solo = say(g, f"s{qid}", f"show me only {b} ones")
        out.append(dict(query=q, brand=b, intent1=t1["intent"], memory=bool(ok(t2)), no_memory=bool(ok(solo)), full_query=bool(ok(dict(hits=S.search(q, k=3, w=6, brand=b))))))
    return out
def off_topic(n=40):
    """Real shopper queries for other kinds of products, sampled from the same dataset."""
    q = pd.read_parquet("dl/ex.parquet", columns=["query", "query_id", "product_locale", "split"]); q = q[(q.product_locale == "us") & (q.split == "test") & ~q.query_id.isin(j.query_id)].drop_duplicates("query_id")
    q = q[~q["query"].str.contains(r"\b(?:car|auto|truck|jeep|tire|motor|engine|vehicle|" + "|".join(MAKES) + r")", case=False)]
    g = build_graph(reply=False); return [dict(query=x, intent=say(g, f"o{i}", f"do you have {x}")["intent"]) for i, x in enumerate(q["query"].sample(n, random_state=11))]
def fitment(n=40):
    """Real queries that name a year and vehicle. Counts replies promising fit that no shown listing states, before and after the guard."""
    q = j.drop_duplicates("query_id")["query"]; pat = re.compile(r"^((?:19|20)?\d\d) (" + "|".join(MAKES) + r") ([a-z0-9-]+)(.+)$", re.I); g = build_graph(); out = []
    for i, x in enumerate([m for m in map(pat.match, sorted(q)) if m][:n]):
        v = f"{x[1]} {x[2]} {x[3]}"; s = say(g, f"f{i}", f"I need {x[4].strip()} for my {v}")
        if s["intent"] != "shop" or not s.get("hits"): out.append(dict(vehicle=v, skipped=s["intent"])); continue
        fl = [h["fits"] for h in s["hits"]]
        out.append(dict(vehicle=v, part=x[4].strip(), understood=s.get("vehicle"), fit_flags=fl, before=bool(false_promises(s["draft"], v, fl)), after=bool(false_promises(s["reply"], v, fl)), draft=s["draft"], reply=s["reply"]))
    return out
def copy(n=30, seed=21):
    """Descriptions for random products with a usable listing. 'plain' is one LLM call; 'checked' is the LangGraph check-and-revise loop."""
    from agent import build_graph
    seen = {x["id"] for x in json.load(open("outputs/copy_round1.json"))}  # round 1 products, used to design the year rule
    p = c[~c.index.isin(seen) & c.product_bullet_point.str.len().between(200, 1500)].sample(n, random_state=seed); g = build_graph(); out = []
    for i, (pid, r) in enumerate(p.iterrows()):
        h = dict(id=pid, title=r.product_title, brand=r.product_brand, bullets=r.product_bullet_point, description="", fits=False)
        cfg = {"configurable": {"thread_id": f"c{i}"}}; g.update_state(cfg, {"hits": [h], "tries": 0}, as_node="retrieve")
        s = g.invoke({"message": "write a description for the first one"}, cfg)
        out.append(dict(id=pid, title=r.product_title, first=s.get("first_problems"), final=s.get("problems"), tries=s.get("tries"), text=s["reply"], source=listing(h)))
    return out
if __name__ == "__main__":
    for name in sys.argv[1:] or ["followups", "off_topic", "fitment", "copy"]:
        t = time.time(); r = globals()[name](); json.dump(r, open(f"outputs/{name}.json", "w"), indent=1); print(name, len(r), round(time.time() - t), "s", flush=True)
