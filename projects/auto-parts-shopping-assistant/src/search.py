"""OpenSearch index and three retrievers: BM25, vector (HNSW cosine) and native hybrid."""
import os, re
import numpy as np, onnxruntime as ort, pandas as pd
from tokenizers import Tokenizer
from opensearchpy import OpenSearch, helpers
INDEX, PIPE = "auto_parts", "hybrid_{:02d}"
MODEL_DIR = os.environ.get("MINILM_DIR", "dl/minilm")
client = OpenSearch(os.environ.get("OPENSEARCH_URL", "http://localhost:9200"), timeout=60)
FIELDS = ["title^3", "brand^2", "bullets", "description^0.5"]

class Embedder:
    def __init__(self):
        self.tok = Tokenizer.from_file(f"{MODEL_DIR}/tokenizer.json"); self.tok.enable_truncation(128); self.tok.enable_padding()
        self.sess = ort.InferenceSession(f"{MODEL_DIR}/model.onnx", providers=["CPUExecutionProvider"])
    def __call__(self, texts, bs=64):
        out = []
        for i in range(0, len(texts), bs):
            e = self.tok.encode_batch(list(texts[i:i + bs]))
            ids = np.array([x.ids for x in e]); m = np.array([x.attention_mask for x in e])
            h = self.sess.run(None, {"input_ids": ids, "attention_mask": m, "token_type_ids": np.zeros_like(ids)})[0]
            v = (h * m[..., None]).sum(1) / m.sum(1, keepdims=True)
            out.append(v / np.linalg.norm(v, axis=1, keepdims=True))
        return np.vstack(out)

_emb = None
def embed(texts):
    global _emb
    _emb = _emb or Embedder()
    return _emb(texts)

def build(catalog="data/catalog.parquet"):
    c = pd.read_parquet(catalog)
    client.indices.delete(index=INDEX, ignore=[404])
    client.indices.create(index=INDEX, body={"settings": {"index.knn": True, "number_of_shards": 1, "number_of_replicas": 0,
        "analysis": {"analyzer": {"default": {"type": "english"}}, "normalizer": {"lowercase": {"type": "custom", "filter": ["lowercase"]}}}},
        "mappings": {"properties": {"title": {"type": "text"}, "brand": {"type": "text", "fields": {"raw": {"type": "keyword", "normalizer": "lowercase"}}},
            "bullets": {"type": "text"}, "description": {"type": "text"},
            "vec": {"type": "knn_vector", "dimension": 384, "method": {"name": "hnsw", "engine": "lucene", "space_type": "cosinesimil"}}}}})
    v = embed((c.product_title + ". " + c.product_bullet_point.str[:300]).tolist())
    helpers.bulk(client, ({"_index": INDEX, "_id": r.product_id, "title": r.product_title, "brand": r.product_brand, "bullets": r.product_bullet_point,
        "description": re.sub("<[^>]+>", " ", r.product_description), "vec": v[i].tolist()} for i, r in enumerate(c.itertuples())), chunk_size=500, refresh=True)
    for w in range(1, 10):
        client.transport.perform_request("PUT", f"/_search/pipeline/{PIPE.format(w)}", body={"phase_results_processors": [{"normalization-processor": {
            "normalization": {"technique": "min_max"}, "combination": {"technique": "arithmetic_mean", "parameters": {"weights": [w / 10, 1 - w / 10]}}}}]})
    return len(c)

def _filter(brand): return [{"term": {"brand.raw": brand.lower()}}] if brand else []
def search(query, k=10, mode="hybrid", w=5, brand=None, vec=None):
    """w is the BM25 weight in tenths for hybrid mode."""
    lex = {"bool": {"must": {"multi_match": {"query": query, "fields": FIELDS}}, "filter": _filter(brand)}}
    params = {}
    if mode != "bm25":
        vec = embed([query])[0] if vec is None else vec
        knn = {"vector": vec.tolist(), "k": max(100, k)}
        if brand: knn["filter"] = {"bool": {"filter": _filter(brand)}}
        knn = {"knn": {"vec": knn}}
    if mode == "bm25": q = lex
    elif mode == "vector": q = knn
    else: q, params = {"hybrid": {"queries": [lex, knn]}}, {"search_pipeline": PIPE.format(w)}
    r = client.search(index=INDEX, body={"size": k, "query": q, "_source": ["title", "brand", "bullets", "description"]}, params=params)
    return [dict(id=h["_id"], score=h["_score"], **h["_source"]) for h in r["hits"]["hits"]]

_brands = None
def known_brands():
    """Brand names in the catalog, minus car makes (those describe the vehicle) and very short names."""
    global _brands
    if _brands is None:
        from checks import MAKES
        r = client.search(index=INDEX, body={"size": 0, "aggs": {"b": {"terms": {"field": "brand.raw", "size": 10000}}}})
        _brands = [x["key"] for x in r["aggregations"]["b"]["buckets"] if len(x["key"]) > 2 and x["key"] not in MAKES]
    return _brands
