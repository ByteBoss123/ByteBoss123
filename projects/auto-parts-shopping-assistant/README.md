# Auto Parts Shopping Assistant

A conversational assistant for an auto parts catalog. It finds parts, remembers the vehicle and part across turns, turns away off-topic requests, and writes product descriptions that are checked against the listing.

**Stack:** LangGraph, OpenSearch 2.19 (BM25 + vector + hybrid), Qwen2.5-3B-Instruct running locally through llama.cpp, all-MiniLM-L6-v2 embeddings, FastAPI. No paid API.

```
understand -> retrieve -> answer          shopping, with memory and a fitment guard
           -> write_copy <-> check        product copy, revised up to 2 times, then sent to a person
           -> refuse                      not about car or truck parts
```

## Data
Amazon Shopping Queries (ESCI, Reddy et al. 2022): real US shopper queries with human relevance labels. A keyword filter keeps queries that name auto parts or accessories: **651 queries, 11,729 labeled pairs, 9,694 products**. The filter is imperfect; a few unrelated products (for example baby seats) remain. `src/prepare_data.py` checks the source files' SHA-256.

## Results

**Search** (175 test queries, full catalog, hybrid weight chosen on the train split; `outputs/search.json`)

| Retriever | NDCG@10 | Recall@50 (Exact) | Median latency |
|---|---|---|---|
| BM25 | 0.546 | 67.6% | 8.8 ms |
| Vector | 0.464 | 64.8% | 8.2 ms |
| **Hybrid** | **0.564** | **70.8%** | 14.1 ms |

Hybrid minus BM25: NDCG@10 +0.018 (95% CI +0.002 to +0.035), Recall@50 +3.2 points (+1.4 to +5.1). A small, reliable gain. Products nobody labeled count as wrong, so absolute scores are conservative. Latency is single-user on one machine.

**Conversation** (`outputs/followups.json`, `off_topic.json`)
- **Follow-ups:** turn 1 names a part, turn 2 only a brand. Success means all 3 results are that brand and at least one is a human-labeled Exact match. **41/50 (82%)** with memory, **29/50 (58%)** without (exact McNemar p = 0.008), 44/50 if everything is typed at once.
- **Off-topic:** 35/40 real non-automotive queries turned away.

**Fitment guard** (32 queries naming a year and vehicle; `outputs/fitment.json`): the LLM's draft promised fit the listing didn't state in 2 replies; the guard replaced both. The guard and the metric share the same rule, so this shows it fires, not that every fit statement is right.

**Product copy** (30 products not used to design the rules; `outputs/copy.json`): 29 passed the automatic check and 1 was held for a person. Reading those 29 against their listings found **2 with a mistake the check missed** (bulb sizes called vehicle models; "includes instructions" when the listing says it doesn't). In round 1 (50 products, `copy_round1.json`), 3 of 49 merged or misnamed vehicle fitment, which led to the model-year rule.

## What went wrong along the way
- The first version scored 30/50 on follow-ups because the model filed brand names as parts. The cause was found on training queries and fixed by checking names against the catalog's brand list. The test queries were scored once before that fix.
- The first fitment guard missed 3 replies: the model rewrote "04" as "2004" and the vehicle was dropped. The same 32 queries were rerun after the fix, so they are not an untouched test.
- Vehicle matches first outranked the part itself (floor mats for a wiper blade request). Results are now promoted only if the title is for the requested part. Follow-up and fitment tests were rerun on the final code; the headline numbers did not change.

## Limitations
- Follow-up conversations are templated around real queries, not real chats.
- The copy review was done by an AI assistant reading each listing, not by an independent person.
- "Fits" means the listing names the model and year. It is not a fitment database, and trims or engines are not checked.
- Brand names that are also models (the battery brand "Odyssey") can confuse search.
- With no listing for the shopper's vehicle, it still suggests the closest part and asks them to check fit, which may be for a different car.
- No public demo is running yet, and no live shoppers have used it. Replies took roughly 5 to 20 seconds on 2 CPU cores with a build tuned to the machine, and 10 to 47 seconds with the portable build the container uses.
- Replies can misstate the shopper's vehicle: asked for Bosch pads for a Honda Civic, one said "your 2012-2014 Acura TSX", copying the listing. The fitment guard doesn't catch that.

## Run
```bash
pip install -r requirements.txt
# start OpenSearch 2.19 on :9200; put the ESCI parquet files, MiniLM (onnx + tokenizer) and the Qwen GGUF in dl/
python src/prepare_data.py dl/ex.parquet dl/pr.parquet
PYTHONPATH=src python src/eval_search.py     # builds the index and scores search
PYTHONPATH=src python src/eval_agent.py      # conversation, fitment and copy checks
PYTHONPATH=src uvicorn app:app               # POST /chat
pytest -q                                    # 12 tests, no OpenSearch or model needed
```

## Web demo
```bash
docker build -t auto-parts-assistant . && docker run -p 7860:7860 auto-parts-assistant
```
One container holds OpenSearch, the model and a chat page; allow about 6 GB of memory. The same steps were tested on Linux outside Docker; the image itself has not been built yet.

`GET /stats` counts browser sessions, messages, sessions with a follow-up, and thumbs up or down. It stores hashed session ids and never message text. A session is one browser tab, not one person.
