"""Closed-loop load test: C concurrent clients each POST real held-out receipts
back-to-back for a fixed duration (or N requests). Reports throughput, latency
percentiles and status codes.

Usage: python scripts/loadtest.py --url http://<svc>/extract --concurrency 4 --requests 200
"""
import argparse
import asyncio
import json
import os
import random
import time

import httpx

DATA = os.environ.get("SROIE_DIR", "/root/ICDAR-2019-SROIE/data")


async def worker(client, url, payloads, n_left, lat, codes):
    while True:
        if n_left[0] <= 0:
            return
        n_left[0] -= 1
        rid, body = random.choice(payloads)
        t = time.perf_counter()
        try:
            r = await client.post(url, files={"file": (f"{rid}.jpg", body, "image/jpeg")})
            codes[r.status_code] = codes.get(r.status_code, 0) + 1
            if r.status_code == 200:
                lat.append(time.perf_counter() - t)
        except httpx.HTTPError as e:
            codes[type(e).__name__] = codes.get(type(e).__name__, 0) + 1


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--requests", type=int, default=200)
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    random.seed(0)
    ids = json.load(open("split.json"))[a.split]
    payloads = [(i, open(f"{DATA}/img/{i}.jpg", "rb").read()) for i in ids]
    lat, codes, n_left = [], {}, [a.requests]
    async with httpx.AsyncClient(timeout=120) as client:
        t0 = time.perf_counter()
        await asyncio.gather(*[worker(client, a.url, payloads, n_left, lat, codes)
                               for _ in range(a.concurrency)])
        wall = time.perf_counter() - t0
    lat.sort()

    def pct(p):
        return round(lat[min(len(lat) - 1, int(len(lat) * p))], 3) if lat else None

    res = {"concurrency": a.concurrency, "requests": a.requests, "ok": len(lat),
           "status_codes": codes, "wall_s": round(wall, 1),
           "throughput_rps": round(len(lat) / wall, 3),
           "p50_s": pct(0.50), "p95_s": pct(0.95), "p99_s": pct(0.99),
           "success_rate": round(len(lat) / a.requests, 4)}
    print(json.dumps(res))
    if a.out:
        prev = json.load(open(a.out)) if os.path.exists(a.out) else []
        json.dump(prev + [res], open(a.out, "w"), indent=1)


if __name__ == "__main__":
    asyncio.run(main())
