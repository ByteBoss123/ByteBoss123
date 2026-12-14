"""OSRM road-network routing for last-mile delivery, on the real Helsinki OSM extract.

Pickups are the real grocery/convenience stores in the map; drop points are the real
addressed buildings in the map. Demand is NOT real orders: addresses are sampled uniformly.

Questions:
1. How far off is a straight-line (haversine) travel-time model vs OSRM road times?
2. Does that error change which bundles pass a 5-minute detour cap?
"""
import json, math, random, subprocess, time, sys
import numpy as np, polars as pl, requests, h3
import statsmodels.api as sm
from pyrosm import OSM

random.seed(7); np.random.seed(7)
OSRM_BIN = sys.argv[1]
PORT = 5055

o = OSM("data/Helsinki.osm.pbf")
stores = o.get_pois(custom_filter={"shop": ["supermarket", "convenience", "grocery"]})
addr = o.get_data_by_custom_criteria(custom_filter={"addr:housenumber": True},
                                     filter_type="keep", keep_nodes=True, keep_ways=True)
def pts(gdf):
    c = gdf.geometry.to_crs(3067).centroid.to_crs(4326)
    return np.c_[c.y.values, c.x.values]  # lat, lon
S, A = pts(stores), pts(addr)
A = np.unique(np.round(A, 6), axis=0)
import os
BUF = float(os.environ.get("EDGE_BUFFER_M", "0"))
if BUF:
    bb = o.get_network("driving").total_bounds  # lon0, lat0, lon1, lat1
    dlat, dlon = BUF / 111000, BUF / (111000 * math.cos(math.radians(60.17)))
    inside = lambda P: (P[:, 0] > bb[1] + dlat) & (P[:, 0] < bb[3] - dlat) & (P[:, 1] > bb[0] + dlon) & (P[:, 1] < bb[2] - dlon)
    S, A = S[inside(S)], A[inside(A)]
print(f"stores={len(S)} addresses={len(A)}")

srv = subprocess.Popen([f"{OSRM_BIN}/osrm-routed", "--algorithm", "mld", "-p", str(PORT),
                        "--max-table-size", "10000", "data/Helsinki.osrm"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
time.sleep(2)
URL = f"http://127.0.0.1:{PORT}"

def table(src, dst):
    coords = np.vstack([src, dst])
    s = ";".join(f"{lon:.6f},{lat:.6f}" for lat, lon in coords)
    q = {"sources": ";".join(map(str, range(len(src)))),
         "destinations": ";".join(map(str, range(len(src), len(coords)))),
         "annotations": "duration,distance"}
    r = requests.get(f"{URL}/table/v1/driving/{s}", params=q, timeout=120).json()
    assert r["code"] == "Ok", r
    return np.array(r["durations"], float), np.array(r["distances"], float)

def hav(a, b):
    la1, lo1, la2, lo2 = map(np.radians, (a[..., 0], a[..., 1], b[..., 0], b[..., 1]))
    h = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 2 * 6371000 * np.arcsin(np.sqrt(h))

try:
    # ---- 1. store -> address matrix
    dur, dist = table(S, A)
    rows = []
    for i in range(len(S)):
        d = hav(np.repeat(S[i:i+1], len(A), 0), A)
        for j in range(len(A)):
            if np.isfinite(dur[i, j]) and d[j] > 50:
                rows.append((i, j, d[j], dist[i, j], dur[i, j]))
    df = pl.DataFrame(rows, schema=["s", "a", "hav_m", "road_m", "osrm_s"], orient="row")
    df = df.with_columns((pl.col("road_m") / pl.col("hav_m")).alias("circuity"))
    # train/test split by address so test addresses are unseen
    test_a = set(random.sample(range(len(A)), len(A) // 4))
    df = df.with_columns(pl.col("a").is_in(list(test_a)).alias("test"))
    tr, te = df.filter(~pl.col("test")), df.filter(pl.col("test"))
    X = sm.add_constant(tr["hav_m"].to_numpy()); m = sm.OLS(tr["osrm_s"].to_numpy(), X).fit()
    pred = m.params[0] + m.params[1] * te["hav_m"].to_numpy()
    err = pred - te["osrm_s"].to_numpy()
    res = {
        "pairs": df.height, "test_pairs": te.height,
        "circuity_median": float(df["circuity"].median()),
        "circuity_p90": float(df["circuity"].quantile(0.9)),
        "straightline_model": {"intercept_s": float(m.params[0]), "s_per_m": float(m.params[1]),
                               "r2_train": float(m.rsquared)},
        "test_MAE_s": float(np.abs(err).mean()),
        "test_MAPE_pct": float(np.mean(np.abs(err) / te["osrm_s"].to_numpy()) * 100),
        "test_share_off_by_over_60s": float(np.mean(np.abs(err) > 60)),
    }

    # ---- 2. bundle detour decisions under a 5-minute cap
    CAP = 300.0
    agree = fp = fn = 0; recs = []
    for _ in range(3000):
        i = random.randrange(len(S)); j, k = random.sample(list(test_a), 2)
        pts3 = np.vstack([S[i], A[j], A[k]])
        d3, _ = table(pts3, pts3)
        # detour for order k = extra time vs delivering k directly from the store
        osrm_detour = (d3[0, 1] + d3[1, 2]) - d3[0, 2]
        h = lambda a, b: m.params[0] + m.params[1] * hav(a, b)
        sl_detour = (h(S[i], A[j]) + h(A[j], A[k])) - h(S[i], A[k])
        o_ok, s_ok = osrm_detour <= CAP, sl_detour <= CAP
        agree += o_ok == s_ok; fp += s_ok and not o_ok; fn += o_ok and not s_ok
        recs.append((float(osrm_detour), float(sl_detour)))
    n = len(recs)
    res["bundles_tested"] = n
    res["bundle_accept_rate_osrm"] = float(np.mean([r[0] <= CAP for r in recs]))
    res["bundle_accept_rate_straightline"] = float(np.mean([r[1] <= CAP for r in recs]))
    res["decision_agreement"] = agree / n
    res["straightline_accepts_osrm_rejects"] = fp / n
    res["straightline_rejects_osrm_accepts"] = fn / n

    # ---- 3. H3 res-9 hexes where straight-line error is worst
    te2 = te.with_columns(pl.Series("abs_err", np.abs(err)),
                          pl.Series("hex", [h3.latlng_to_cell(A[a][0], A[a][1], 9) for a in te["a"]]))
    hx = te2.group_by("hex").agg(pl.col("abs_err").mean(), pl.len()).filter(pl.col("len") >= 30)
    res["h3_hexes"] = hx.height
    res["h3_worst_hex_MAE_s"] = float(hx["abs_err"].max())
    res["h3_best_hex_MAE_s"] = float(hx["abs_err"].min())
    json.dump(res, open(os.environ.get("OUT", "results.json"), "w"), indent=2)
    print(json.dumps(res, indent=2))
finally:
    srv.terminate()
