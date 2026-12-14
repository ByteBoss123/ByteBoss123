# OSRM road routing for last-mile bundling (Helsinki)

Add-on to the last-mile bundling simulator. The simulator's delivery data has shifted
coordinates, so it can't be road-routed. This module tests on a real road network how much
a straight-line travel-time model gets wrong, and whether that changes bundle decisions.

**Data:** the real OpenStreetMap extract of central Helsinki bundled with `pyrosm`
(about 1.0 x 1.7 km). Pickups: the 16 real grocery/convenience stores in it. Drops: 1,435
real addressed buildings. **Demand is not real orders:** addresses are sampled uniformly.

**Method:** OSRM (v26.4, MLD, car profile) table service for store-to-address drive times.
Straight-line baseline: OLS of OSRM seconds on haversine metres, fit on 75% of addresses
and tested on the unseen 25%. Bundles: 3,000 random store + 2-address pairs, scored against
the simulator's 5-minute detour cap, using OSRM vs straight-line detour times.

## Results (`results.json`; interior-only check in `results_interior.json`)

| | All points | Points 200 m+ from map edge |
|---|---|---|
| Store-address pairs | 13,540 | 4,000 |
| Road/straight-line distance, median (p90) | 2.0x (3.7x) | 2.7x (5.0x) |
| Straight-line model R², test MAE | 0.21, 64 s | 0.17, 73 s |
| Test trips off by more than 60 s | 42% | 45% |
| Bundles passing 5-min cap, OSRM | 32% | 45% |
| Bundles passing 5-min cap, straight-line | 89% | 87% |
| Bundles straight-line approves but OSRM rejects | 58% | 46% |
| H3 res-9 hex MAE, best to worst | 39 to 116 s | 37 to 116 s |

**Takeaway:** in a dense one-way street grid, a straight-line model approves roughly half
of bundles that actually break a 5-minute detour cap on real roads.

## Limitations
- Tiny extract: dense central Helsinki only; results won't transfer to suburbs.
- OSRM car profile has no traffic; times are free-flow.
- Uniform address sampling, not real order demand.
- Not linked to the simulator's orders (that dataset's coordinates are shifted).
