# Last-Mile Order Bundling Simulator

A discrete-event simulation (SimPy) of multi-order bundling policies for on-demand delivery, built on
**real Meituan delivery data**: the public 2025 INFORMS TSL Data-Driven Research Challenge release
(654,343 orders over 8 days, with order, ready, promise, pickup and delivery times, and courier waves).

**Scope:** District 7, the lunch peak (orders placed 10:30 to 13:30 local; 10:00 to 10:30 is warm-up).
This district is close to self-contained: its 202 couriers do 99.5% of their deliveries there.

## How it works

1. **ETL** (`lastmile/etl.py`, polars): delivered, non-prebooked district orders, local time, coordinates in degrees.
2. **Travel-time models** (`lastmile/travel.py`): three leg types fit on real courier legs with robust
   least-absolute-deviation regression (`a + b * distance`). Each leg includes handling time at the stop.
   The models are trained on Oct 17 to 19 and tested on the other 5 days:

   | Leg | Train legs | Fit | Test error vs. constant speed |
   |---|---|---|---|
   | Pickup to next pickup | 6,403 | 48 s + 0.38 s/m | 19% lower |
   | Restaurant to first customer (solo trips) | 1,052 | 221 s + 0.26 s/m | 19% lower |
   | Customer to next customer | 6,449 | 167 s + 0.31 s/m | 30% lower |

3. **Simulator** (`lastmile/sim.py`): orders arrive at their real times and places. Every 30 s a dispatcher
   bundles waiting orders (up to `max_bundle`, accepting an order only if no order in the bundle arrives more
   than `detour_cap` later than on its own), can hold a lone order up to `hold_s` for a partner, and assigns each
   bundle to the courier who can reach the first pickup soonest, including couriers about to finish a trip.
4. **Experiments** (`lastmile/experiments.py`): the reference policy is picked on 3 calibration weekdays
   (Oct 17 to 19, using the real number of couriers), then checked on 3 held-out weekdays (Oct 20, 21, 24).
   For each policy, a search finds the smallest fleet that matches each held-out day's real on-time rate.

## Results (`results/results.json`)

**Couriers needed to match the real on-time rate (about 84%), held-out weekdays:**

| Policy | Couriers (avg of 3 days) | Deliveries per courier-hour | Courier-minutes per order |
|---|---|---|---|
| No bundling | 178 | 3.10 | 19.4 |
| Up to 3 orders, 5-min detour cap | 167 | 3.31 | 18.1 |
| Up to 5 orders, 10-min detour cap | 161 | 3.44 | 17.5 |

Bundling up to 5 orders met the same on-time rate with **about 10% fewer couriers** and **11% more deliveries
per courier-hour** than no bundling.

**Validation (reference policy, real fleet):**

| Held-out day | Real on-time | Simulated |
|---|---|---|
| Oct 20 | 84.4% | 68.4% |
| Oct 21 | 83.8% | 84.4% |
| Oct 24 | 83.9% | 70.8% |

**H3 coverage (resolution 8, real deliveries):** 2 of 29 cells, holding 3.9% of orders, run more than 5 points
below the district's 84.6% on-time rate (78.3%).

**OSRM benchmark** (`osrm/`): the delivery coordinates are shifted by the publisher, so real road routing isn't
possible on this data. Instead, an OSRM engine was built on the real Helsinki OpenStreetMap extract to measure what a
straight-line travel model gets wrong. A straight-line model approved 58% of bundles that broke a 5-minute
detour cap on real roads. See `osrm/README.md`.

## Limitations

- **Validation is mixed.** The simulator matched the real on-time rate within 1 point on one held-out day but ran
  13 to 16 points low on the other two. Treat the policy results as a comparison between policies, not a forecast.
- **The simulator bundles less than real couriers do:** 1.3 to 1.6 orders per trip versus 4.2 in the data.
  Real couriers also add orders mid-route, which this simulator does not do. That likely understates bundling's gains.
- **Fleet search is coarse** (within 4 couriers) and uses 3 policies and 3 days.
- **Courier time** is used as the cost measure. No wages or vehicle costs are applied.
- Hold-time policies are implemented and unit-tested but not part of this run.

## Run

```bash
pip install -r requirements.txt
./download_data.sh          # data is CC BY-NC 4.0 and is not redistributed here
python -m lastmile.experiments data
pytest -q                   # 6 tests
```

## Data and credit

Meituan, *Operational-Level On-Demand Food Delivery Data for the 2025 INFORMS TSL Data-Driven Research Challenge*,
CC BY-NC 4.0, non-commercial use only. This research was supported by data provided by Meituan.
