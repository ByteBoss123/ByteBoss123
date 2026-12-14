# Last-Mile Network Lab (Amazon Last Mile Routing data, Los Angeles)

Batching, routing, station-network and sequencing analysis on **real Amazon delivery routes**:
the public Amazon Last Mile Routing Research Challenge 2021 training set
(`s3://amazon-last-mile-challenges`, 6,112 routes). The analysis uses its routes, stops, zones,
planned service times, package counts and real stop-to-stop travel times.

**Scope:** 60 randomly sampled high-quality routes from the 6 Los Angeles stations
(DLA3, DLA4, DLA5, DLA7, DLA8, DLA9). That's 8,490 stops and 14,767 packages. The station-network
model uses all Los Angeles routes.

**Cost per package (CPP)** = driver hours (drive time plus planned service time) × labor rate ÷ packages.
The labor rate is the BLS May 2024 median for light truck drivers: $44,140 a year, or $21.22 an hour.
This is **labor only**, with no vehicle, fuel or overhead cost.
**DPH** = delivery stops per driver hour.

## Results

| | Amazon actual | OR-Tools, 1 wave | OR-Tools, 2 waves |
|---|---|---|---|
| Cost per package (labor) | $0.649 | $0.637 | $0.672 |
| Stops per driver hour (DPH) | 18.8 | 19.2 | 18.2 |

**Routing (OR-Tools):** guided local search on Amazon's real travel times cut drive time 5.3% versus
the sequence drivers actually drove, and was shorter on 75% of routes. CPP fell only 1.9%
because planned service time is 65% of driver time. Drivers may also deviate for reasons the
data doesn't capture.

**Batching (dispatch waves):** splitting each route into 2 balanced waves (2 vans, each with at most
55% of stops) finished deliveries 42% sooner, but raised CPP 5.6% over a single van because of the
extra station-to-area drive. That's the trade-off between speed and cost per package.

**Station network (Gurobi MIP) and dark-mode tests:** packages are grouped into 229 H3 hexes
(resolution 6), averaging 17,702 a day. Each hex is assigned to a station to minimize
package-weighted station-to-hex drive time, with each station capped at its **observed peak day**.
- The optimized assignment had 3.9% less station-to-area drive time than Amazon's actual one
  (27.4 vs 28.5 minutes per package).
- **Dark mode (one station switched off, then re-solved):** the other stations absorbed all volume
  within their observed peaks, with zero overflow. Drive time rose from 2.5% (DLA3 off) to 19.9%
  (DLA9 off). The worst case added about $0.016 per package in labor.

**Sequencing as an MDP:** each route's delivery zones (sub-zones like `A-2.2`) form a finite-horizon
MDP. The state is the current zone plus the set of zones already visited, and the cost is mean real
travel time between zones.
- Solved **exactly by dynamic programming (value iteration)** on 50 routes with 4 to 9 zones
  (median 6). That gave 4.5% less zone-level travel time than the drivers' actual zone order.
- **Tabular Q-learning** (3,000 episodes per zone) found the exact optimum on 49 of 50 routes. It
  missed on the one 9-zone route (+16.7%). It doesn't scale beyond about 10 zones as written.

## Limitations
- **Station-to-area drive time is modeled.** The data only has travel times within a route, so
  cross-station times come from a straight-line model fit on 8,490 real station-to-stop times
  (average error 169 s). Treat the network numbers as directional.
- **No traffic or time windows** in the routing objective. Amazon's sequences honor constraints the
  solver doesn't see.
- **CPP covers labor only.**
- **60 routes** from one metro area. Results won't necessarily transfer to other cities.
- **Gurobi** runs on the size-limited pip license (2,000 variables), which is why the hexes are resolution 6.

## Run
`analysis.py` holds all the logic. `lambda_handler.py` runs it in AWS Lambda, reading the public
bucket anonymously. `build_template.py` builds the CloudFormation template.
Requirements: `ortools`, `gurobipy`, `h3`. Results are in `results.json`.
