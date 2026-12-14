#!/usr/bin/env bash
# Builds the OSRM (MLD) graph for the real Helsinki OSM extract bundled with pyrosm.
set -euo pipefail
npm install @project-osrm/osrm@26.4.0
pip install pyrosm polars h3 statsmodels requests tbb
python -c "import pyrosm,shutil,os;os.makedirs('data',exist_ok=True);shutil.copy(pyrosm.get_data('helsinki_pbf'),'data/Helsinki.osm.pbf')"
B=node_modules/@project-osrm/osrm; X=$B/lib/binding_napi_v8
cd data && ../$X/osrm-extract -p ../$B/profiles/car.lua Helsinki.osm.pbf && ../$X/osrm-partition Helsinki.osrm && ../$X/osrm-customize Helsinki.osrm
# run: python osrm_routing.py node_modules/@project-osrm/osrm/lib/binding_napi_v8
#      EDGE_BUFFER_M=200 OUT=results_interior.json python osrm_routing.py ...
