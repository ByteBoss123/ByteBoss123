export PYTHONPATH := src
PY ?= python3

.PHONY: all data comma pipeline vehicle sim cpp parity dbt figures test bench clean
all: data comma pipeline vehicle sim parity dbt figures test

data:
	bash scripts/fetch_data.sh data/raw
comma:
	bash scripts/fetch_comma.sh data/comma2k19
	$(PY) -m ded.comma data/comma2k19
sim:
	$(PY) -m ded.sim --episodes 60 --out outputs
vehicle:
	$(PY) -m ded.vehicle --data data/comma2k19 --out outputs
pipeline:
	$(PY) -m ded.pipeline --raw data/raw --out outputs
cpp:
	mkdir -p cpp/build && cd cpp/build && cmake -DCMAKE_BUILD_TYPE=Release .. >/dev/null && cmake --build . >/dev/null
parity: cpp
	$(PY) -m ded.parity --raw data/raw --bin cpp/build/detector_cli
bench: cpp
	./cpp/build/detector_cli outputs/cpp_in/trip_16.csv --bench 200
dbt:
	cd dbt && dbt build --profiles-dir .
figures:
	$(PY) -m ded.plots
test:
	$(PY) -m pytest -q tests
clean:
	rm -rf outputs cpp/build dbt/target dbt/logs
