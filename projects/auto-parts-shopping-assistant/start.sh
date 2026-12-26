#!/usr/bin/env bash
# "start.sh index" builds the search index and stops; "start.sh" serves the app on port 7860.
set -e
./opensearch/bin/opensearch > opensearch.log 2>&1 & OS=$!
for i in $(seq 90); do curl -fs "localhost:9200/_cluster/health?wait_for_status=yellow&timeout=2s" > /dev/null && break; kill -0 $OS || { tail -40 opensearch.log; exit 1; }; sleep 2; done
if [ "$1" = index ]; then
  python -c "import search; print(search.build(), 'products indexed')"
  curl -fs -XPOST localhost:9200/_flush > /dev/null; kill $OS; wait $OS || true
else
  exec uvicorn app:app --host 0.0.0.0 --port "${PORT:-7860}"
fi
