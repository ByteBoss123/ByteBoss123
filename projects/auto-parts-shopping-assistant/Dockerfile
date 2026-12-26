# Self-contained demo: OpenSearch, the local model and the web page in one container (needs about 6 GB of memory).
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends build-essential cmake curl && rm -rf /var/lib/apt/lists/* && useradd -m -u 1000 user
USER user
WORKDIR /home/user/app
ENV PATH=/home/user/.local/bin:$PATH PYTHONPATH=src OPENSEARCH_JAVA_OPTS="-Xms1g -Xmx1g" CMAKE_ARGS="-DGGML_NATIVE=OFF"
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt
RUN mkdir -p dl/minilm data outputs && H=https://huggingface.co \
 && curl -fsSL -o dl/qwen3b.gguf $H/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/main/qwen2.5-3b-instruct-q4_k_m.gguf \
 && curl -fsSL -o dl/minilm/model.onnx $H/sentence-transformers/all-MiniLM-L6-v2/resolve/main/onnx/model.onnx \
 && curl -fsSL -o dl/minilm/tokenizer.json $H/sentence-transformers/all-MiniLM-L6-v2/resolve/main/tokenizer.json
RUN curl -fsSL https://artifacts.opensearch.org/releases/bundle/opensearch/2.19.1/opensearch-2.19.1-linux-x64.tar.gz | tar xz && mv opensearch-2.19.1 opensearch \
 && (cd opensearch/plugins && ls | grep -vxE "opensearch-(knn|neural-search|ml|job-scheduler)" | xargs rm -rf) \
 && printf 'discovery.type: single-node\nnetwork.host: 127.0.0.1\n' >> opensearch/config/opensearch.yml
COPY --chown=user . .
# Build the catalog and the search index into the image, so a restart is quick.
RUN E=https://media.githubusercontent.com/media/amazon-science/esci-data/main/shopping_queries_dataset \
 && curl -fsSL -o dl/ex.parquet $E/shopping_queries_dataset_examples.parquet && curl -fsSL -o dl/pr.parquet $E/shopping_queries_dataset_products.parquet \
 && python src/prepare_data.py dl/ex.parquet dl/pr.parquet && rm dl/*.parquet && bash start.sh index
EXPOSE 7860
CMD ["bash", "start.sh"]
