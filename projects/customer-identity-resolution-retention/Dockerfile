# Batch image for the identity-resolution + retention pipeline.
# Data is downloaded at run time (scripts/get_data.sh), never baked into the image.
FROM public.ecr.aws/docker/library/python:3.13-slim
RUN apt-get update && apt-get install -y --no-install-recommends curl unzip && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN python -m pytest -q tests
CMD ["bash", "run_all.sh"]
