# Standard build (CI / any machine with registry access).
# The sandbox this project was built in could not pull base images, so the image that
# actually ran on Kubernetes there was produced by deploy/build_rootfs_image.sh; both
# install the same dependencies and run the same command as the same non-root user.
FROM public.ecr.aws/docker/library/python:3.12-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install -r requirements.txt \
 && pip install --no-deps rapidocr_onnxruntime==1.2.3
COPY docextract ./docextract
RUN useradd -u 10001 -m app && chown -R app /app
USER 10001
EXPOSE 8080
HEALTHCHECK --interval=15s --timeout=3s CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8080/healthz')"
CMD ["python", "-m", "uvicorn", "docextract.service:app", "--host", "0.0.0.0", "--port", "8080"]
