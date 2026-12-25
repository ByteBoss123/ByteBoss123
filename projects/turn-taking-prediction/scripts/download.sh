#!/usr/bin/env bash
# AMI Meeting Corpus (CC BY 4.0): manual annotations, and mixed close-talk audio from a Hugging Face copy. About 10 GB.
set -euo pipefail
cd "$(dirname "$0")/.."; mkdir -p data/ann data/pq
curl -fsSL -o data/ann.zip https://groups.inf.ed.ac.uk/ami/AMICorpusAnnotations/ami_public_manual_1.6.2.zip
unzip -q -o data/ann.zip -d data/ann
B=https://huggingface.co/datasets/diarizers-community/ami/resolve/main/ihm
for f in test-0000{0,1,2}-of-00003 validation-0000{0,1,2}-of-00003 train-000{00..18}-of-00019; do
  [ -f "data/pq/$f.parquet" ] || curl -fsSL --retry 3 -o "data/pq/$f.parquet" "$B/$f.parquet"; done
curl -fsSL -o data/smart-turn-v3.2-gpu.onnx https://huggingface.co/pipecat-ai/smart-turn-v3/resolve/main/smart-turn-v3.2-gpu.onnx
