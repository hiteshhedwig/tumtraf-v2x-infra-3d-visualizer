#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

python tools/run_caliblab_live_server.py \
  --config configs/datasets/tumtraf_v2x_train_live.json \
  --host 127.0.0.1 \
  --port 8081
