#!/usr/bin/env bash
# Lock GPU clocks high during inference. DiffusionGemma's denoising loop is bursty/latency-bound,
# so the GPU otherwise sits well below its max boost clock (observed 1875 of 3090 MHz on a 5090 Laptop).
# Locking clocks gives a flat ~+15-17%.
#
#   sudo ./scripts/lock-clocks.sh          # lock to [2700, max] MHz + enable persistence
#   sudo nvidia-smi -rgc                   # RESET when done (do NOT leave a laptop pinned high at idle!)
set -euo pipefail
[[ $EUID -eq 0 ]] || { echo "run with sudo: sudo $0"; exit 1; }
MAXSM="${MAXSM:-$(nvidia-smi --query-gpu=clocks.max.sm --format=csv,noheader,nounits | head -1)}"
MINSM="${MINSM:-2700}"
nvidia-smi -pm 1
nvidia-smi -lgc "${MINSM},${MAXSM}"
echo ">> SM clock locked to [${MINSM}, ${MAXSM}] MHz. Reset later with: sudo nvidia-smi -rgc"
