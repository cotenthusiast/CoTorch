#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/.."
source .venv/bin/activate

sizes=(4 8 12 16 32 48 63 64 65 128 192 255 256 257 294 295 296 512 768 1023 1024 1025 1181 1182 1183 1280 1536 1792 2048)

for size in "${sizes[@]}"; do
	OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 taskset -c 2 python scripts/benchmark.py -n 13 -m "$size" -k numpy -f c1_final/numpy
done
