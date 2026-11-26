#!/usr/bin/env bash
# Overnight matmul sweep (2026-11-25). Run from the repo root under systemd-inhibit.
# Kernels naive/ikj/numpy run once (built with the default bs=64); blocked runs
# at bs=32, 64, 128, rebuilding the extension after each change to the C++ default.
set -u
cd "$(dirname "$0")/../../.."
OUT=benchmarks/results/2026-11-25
REL=results/2026-11-25
HDR=cpp/include/cotorch/matmul.hpp
CORE=2
SIZES=(256 512 1000 1024 2048)
declare -A ITERS=([256]=51 [512]=31 [1000]=21 [1024]=21 [2048]=11)
NAIVE_SKIP_MS=300000   # skip naive@2048 if one warm-up iteration exceeds ~5 min
LOG=$OUT/run_log.txt

source .venv/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

log() { echo "$(date -Is) $*" | tee -a "$LOG"; }

set_bs() {
  sed -i -E "s/(std::size_t block_size = )[0-9]+;/\1$1;/" "$HDR"
  grep -q "block_size = $1;" "$HDR" || { log "ERROR: failed to set bs=$1"; return 1; }
  pip install . --no-deps -q >>"$LOG" 2>&1 || { log "ERROR: build failed for bs=$1"; return 1; }
  local got
  got=$(python -c "import cotorch; print(cotorch._core.DEFAULT_BLOCK_SIZE)")
  [[ "$got" == "$1" ]] || { log "ERROR: built bs=$got, expected $1"; return 1; }
  log "built with DEFAULT_BLOCK_SIZE=$got"
}

restore() {
  log "restoring default block size to 64"
  set_bs 64
  kill "$SAMPLER" 2>/dev/null
}

# Background sampler: core-2 frequency + package temperature every second, on core 0.
TEMP=$(grep -l k10temp /sys/class/hwmon/*/name | head -1 | xargs dirname)/temp1_input
(
  echo "time,cpu${CORE}_mhz,tctl_c"
  while :; do
    f=$(cat /sys/devices/system/cpu/cpu$CORE/cpufreq/scaling_cur_freq)
    t=$(cat "$TEMP")
    echo "$(date +%s.%N),$((f / 1000)),$((t / 1000))"
    sleep 1
  done
) >"$OUT/freq_log.csv" &
SAMPLER=$!
taskset -pc 0 "$SAMPLER" >/dev/null
trap restore EXIT

bench() {  # kernel size
  local k=$1 m=$2 w
  log "warmup $k m=$m"
  taskset -c $CORE python scripts/benchmark.py -n 1 -m "$m" -k "$k" -f "$REL/warmup" \
    || { log "ERROR: warmup $k m=$m failed"; return; }
  w=$(ls -t "$OUT"/warmup/run_*.json | head -1)
  local ms
  ms=$(sed -n 2p "$w" | python -c "import json,sys; print(json.load(sys.stdin)['multiplication'])")
  log "warmup $k m=$m took ${ms} ms"
  if [[ $k == naive && $m == 2048 ]] && (( ${ms%.*} > NAIVE_SKIP_MS )); then
    log "SKIP naive m=2048 (warmup ${ms} ms > ${NAIVE_SKIP_MS} ms)"
    return
  fi
  log "timed $k m=$m n=${ITERS[$m]}"
  taskset -c $CORE python scripts/benchmark.py -n "${ITERS[$m]}" -m "$m" -k "$k" -f "$REL/runs" \
    || log "ERROR: timed $k m=$m failed"
  sleep 10
}

log "sweep start; profile=$(powerprofilesctl get) core=$CORE"
set_bs 64 || exit 1
for m in "${SIZES[@]}"; do
  for k in numpy naive ikj blocked; do bench $k $m; done
done
for bs in 32 128; do
  set_bs $bs || continue
  for m in "${SIZES[@]}"; do bench blocked $m; done
done
log "sweep done"
