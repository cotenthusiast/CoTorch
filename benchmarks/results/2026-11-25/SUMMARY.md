# Matmul benchmark — 2026-11-25

Machine: AMD Ryzen AI 7 350 w/ Radeon 860M (amd-pstate-epp, active), AC power.
Settings at start: power profile `performance`, governor `performance`, EPP `performance`, boost on.
All apps except the terminal closed; Caffeine + a block-mode systemd sleep/idle/lid inhibitor held.

Method
- Every invocation pinned with `taskset -c 2` (SMT sibling: CPU 10, left idle); `OPENBLAS_NUM_THREADS=OMP_NUM_THREADS=MKL_NUM_THREADS=1`.
- Per kernel and size: one separate warm-up invocation (`-n 1`, files in `warmup/`), then the timed invocation (`runs/`).
  Iterations: 51 / 31 / 21 / 21 / 11 for m = 256 / 512 / 1000 / 1024 / 2048. 10 s pause between timed runs.
- GFLOP/s = 2m³ / median `multiplication` time. Python→C++ list conversion is not timed.
- Blocked block-size sweep: `KernelOptions::block_size` default set to 64, 32, 128 in `cpp/include/cotorch/matmul.hpp`,
  rebuilt (`pip install . --no-deps`) and verified via `cotorch._core.DEFAULT_BLOCK_SIZE` each time; restored to 64 at the end.
  naive / ikj / numpy ran once, in the bs=64 build. Each run file's metadata records `kernel_options` and CPU state.
- naive at 2048 was not skipped: warm-up took 14.8 s (< 5 min threshold).
- Files: `runs/` + `warmup/` (raw JSON, per-iteration `freq_before_mhz`/`freq_after_mhz`), `freq_log.csv`
  (1 s sampler of core-2 `scaling_cur_freq` and k10temp Tctl, pinned to core 0), `run_log.txt`, `stdout.txt`,
  `run_all.sh` (driver), `summarize.py` (generates the tables below).

Observations
- blocked is slightly *slower* than ikj at bs=32/64 and only matches it at bs=128 (2.47 vs ~2.5 GFLOP/s); larger blocks help monotonically here.
- naive degrades at 2048 (1.22 GFLOP/s, and the only C++ run with >1.01 time spread: 1.07).
- NumPy (single-threaded BLAS) is ~24x faster than the best CoTorch kernel.

Throttling caveat: the logged core-2 frequency was flat at ~1975 MHz in every run (and the sampler), even though boost
was on and max is 5091 MHz. `scaling_cur_freq` under amd-pstate-epp evidently doesn't reflect the effective/boost clock,
so the frequency logs can't reveal boost-level throttling. Independent evidence: timing spread (max/min) is ≤1.02 for
all C++ runs except naive@2048, Tctl peaked at 49 °C, and the sampler's 623 MHz minimum falls in idle gaps (rebuilds/pauses).

## Median GFLOP/s (2n³ / median multiplication time)

| kernel | bs | 256 | 512 | 1000 | 1024 | 2048 |
|---|---|---:|---:|---:|---:|---:|
| naive | - | 1.48 | 1.37 | 1.34 | 1.34 | 1.22 |
| ikj | - | 2.45 | 2.48 | 2.51 | 2.51 | 2.52 |
| blocked | 32 | 2.30 | 2.29 | 2.29 | 2.26 | 2.26 |
| blocked | 64 | 2.41 | 2.38 | 2.40 | 2.36 | 2.36 |
| blocked | 128 | 2.47 | 2.47 | 2.46 | 2.47 | 2.47 |
| numpy | - | 56.34 | 60.42 | 60.69 | 59.23 | 60.33 |

## Per-run detail

| kernel | bs | n | iters | median ms | GFLOP/s | max/min time | median MHz | min MHz | flag |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| naive | - | 256 | 51 | 22.64 | 1.48 | 1.01 | 1975 | 1974 |  |
| naive | - | 512 | 31 | 196.33 | 1.37 | 1.01 | 1980 | 1976 |  |
| naive | - | 1000 | 21 | 1494.61 | 1.34 | 1.01 | 1978 | 1976 |  |
| naive | - | 1024 | 21 | 1603.99 | 1.34 | 1.01 | 1977 | 1972 |  |
| naive | - | 2048 | 11 | 14094.35 | 1.22 | 1.07 | 1977 | 1975 |  |
| ikj | - | 256 | 51 | 13.72 | 2.45 | 1.01 | 1976 | 1974 |  |
| ikj | - | 512 | 31 | 108.18 | 2.48 | 1.02 | 1979 | 1977 |  |
| ikj | - | 1000 | 21 | 796.08 | 2.51 | 1.01 | 1977 | 1975 |  |
| ikj | - | 1024 | 21 | 854.86 | 2.51 | 1.01 | 1976 | 1975 |  |
| ikj | - | 2048 | 11 | 6809.26 | 2.52 | 1.01 | 1977 | 1975 |  |
| blocked | 32 | 256 | 51 | 14.57 | 2.30 | 1.02 | 1975 | 1972 |  |
| blocked | 32 | 512 | 31 | 117.03 | 2.29 | 1.01 | 1977 | 1975 |  |
| blocked | 32 | 1000 | 21 | 874.78 | 2.29 | 1.01 | 1977 | 1974 |  |
| blocked | 32 | 1024 | 21 | 948.89 | 2.26 | 1.00 | 1976 | 1975 |  |
| blocked | 32 | 2048 | 11 | 7588.95 | 2.26 | 1.00 | 1977 | 1973 |  |
| blocked | 64 | 256 | 51 | 13.90 | 2.41 | 1.01 | 1976 | 1974 |  |
| blocked | 64 | 512 | 31 | 112.77 | 2.38 | 1.00 | 1980 | 1976 |  |
| blocked | 64 | 1000 | 21 | 834.64 | 2.40 | 1.00 | 1976 | 1974 |  |
| blocked | 64 | 1024 | 21 | 910.79 | 2.36 | 1.00 | 1977 | 1975 |  |
| blocked | 64 | 2048 | 11 | 7282.92 | 2.36 | 1.00 | 1977 | 1975 |  |
| blocked | 128 | 256 | 51 | 13.57 | 2.47 | 1.01 | 1976 | 1973 |  |
| blocked | 128 | 512 | 31 | 108.75 | 2.47 | 1.00 | 1977 | 1974 |  |
| blocked | 128 | 1000 | 21 | 811.82 | 2.46 | 1.00 | 1977 | 1974 |  |
| blocked | 128 | 1024 | 21 | 869.78 | 2.47 | 1.00 | 1978 | 1976 |  |
| blocked | 128 | 2048 | 11 | 6959.96 | 2.47 | 1.00 | 1976 | 1975 |  |
| numpy | - | 256 | 51 | 0.60 | 56.34 | 1.15 | 1976 | 1974 |  |
| numpy | - | 512 | 31 | 4.44 | 60.42 | 1.07 | 1981 | 1978 |  |
| numpy | - | 1000 | 21 | 32.96 | 60.69 | 1.03 | 1980 | 1977 |  |
| numpy | - | 1024 | 21 | 36.26 | 59.23 | 1.01 | 1976 | 1974 |  |
| numpy | - | 2048 | 11 | 284.74 | 60.33 | 1.01 | 1978 | 1975 |  |

## Throttling

- No run had a logged frequency below 90% of its own median.
- Sampler (1 s, 1207 samples): core-2 MHz min/median/max 623/1974/1989; Tctl °C min/median/max 39/46/49.

CPU metadata across runs (model, governor, boost): {('AMD Ryzen AI 7 350 w/ Radeon 860M', 'performance', True)}
