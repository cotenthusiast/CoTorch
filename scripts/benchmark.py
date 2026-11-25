import argparse
import json
import os
import platform
import sys
import time
from datetime import datetime
from functools import partial
from pathlib import Path

import numpy as np

import cotorch

try:
    import psutil
except ImportError:
    psutil = None

BENCHMARKS_DIR = (Path(__file__).resolve().parent.parent / "benchmarks").resolve()
RESULTS_DIR = BENCHMARKS_DIR / "results"
CPU_SYSFS = Path("/sys/devices/system/cpu")


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="Benchmark Tool",
        description="Benchmark harness to measure matmul performance",
    )
    parser.add_argument("-n", "--iterations", type=int, required=True)
    parser.add_argument("-m", "--matrix_size", type=int, required=True)
    parser.add_argument("-s", "--seed", default=42, type=int)
    parser.add_argument("-f", "--path", type=Path, help="Subfolder inside benchmarks")
    parser.add_argument("-k", "--kernel", choices=KERNELS.keys(), required=True)
    args = parser.parse_args(argv)

    if args.iterations <= 0:
        parser.error("iterations must be positive")
    if args.matrix_size <= 0:
        parser.error("matrix size must be positive")

    return args


def make_inputs(m: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    return rng.random((m, m), dtype=np.float32), rng.random((m, m), dtype=np.float32)


def resolve_results_dir(subpath: Path | None) -> Path:
    if subpath is None:
        results_dir = RESULTS_DIR
    else:
        if subpath.is_absolute():
            raise ValueError("--path must be relative to benchmarks")
        results_dir = (BENCHMARKS_DIR / subpath).resolve()
        if not results_dir.is_relative_to(BENCHMARKS_DIR):
            raise ValueError("--path must stay inside benchmarks")
        if results_dir == BENCHMARKS_DIR:
            raise ValueError("--path must be a subfolder of benchmarks")
    results_dir.mkdir(parents=True, exist_ok=True)
    return results_dir


def read_file(path: Path) -> str | None:
    try:
        return path.read_text().strip()
    except OSError:
        return None


def pinned_cpu() -> int:
    # With `taskset -c N` the affinity set is {N}; otherwise this is the lowest core.
    return min(os.sched_getaffinity(0))


def cpu_freq_mhz(cpu: int) -> float | None:
    if psutil is not None:
        return psutil.cpu_freq(percpu=True)[cpu].current
    khz = read_file(CPU_SYSFS / f"cpu{cpu}/cpufreq/scaling_cur_freq")
    return None if khz is None else int(khz) / 1000


def cpu_metadata(cpu: int) -> dict[str, int | str | bool | None]:
    cpuinfo = (read_file(Path("/proc/cpuinfo")) or "").splitlines()
    model = next(
        (
            line.split(":", 1)[1].strip()
            for line in cpuinfo
            if line.startswith("model name")
        ),
        platform.processor(),
    )
    boost = read_file(CPU_SYSFS / f"cpu{cpu}/cpufreq/boost") or read_file(
        CPU_SYSFS / "cpufreq/boost"
    )
    return {
        "core": cpu,
        "model": model,
        "governor": read_file(CPU_SYSFS / f"cpu{cpu}/cpufreq/scaling_governor"),
        "boost": None if boost is None else boost == "1",
    }


def run_cotorch(m1, m2, kernel):
    return cotorch.benchmark_matmul(m1.tolist(), m2.tolist(), kernel)


def run_numpy(m1, m2):
    t0 = time.perf_counter()
    c = m1 @ m2
    t = time.perf_counter() - t0
    return c, {"allocation": None, "initialization": None, "multiplication": t * 1000}


# Every registered C++ kernel (lower-cased enum name), plus the NumPy baseline.
KERNELS = {
    name.lower(): partial(run_cotorch, kernel=kernel)
    for name, kernel in cotorch.Kernel.__members__.items()
} | {"numpy": run_numpy}

# Options each kernel runs with. Kernels not listed here take none.
KERNEL_OPTIONS = {"blocked": {"block_size": cotorch._core.DEFAULT_BLOCK_SIZE}}


def run_benchmark(
    kernel, n: int, m1: np.ndarray, m2: np.ndarray, cpu: int
) -> list[dict[str, float]]:
    reference = m1 @ m2
    results = []
    for _ in range(n):
        freq_before = cpu_freq_mhz(cpu)
        result = kernel(m1, m2)
        freq_after = cpu_freq_mhz(cpu)
        if not np.allclose(np.array(result[0]), reference, rtol=1e-4, atol=1e-6):
            raise ValueError("Matmul output is incorrect")
        results.append(
            result[1] | {"freq_before_mhz": freq_before, "freq_after_mhz": freq_after}
        )
    return results


def write_results(
    path: Path, metadata: dict[str, int | str | dict], timings: list[dict[str, float]]
) -> None:
    file = path / f"run_{metadata['timestamp']}.json"
    with open(file, "w") as f:
        f.write(json.dumps({"metadata": metadata}) + "\n")
        for timing in timings:
            f.write(json.dumps(timing) + "\n")


def main():
    args = parse_args()
    cpu = pinned_cpu()
    metadata = {
        "kernel": args.kernel,
        "kernel_options": KERNEL_OPTIONS.get(args.kernel, {}),
        "matrix_size": args.matrix_size,
        "iterations": args.iterations,
        "seed": args.seed,
        "time_unit": "ms",
        "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S_%f"),
        "cpu": cpu_metadata(cpu),
    }
    if metadata["cpu"]["governor"] != "performance":
        print(
            f"warning: CPU {cpu} governor is {metadata['cpu']['governor']!r}, "
            "not 'performance'; timings may be noisy",
            file=sys.stderr,
        )
    m1, m2 = make_inputs(metadata["matrix_size"], metadata["seed"])
    path = resolve_results_dir(args.path)
    timings = run_benchmark(KERNELS[args.kernel], metadata["iterations"], m1, m2, cpu)
    write_results(path, metadata, timings)


if __name__ == "__main__":
    main()

# TODO add functionaility for multiple sizes to be input
