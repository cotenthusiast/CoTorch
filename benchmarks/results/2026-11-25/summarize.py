"""Build SUMMARY.md tables from runs/*.json and freq_log.csv in this folder."""

import json
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
THROTTLE = 0.90  # flag if a run's min logged freq < 90% of its own median


def load(path):
    lines = path.read_text().splitlines()
    return json.loads(lines[0])["metadata"], [json.loads(x) for x in lines[1:]]


rows = []
for f in sorted((HERE / "runs").glob("run_*.json")):
    meta, ts = load(f)
    m = meta["matrix_size"]
    times = [t["multiplication"] for t in ts]
    freqs = [
        v
        for t in ts
        for v in (t["freq_before_mhz"], t["freq_after_mhz"])
        if v is not None
    ]
    med = st.median(times)
    rows.append(
        {
            "file": f.name,
            "kernel": meta["kernel"],
            "bs": meta["kernel_options"].get("block_size", "-"),
            "m": m,
            "n": len(times),
            "med_ms": med,
            "gflops": 2 * m**3 / (med / 1000) / 1e9,
            "spread": max(times) / min(times),
            "f_med": st.median(freqs) if freqs else None,
            "f_min": min(freqs) if freqs else None,
            "governor": meta["cpu"]["governor"],
            "boost": meta["cpu"]["boost"],
            "model": meta["cpu"]["model"],
        }
    )

if not rows:
    sys.exit("no run files")

sizes = sorted({r["m"] for r in rows})
configs = sorted(
    {(r["kernel"], r["bs"]) for r in rows},
    key=lambda c: (["naive", "ikj", "blocked", "numpy"].index(c[0]), c[1] if c[1] != "-" else 0),
)
by = {(r["kernel"], r["bs"], r["m"]): r for r in rows}

out = ["## Median GFLOP/s (2n³ / median multiplication time)", ""]
out.append("| kernel | bs | " + " | ".join(str(s) for s in sizes) + " |")
out.append("|---|---|" + "---:|" * len(sizes))
for k, bs in configs:
    cells = [
        f"{by[(k, bs, s)]['gflops']:.2f}" if (k, bs, s) in by else "—" for s in sizes
    ]
    out.append(f"| {k} | {bs} | " + " | ".join(cells) + " |")

out += ["", "## Per-run detail", ""]
out.append(
    "| kernel | bs | n | iters | median ms | GFLOP/s | max/min time "
    "| median MHz | min MHz | flag |"
)
out.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---|")
flagged = []
for k, bs in configs:
    for s in sizes:
        r = by.get((k, bs, s))
        if not r:
            continue
        flag = ""
        if r["f_min"] is not None and r["f_min"] < THROTTLE * r["f_med"]:
            flag = "freq drop"
            flagged.append(r)
        out.append(
            f"| {k} | {bs} | {s} | {r['n']} | {r['med_ms']:.2f} | {r['gflops']:.2f} "
            f"| {r['spread']:.2f} | {r['f_med']:.0f} | {r['f_min']:.0f} | {flag} |"
        )

out += ["", "## Throttling", ""]
if flagged:
    for r in flagged:
        out.append(
            f"- {r['kernel']} bs={r['bs']} m={r['m']}: min {r['f_min']:.0f} MHz vs "
            f"median {r['f_med']:.0f} MHz ({r['file']})"
        )
else:
    out.append(
        f"- No run had a logged frequency below {THROTTLE:.0%} of its own median."
    )

log = HERE / "freq_log.csv"
if log.exists():
    data = [x.split(",") for x in log.read_text().splitlines()[1:] if x]
    mhz = [int(x[1]) for x in data]
    temp = [int(x[2]) for x in data]
    out.append(
        f"- Sampler (1 s, {len(data)} samples): core-2 MHz min/median/max "
        f"{min(mhz)}/{st.median(mhz):.0f}/{max(mhz)}; "
        f"Tctl °C min/median/max {min(temp)}/{st.median(temp):.0f}/{max(temp)}."
    )

meta_set = {(r["model"], r["governor"], r["boost"]) for r in rows}
out += ["", "CPU metadata across runs (model, governor, boost): " + str(meta_set)]
print("\n".join(out))
