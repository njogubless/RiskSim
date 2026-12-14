"""
Benchmarks: CPU vs GPU, and the measurements behind each lesson.

    risksim bench --backend both
"""
from __future__ import annotations

import json
import time

from .backend import get_backend
from .credit import simulate
from .options import OptionSpec, greeks, price
from .portfolio import generate_portfolio


def _time(fn, repeat: int = 2) -> float:
    best = float("inf")
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        best = min(best, (time.perf_counter() - t0) * 1000)
    return best


def run(backend: str = "both", loans: int = 10_000, scenarios=(20_000, 200_000),
        paths: int = 1_000_000, json_out: str | None = None) -> dict:
    names = ["cpu", "gpu"] if backend == "both" else [backend]
    port = generate_portfolio(loans, seed=1)
    asian = OptionSpec("asian", True, 100, 100, 0.05, 0.2, 1.0, 52)
    rows = []
    for name in names:
        try:
            bk = get_backend(name)
        except Exception as e:
            print(f"skipping {name}: {e}")
            continue
        simulate(port, 4_000, backend=bk)                     # warm-up (JIT compile)
        price(asian, 10_000, backend=bk)
        for m in scenarios:
            if bk.name == "cpu" and m * loans > 1e9:
                print(f"  cpu: skipping {m:,} scenarios (too slow)")
                continue
            ms = _time(lambda: simulate(port, m, backend=bk), 1 if bk.name == "cpu" else 3)
            rows.append({"task": f"credit {loans:,} loans x {m:,} scenarios", "backend": bk.name,
                         "ms": ms, "loan_scenarios_per_s": loans * m / ms * 1000})
            print(f"  {bk.name}: credit {m:>9,} scenarios  {ms:9.1f} ms  "
                  f"({rows[-1]['loan_scenarios_per_s'] / 1e9:.2f} G loan-scenarios/s)")
        p = paths if bk.is_gpu else paths // 10
        ms = _time(lambda: price(asian, p, backend=bk))
        rows.append({"task": f"asian option {p:,} paths x 52 steps", "backend": bk.name, "ms": ms,
                     "paths_per_s": p / ms * 1000})
        print(f"  {bk.name}: asian {p:>11,} paths     {ms:9.1f} ms  ({p / ms * 1000 / 1e6:.1f} M paths/s)")

    result = {"rows": rows}
    if any(r["backend"] == "gpu" for r in rows):
        bk = get_backend("gpu")
        m = max(scenarios)
        lessons = {}
        for streams in (1, 4):
            lessons[f"credit_{m}_streams_{streams}_ms"] = _time(
                lambda: simulate(port, m, backend=bk, chunk=m // 8, n_streams=streams), 3)
        lessons["contributions_ms"] = simulate(port, m, backend=bk, contributions=True).timings_ms["contributions"]
        euro = OptionSpec("european", True, 100, 105, 0.05, 0.2, 1.0, 1)
        g_crn = greeks(euro, 1_000_000, seed=1, backend=bk)
        g_ind = greeks(euro, 1_000_000, seed=1, common_random_numbers=False, backend=bk)
        lessons["gamma_crn"], lessons["gamma_independent"] = g_crn["gamma"], g_ind["gamma"]
        result["lessons"] = lessons
        print("\nlesson measurements:")
        for k, v in lessons.items():
            print(f"  {k:36s} {v:.4f}")

    print("\n| task | backend | time (ms) |\n|---|---|---:|")
    for r in rows:
        print(f"| {r['task']} | {r['backend']} | {r['ms']:.1f} |")
    if json_out:
        with open(json_out, "w") as fh:
            json.dump(result, fh, indent=2)
    return result
