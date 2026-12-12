"""Run every method on the pipeline benchmark and write results/results.csv.

    python scripts/run_benchmark.py
"""

from __future__ import annotations

import csv
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.optimize import optimise_true          # noqa: E402
from src.surrogate import (                      # noqa: E402
    optimise_random_search,
    optimise_surrogate,
    optimise_surrogate_adaptive,
)

BUDGET = 200
OUT = ROOT / "results" / "results.csv"
FIELDS = [
    "method",
    "power_mw",
    "delivery_bar",
    "max_pressure_bar",
    "feasible",
    "simulator_calls",
    "wall_time_s",
    "ratios",
    "detail",
]


def main() -> None:
    runs = [
        optimise_true(),
        optimise_surrogate(n_samples=BUDGET),
        optimise_surrogate_adaptive(),
        optimise_random_search(n_samples=BUDGET),
    ]

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        for run in runs:
            writer.writerow({k: run.get(k) for k in FIELDS})

    print(f"wrote {OUT.relative_to(ROOT)}\n")
    header = f"{'method':34s} {'power_MW':>9s} {'delivery':>9s} {'peak':>7s} {'ok':>4s} {'calls':>6s} {'time_s':>8s}"
    print(header)
    print("-" * len(header))
    for run in runs:
        print(
            f"{run['method']:34s} {run['power_mw']:9.4f} {run['delivery_bar']:9.2f} "
            f"{run['max_pressure_bar']:7.2f} {str(run['feasible']):>4s} "
            f"{str(run['simulator_calls']):>6s} {run['wall_time_s']:8.3f}"
        )
    print()
    for run in runs:
        print(f"  {run['method']}: {run['detail']}")


if __name__ == "__main__":
    main()
