"""Run every method on the pipeline benchmark and write results/results.csv.

    python scripts/run_benchmark.py
"""

from __future__ import annotations

import csv
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np                              # noqa: E402

from src.network import (                       # noqa: E402
    TRANSIENT_DT_DAYS as TRANSIENT_DT,
    simulate,
    simulate_transient,
)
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


def transient_check(ratios) -> dict:
    """Run the line-pack transient at the direct optimum and score it.

    This is the slow-mode simulation: ~0.5 s per call instead of microseconds.
    It should land on the same pressures the steady model reports, so the row
    is a check on the transient solver, not a new optimum.
    """
    run = simulate_transient(ratios)
    steady = simulate(ratios)
    deviation = float(
        np.max(np.abs(np.array(run.pressures) - np.array(steady.pressures)))
    )
    return {
        "method": "Transient line-pack @ SLSQP opt",
        "power_mw": run.power_mw,
        "delivery_bar": run.delivery_bar,
        "max_pressure_bar": run.max_pressure_bar,
        "feasible": run.feasible,
        "simulator_calls": 1,
        "wall_time_s": run.wall_time_s,
        "ratios": ratios,
        "detail": (
            f"{run.steps} implicit steps x {TRANSIENT_DT}d, "
            f"{run.sim_time_days:.1f} sim-days, converged={run.converged}, "
            f"max |dp| vs steady {deviation:.1e} bar, "
            f"{run.wall_time_s:.2f} s per simulation"
        ),
    }


def main() -> None:
    direct = optimise_true()
    runs = [
        direct,
        optimise_surrogate(n_samples=BUDGET),
        optimise_surrogate_adaptive(),
        optimise_random_search(n_samples=BUDGET),
        transient_check(direct["ratios"]),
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
