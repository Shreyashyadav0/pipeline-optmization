"""Baseline: constrained optimisation directly on the network simulator.

Uses SLSQP over the three compressor pressure ratios. The delivery-pressure
constraint is what makes this non-trivial -- you cannot just run every
compressor at its minimum, because the line would lose pressure faster than
the stations restore it.
"""

from __future__ import annotations

import time

import numpy as np
from scipy.optimize import minimize

from .network import (
    MAOP_BAR,
    MIN_DELIVERY_BAR,
    RATIO_BOUNDS,
    STATION_PIPE_INDEX,
    simulate,
)


class SimulatorCounter:
    """Counts simulator calls so the surrogate can be compared on budget.

    `sim_fn` selects the backend: the steady model (default) or the transient
    line-pack solver, so the same optimiser can be run in slow mode.
    """

    def __init__(self, sim_fn=simulate) -> None:
        self.calls = 0
        self.sim_fn = sim_fn

    def __call__(self, ratios):
        self.calls += 1
        return self.sim_fn(ratios)


def _objective(ratios, sim):
    return sim(ratios).power_mw


def _delivery_constraint(ratios, sim):
    return sim(ratios).delivery_bar - MIN_DELIVERY_BAR


def _maop_constraint(ratios, sim):
    return MAOP_BAR - sim(ratios).max_pressure_bar


def optimise_true(sim=None, x0=None, seed: int = 0, sim_fn=simulate):
    """Constrained optimum on the real simulator."""
    sim = sim or SimulatorCounter(sim_fn)
    rng = np.random.default_rng(seed)
    x0 = np.array(x0 if x0 is not None else rng.uniform(*RATIO_BOUNDS, len(STATION_PIPE_INDEX)))

    t0 = time.perf_counter()
    result = minimize(
        _objective,
        x0,
        args=(sim,),
        method="SLSQP",
        bounds=[RATIO_BOUNDS] * len(STATION_PIPE_INDEX),
        constraints=[
            {"type": "ineq", "fun": _delivery_constraint, "args": (sim,)},
            {"type": "ineq", "fun": _maop_constraint, "args": (sim,)},
        ],
        options={"maxiter": 200, "ftol": 1e-9},
    )
    elapsed = time.perf_counter() - t0

    final = sim(result.x)
    return {
        "method": "SLSQP on simulator",
        "ratios": result.x,
        "power_mw": final.power_mw,
        "delivery_bar": final.delivery_bar,
        "max_pressure_bar": final.max_pressure_bar,
        "feasible": bool(final.feasible and result.success),
        "simulator_calls": getattr(sim, "calls", None),
        "wall_time_s": elapsed,
        "detail": result.message,
    }
