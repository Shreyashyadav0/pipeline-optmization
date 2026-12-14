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
    fuel_gas_mmscmd,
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


# ---- third objective: fuel gas, and the power/fuel trade-off ----------------
#
# Power and fuel are not the same objective. Fuel is power divided by the
# driver's thermal efficiency, and that efficiency drops when a station is
# pushed past its design ratio (see DRIVER_ETA_* in network.py). So the point
# that is cheapest in megawatts -- concentrate the whole boost on station 1,
# where compression is worth most in the P^2 relation -- is not necessarily the
# point that burns least gas. A weighted sum over the two traces the curve.
#
# The two objectives differ in scale (MW ~ 2, MMSCMD ~ 0.013), so each is
# divided by a reference value before the weights are applied.

POWER_REF_MW = 2.0
FUEL_REF_MMSCMD = 0.015


def _weighted_objective(ratios, sim, weight: float) -> float:
    r = sim(ratios)
    return (1.0 - weight) * r.power_mw / POWER_REF_MW + weight * r.fuel_mmscmd / FUEL_REF_MMSCMD


def optimise_power_fuel(weight: float, x0=None, seed: int = 0, sim=None) -> dict:
    """Weighted-sum optimum of compression power against fuel gas consumed.

    weight=0 is the pure power optimum, weight=1 the pure fuel optimum; values
    between trade one for the other. Runs on the steady model, which is what
    makes a whole curve affordable.
    """
    sim = sim or SimulatorCounter(simulate)
    rng = np.random.default_rng(seed)
    x0 = np.array(
        x0 if x0 is not None else rng.uniform(*RATIO_BOUNDS, len(STATION_PIPE_INDEX))
    )

    result = minimize(
        _weighted_objective,
        x0,
        args=(sim, weight),
        method="SLSQP",
        bounds=[RATIO_BOUNDS] * len(STATION_PIPE_INDEX),
        constraints=[
            {"type": "ineq", "fun": _delivery_constraint, "args": (sim,)},
            {"type": "ineq", "fun": _maop_constraint, "args": (sim,)},
        ],
        options={"maxiter": 200, "ftol": 1e-9},
    )

    final = sim(result.x)
    return {
        "weight": float(weight),
        "ratios": result.x,
        "power_mw": final.power_mw,
        "fuel_mmscmd": final.fuel_mmscmd,
        "delivery_bar": final.delivery_bar,
        "max_pressure_bar": final.max_pressure_bar,
        "feasible": bool(final.feasible and result.success),
        "simulator_calls": getattr(sim, "calls", None),
        "detail": result.message,
    }


TRADEOFF_WEIGHTS = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)


def fuel_tradeoff_curve(weights=TRADEOFF_WEIGHTS, seed: int = 0) -> list[dict]:
    """Sweep the power/fuel weight and return one optimum per weight.

    Each run starts from the previous optimum, so the curve is a continuation
    path rather than six unrelated local searches.
    """
    curve: list[dict] = []
    x0 = None
    for w in weights:
        point = optimise_power_fuel(w, x0=x0, seed=seed)
        curve.append(point)
        x0 = point["ratios"]
    return curve
