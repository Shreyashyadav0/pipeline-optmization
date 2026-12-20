"""Baseline: constrained optimisation directly on the network simulator.

Uses SLSQP over the three compressor pressure ratios. The delivery-pressure
constraint is what makes this non-trivial -- you cannot just run every
compressor at its minimum, because the line would lose pressure faster than
the stations restore it.
"""

from __future__ import annotations

import time
from functools import partial

import numpy as np
from scipy.optimize import minimize

from .network import (
    BRANCH_MIN_BAR,
    BRANCH_NAMES,
    MAOP_BAR,
    MIN_DELIVERY_BAR,
    N_DECISION,
    OPERATING_RATIO_BOUNDS,
    Q_MMSCMD,
    RATIO_BOUNDS,
    SPLIT_BOUNDS,
    STATION_PIPE_INDEX,
    SURGE_MARGIN_MIN,
    SURGE_R_MAX,
    fuel_gas_mmscmd,
    operating_ratio_bounds,
    simulate,
    simulate_branched,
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


def optimise_true(
    sim=None,
    x0=None,
    seed: int = 0,
    sim_fn=simulate,
    demand_mmscmd: float = Q_MMSCMD,
):
    """Constrained optimum on the real simulator.

    Item 8 note: the surge margin enters through the bounds, not through a
    third constraint. At a fixed throughput the map's surge line is a constant
    ratio cap, `SURGE_R_MAX = r_surge(Q) / (1 + SURGE_MARGIN_MIN)`, so keeping
    the margin is exactly a bound on each ratio -- and a bound costs the
    optimiser no simulator calls, where a constraint would cost one per
    evaluation of every point SLSQP visits.

    Item 9 note: at a demand other than the 5 MMSCMD design flow the cap is no
    longer `SURGE_R_MAX` -- it is `operating_ratio_bounds(Q)[1]`, which loosens
    with throughput. The bounds are therefore rebuilt per demand rather than
    imported, and the simulator is called at that demand too.
    """
    q = float(demand_mmscmd)
    bounds = operating_ratio_bounds(q)
    sim = sim or SimulatorCounter(partial(sim_fn, demand_mmscmd=q))
    rng = np.random.default_rng(seed)
    # Start as before -- a draw over the mechanical bounds -- then clip it into
    # the map's operable envelope, so the start point is unchanged wherever the
    # surge line does not reach it.
    x0 = np.array(
        x0 if x0 is not None else rng.uniform(*RATIO_BOUNDS, len(STATION_PIPE_INDEX))
    )
    x0 = np.clip(x0, *bounds)

    t0 = time.perf_counter()
    result = minimize(
        _objective,
        x0,
        args=(sim,),
        method="SLSQP",
        bounds=[bounds] * len(STATION_PIPE_INDEX),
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
        "fuel_mmscmd": final.fuel_mmscmd,
        "delivery_bar": final.delivery_bar,
        "max_pressure_bar": final.max_pressure_bar,
        "feasible": bool(final.feasible and result.success),
        "simulator_calls": getattr(sim, "calls", None),
        "wall_time_s": elapsed,
        "demand_mmscmd": q,
        "detail": (
            f"{result.message}; tightest surge margin {final.surge_margin:.3f} "
            f"(min {SURGE_MARGIN_MIN:.2f}, ratio cap {bounds[1]:.3f})"
        ),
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
    x0 = np.clip(x0, *OPERATING_RATIO_BOUNDS)

    result = minimize(
        _weighted_objective,
        x0,
        args=(sim, weight),
        method="SLSQP",
        bounds=[OPERATING_RATIO_BOUNDS] * len(STATION_PIPE_INDEX),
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


# ---- roadmap item 7: the branched network -----------------------------------
#
# Same SLSQP, one more decision: the share of the throughput that goes down
# branch A. The two branch contracts replace the single delivery constraint, so
# the optimiser now has to satisfy two pressure floors at once, and `s` is the
# variable that trades one against the other. `split_fixed` pins the split at a
# constant and re-optimises only the ratios, which is how the value of choosing
# the split is measured: same network, same contracts, one fewer decision.

BRANCH_BOUNDS = [OPERATING_RATIO_BOUNDS] * len(STATION_PIPE_INDEX) + [SPLIT_BOUNDS]


def _branch_delivery_constraint(x, sim, branch: int):
    return sim(x).deliveries[branch] - BRANCH_MIN_BAR[branch]


def _branched_maop_constraint(x, sim):
    return MAOP_BAR - sim(x).max_pressure_bar


def _branched_objective(x, sim):
    return sim(x).power_mw


def optimise_branched(split_fixed: float | None = None, x0=None, seed: int = 0) -> dict:
    """Constrained optimum of the branched network: three ratios plus the split.

    The default start sits inside the map's envelope and satisfies both branch
    contracts, which it has to: item 8's surge cap puts the old start (r0 = 1.70)
    outside the operable envelope, and SLSQP left at a collapsed, contract-
    violating point finds no direction out of it.
    """
    sim = SimulatorCounter(simulate_branched)
    if x0 is None:
        x0 = np.array([1.60, 1.05, 1.02, 0.35])
    x0 = np.array(x0, dtype=float).ravel().copy()

    bounds = list(BRANCH_BOUNDS)
    if split_fixed is not None:
        x0[-1] = float(split_fixed)
        bounds[-1] = (float(split_fixed), float(split_fixed))

    t0 = time.perf_counter()
    result = minimize(
        _branched_objective,
        x0,
        args=(sim,),
        method="SLSQP",
        bounds=bounds,
        constraints=[
            {"type": "ineq", "fun": _branch_delivery_constraint, "args": (sim, i)}
            for i in range(len(BRANCH_NAMES))
        ]
        + [{"type": "ineq", "fun": _branched_maop_constraint, "args": (sim,)}],
        options={"maxiter": 300, "ftol": 1e-10},
    )
    elapsed = time.perf_counter() - t0

    final = sim(result.x)
    split = float(final.split)
    deliveries = ", ".join(
        f"{name} {value:.2f} bar (min {p_min:.0f})"
        for name, value, p_min in zip(BRANCH_NAMES, final.deliveries, BRANCH_MIN_BAR)
    )
    label = (
        "Branched network + flow split (SLSQP)"
        if split_fixed is None
        else f"Branched network, split fixed {float(split_fixed):.2f} (SLSQP)"
    )
    return {
        "method": label,
        "ratios": result.x,
        "power_mw": final.power_mw,
        "fuel_mmscmd": final.fuel_mmscmd,
        "delivery_bar": final.delivery_bar,
        "max_pressure_bar": final.max_pressure_bar,
        "feasible": bool(final.feasible and result.success),
        "simulator_calls": getattr(sim, "calls", None),
        "wall_time_s": elapsed,
        "detail": (
            f"split {split:.3f} of {Q_MMSCMD:.0f} MMSCMD down branch A "
            f"({(1.0 - split) * Q_MMSCMD:.2f} down branch B); delivery {deliveries}; "
            f"fork {final.split_node_bar:.2f} bar; peak {final.max_pressure_bar:.2f} bar; "
            f"power {final.power_mw:.4f} MW, fuel {final.fuel_mmscmd:.6f} MMSCMD; "
            f"surge margin {final.surge_margin:.3f}; "
            f"{result.message}"
        ),
        "branched": True,
    }


# ---- roadmap item 9: the demand sweep ---------------------------------------
#
# Everything above runs at the design throughput of 5 MMSCMD. Real operation is
# not one number: a line is asked for more gas in winter and less in summer, and
# the optimum moves with the ask. Two things change with demand, in opposite
# directions:
#
#   * The pipe drops go as Q^2, so a higher demand needs more pressure for the
#     same geometry -- the delivery constraint bites harder, not softer.
#   * The surge line rises only as Q^0.20, so the ratio cap that item 8 imposed
#     loosens as demand rises: 1.463 at 3 MMSCMD, 1.620 at 5, 1.733 at 7.
#
# So a higher demand is not simply "the same optimum scaled up". The cap may
# stop binding, the boost may redistribute between stations, and the power is
# not proportional to Q because the ratios themselves move. The sweep below
# re-optimises at each demand rather than rescaling one answer.

DEMAND_SCENARIOS = (3.0, 5.0, 7.0)
DEMAND_SCAN_DRAWS = 6000
DEMAND_SCAN_KEEP = 4


def _feasible_starts(q: float, rng, draws: int = DEMAND_SCAN_DRAWS, keep: int = DEMAND_SCAN_KEEP):
    """The cheapest few feasible draws inside the operable envelope at this demand.

    The sweep needs starts inside the feasible region, and outside it the search
    is actively misleading: a collapsed line is *cheap* in megawatts, so an
    optimiser started below the pressure the line needs walks into the collapse
    and stops there, reporting zero power and a violated contract. A short
    random scan over the envelope finds points that actually deliver; keeping
    the cheapest few and taking the best result of all of them is what makes
    the sweep stable across seeds (at 7 MMSCMD only 0.15% of the envelope is
    feasible, so one lucky draw is not enough).
    """
    lo, hi = operating_ratio_bounds(q)
    found: list[tuple[float, np.ndarray]] = []
    for _ in range(draws):
        x = rng.uniform(lo, hi, len(STATION_PIPE_INDEX))
        res = simulate(x, q)
        if res.feasible:
            found.append((res.power_mw, x))
            if len(found) >= 5 * keep:
                break
    found.sort(key=lambda item: item[0])
    return [x for _, x in found[:keep]], draws


def demand_sweep(demands=DEMAND_SCENARIOS, seed: int = 0) -> list[dict]:
    """Optimise the single-line network at each demand; one row per scenario.

    Runs on the steady model, which costs microseconds a call, so the whole
    sweep is affordable. Each scenario is optimised from a handful of starts --
    the previous scenario's optimum (a continuation path in demand) plus the
    cheapest feasible draws of a short scan -- and the best feasible result is
    kept. The continuation alone is not enough: the 3 MMSCMD optimum is too
    little boost for 5 MMSCMD, and SLSQP left there walks down into the
    collapse, where the objective is cheapest and the line delivers nothing.
    """
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    previous = None
    for demand in demands:
        q = float(demand)
        t0 = time.perf_counter()
        scan_starts, draws = _feasible_starts(q, rng)
        starts = ([previous] if previous is not None else []) + scan_starts
        calls = draws
        best = None
        for x0 in starts:
            point = optimise_true(x0=x0, seed=seed, demand_mmscmd=q)
            calls += point["simulator_calls"] or 0
            if best is None or (
                bool(point["feasible"]), -float(point["power_mw"])
            ) > (
                bool(best["feasible"]), -float(best["power_mw"])
            ):
                best = point
        elapsed = time.perf_counter() - t0

        ratios = np.asarray(best["ratios"], dtype=float)
        cap = operating_ratio_bounds(q)[1]
        binding = bool(np.max(ratios) >= cap - 1.0e-6)
        rows.append(
            {
                "demand_mmscmd": q,
                "method": f"Demand {q:.0f} MMSCMD (SLSQP on simulator)",
                "ratios": ratios,
                "power_mw": best["power_mw"],
                "fuel_mmscmd": best["fuel_mmscmd"],
                "delivery_bar": best["delivery_bar"],
                "max_pressure_bar": best["max_pressure_bar"],
                "feasible": best["feasible"],
                "simulator_calls": calls,
                "wall_time_s": elapsed,
                "surge_cap": cap,
                "cap_binding": binding,
                "detail": (
                    f"demand {q:.0f} MMSCMD; surge cap {cap:.3f}"
                    f"{' (binding)' if binding else ' (slack)'}; "
                    f"ratios {np.array2string(ratios, precision=3)}; "
                    f"delivery {best['delivery_bar']:.2f} bar, "
                    f"peak {best['max_pressure_bar']:.2f} bar; "
                    f"power {best['power_mw']:.4f} MW "
                    f"({best['power_mw'] / q:.4f} MW per MMSCMD), "
                    f"fuel {best['fuel_mmscmd']:.6f} MMSCMD; "
                    f"best of {len(starts)} starts, {calls} steady calls; "
                    f"{best['detail']}"
                ),
            }
        )
        previous = ratios
    return rows
