"""Run every method on the pipeline benchmark and write results/results.csv.

    python scripts/run_benchmark.py            # slow mode: transient solver (~0.5 s/call)
    python scripts/run_benchmark.py --fast     # fast mode: steady analytic model

Slow mode runs every method against `simulate_transient()`, so the wall-clock
column measures real simulation cost instead of call count. Because one slow
call costs ~0.5 s, the slow-mode budget is 100 calls rather than 200: a
200-call budget would put one run past six minutes without changing the
comparison.
"""

from __future__ import annotations

import argparse
import csv
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np                              # noqa: E402

from src.network import (                       # noqa: E402
    BRANCH_MIN_BAR,
    BRANCH_NAMES,
    Q_MMSCMD,
    TRANSIENT_DT_DAYS as TRANSIENT_DT,
    fuel_gas_mmscmd,
    simulate,
    simulate_branched,
    simulate_branched_transient,
    simulate_transient,
)
from src.optimize import (                      # noqa: E402
    TRADEOFF_WEIGHTS,
    demand_sweep,
    fuel_tradeoff_curve,
    optimise_branched,
    optimise_true,
)
from src.surrogate import (                      # noqa: E402
    BUDGETS_FAST,
    BUDGETS_SLOW,
    budget_sweep_point,
    delivery_interval_report,
    optimise_random_search,
    optimise_surrogate,
    optimise_surrogate_adaptive,
    optimise_surrogate_gbt,
    plot_budget_sweep,
)

BUDGET_FAST = 200
BUDGET_SLOW = 100
ADAPTIVE_N_INIT = 40
ADAPTIVE_PER_ROUND = 19
OUT = ROOT / "results" / "results.csv"
TRADEOFF_OUT = ROOT / "results" / "fuel_tradeoff.csv"
SWEEP_OUT = ROOT / "results" / "budget_sweep.csv"
SWEEP_PNG = ROOT / "results" / "budget_sweep.png"
DEMAND_OUT = ROOT / "results" / "demand_sweep.csv"
FIELDS = [
    "method",
    "power_mw",
    "fuel_mmscmd",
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


def steady_check(ratios) -> dict:
    """Score the slow-mode optimum on the fast steady model.

    Mirror image of `transient_check`: in slow mode the transient is the
    simulator, so the cross-check runs the analytic model and reports how far
    the two disagree at the returned operating point.
    """
    steady = simulate(ratios)
    run = simulate_transient(ratios)
    deviation = float(
        np.max(np.abs(np.array(run.pressures) - np.array(steady.pressures)))
    )
    return {
        "method": "Steady cross-check @ slow-mode opt",
        "power_mw": steady.power_mw,
        "delivery_bar": steady.delivery_bar,
        "max_pressure_bar": steady.max_pressure_bar,
        "feasible": steady.feasible,
        "simulator_calls": 1,
        "wall_time_s": 0.0,
        "ratios": ratios,
        "detail": (
            f"analytic model, negligible cost, "
            f"max |dp| vs transient {deviation:.1e} bar"
        ),
    }


def fuel_optimum_row(point: dict, sim_fn, backend: str) -> dict:
    """Score the fuel-optimal end of the trade-off curve on the run's simulator.

    The curve itself is swept on the steady model -- it is an analysis of the
    objective space, and a transient sweep would cost a minute of wall clock
    for numbers the steady model already reproduces to machine precision. The
    single point that lands in results.csv is scored on the real backend, so
    the reported fuel figure is not a surrogate's opinion of itself.
    """
    scored = sim_fn(point["ratios"])
    return {
        "method": "Fuel-optimal (w=1.0) from trade-off",
        "power_mw": scored.power_mw,
        "delivery_bar": scored.delivery_bar,
        "max_pressure_bar": scored.max_pressure_bar,
        "feasible": scored.feasible,
        "simulator_calls": 1,
        "wall_time_s": getattr(scored, "wall_time_s", 0.0) or 0.0,
        "ratios": point["ratios"],
        "detail": (
            f"weighted-sum fuel optimum from the sweep, scored once on {backend}; "
            f"fuel {scored.fuel_mmscmd:.6f} MMSCMD"
        ),
    }


def branched_transient_check(x) -> dict:
    """Score the branched optimum with the trunk solved as a line-pack transient.

    The fork and the branches are passive at steady state, so the transient
    trunk and the steady model must agree at the fork; the row reports by how
    much they do. It is also the only slow-mode cost the branched rows add --
    one transient call, not one per SLSQP iteration.
    """
    run = simulate_branched_transient(x)
    steady = simulate_branched(x)
    deviation = abs(run.split_node_bar - steady.split_node_bar)
    return {
        "method": "Branched transient trunk @ SLSQP opt (check)",
        "power_mw": run.power_mw,
        "fuel_mmscmd": run.fuel_mmscmd,
        "delivery_bar": run.delivery_bar,
        "max_pressure_bar": run.max_pressure_bar,
        "feasible": run.feasible,
        "simulator_calls": 1,
        "wall_time_s": run.wall_time_s,
        "ratios": x,
        "detail": (
            f"trunk on the transient, branches closed-form; fork "
            f"{run.split_node_bar:.2f} bar vs {steady.split_node_bar:.2f} bar steady "
            f"(|dp| {deviation:.1e} bar), "
            + ", ".join(
                f"{name} {value:.2f} bar"
                for name, value in zip(BRANCH_NAMES, run.deliveries)
            )
            + f"; {run.wall_time_s:.2f} s per simulation"
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fast",
        action="store_true",
        help="run every method on the steady analytic model instead of the transient",
    )
    args = parser.parse_args()
    slow = not args.fast

    if slow:
        sim_fn = simulate_transient
        budget = BUDGET_SLOW
        rounds = max(1, (budget - ADAPTIVE_N_INIT) // ADAPTIVE_PER_ROUND)
    else:
        sim_fn = simulate
        budget = BUDGET_FAST
        rounds = 8

    t_start = time.perf_counter()
    direct = optimise_true(sim_fn=sim_fn)
    runs = [
        direct,
        optimise_surrogate(n_samples=budget, sim=sim_fn),
        # Item 5: the second surrogate, on the same sample and split as the GP
        # above, so the two held-out errors are directly comparable.
        optimise_surrogate_gbt(n_samples=budget, sim=sim_fn),
        optimise_surrogate_adaptive(
            n_init=ADAPTIVE_N_INIT, rounds=rounds, per_round=ADAPTIVE_PER_ROUND, sim=sim_fn
        ),
        optimise_random_search(n_samples=budget, sim=sim_fn),
        steady_check(direct["ratios"]) if slow else transient_check(direct["ratios"]),
    ]
    # Item 3: the third objective. Sweep the power/fuel weight, then score the
    # fuel-optimal end on this run's simulator so it sits in results.csv
    # alongside every other method.
    curve = fuel_tradeoff_curve(TRADEOFF_WEIGHTS)
    backend = "transient" if slow else "steady"
    runs.append(fuel_optimum_row(curve[-1], sim_fn, backend))

    # Item 7: the branched network. The decision vector now carries the flow
    # split as well as the three ratios, so SLSQP chooses how much gas goes
    # each way. The second run pins the split at 0.50 and re-optimises the
    # ratios, which is what the split is worth: same network, same two
    # contracts, one decision fewer. The search runs on the branched steady
    # model (microseconds per call, like the fuel sweep); the optimum is then
    # scored once on this run's slow-mode backend.
    branched = optimise_branched()
    branched_fixed = optimise_branched(split_fixed=0.50, x0=branched["ratios"])
    runs.extend([branched, branched_fixed])
    runs.append(branched_transient_check(branched["ratios"]))

    # Item 9: the demand sweep. The single-line optimum is re-derived at 3, 5
    # and 7 MMSCMD rather than scaled, because the pipe drops go as Q^2 while
    # the surge cap goes as Q^0.20 -- so the cap loosens and the delivery
    # constraint tightens as demand rises, and the ratios move for both
    # reasons. Steady model: the sweep is an analysis of the operating point,
    # and three SLSQP runs at microseconds a call cost a fraction of a second.
    demand_rows = demand_sweep()
    runs.extend(demand_rows)

    # Item 6: the training budget. Fit the GP at each budget, optimise the
    # surrogate, and score the point it chose on this run's simulator, so every
    # point of the curve is measured against the same direct optimum as every
    # other row. Slow mode covers the budgets that fit its 100-call budget; the
    # full 50/100/200/400 sweep runs in fast mode. When a budget coincides with
    # the naive GP row's, that row's sample is reused rather than paid for twice.
    budgets = BUDGETS_SLOW if slow else BUDGETS_FAST
    gp_row = runs[1]
    sweep = []
    for n_samples in budgets:
        reuse = gp_row["dataset"] if n_samples == gp_row["simulator_calls"] else None
        sweep.append(
            budget_sweep_point(
                n_samples,
                reference_power=direct["power_mw"],
                sim=sim_fn,
                data=reuse,
                data_time_s=gp_row["data_time_s"] if reuse is not None else None,
            )
        )
    main_runs = list(runs)
    runs.extend(sweep)

    # Fuel is a closed-form function of the ratios, so every row gets it for
    # free -- no extra simulator call, and no surrogate in the way.
    for run in runs:
        if run.get("fuel_mmscmd") is None and run.get("ratios") is not None:
            run["fuel_mmscmd"] = fuel_gas_mmscmd(run["ratios"])

    total = time.perf_counter() - t_start

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        for run in runs:
            writer.writerow({k: run.get(k) for k in FIELDS})

    with TRADEOFF_OUT.open("w", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "weight",
                "power_mw",
                "fuel_mmscmd",
                "fuel_pct_of_throughput",
                "delivery_bar",
                "max_pressure_bar",
                "feasible",
                "ratios",
                "detail",
            ],
        )
        writer.writeheader()
        for point in curve:
            writer.writerow(
                {
                    "weight": f"{point['weight']:.2f}",
                    "power_mw": point["power_mw"],
                    "fuel_mmscmd": point["fuel_mmscmd"],
                    "fuel_pct_of_throughput": 100.0 * point["fuel_mmscmd"] / Q_MMSCMD,
                    "delivery_bar": point["delivery_bar"],
                    "max_pressure_bar": point["max_pressure_bar"],
                    "feasible": point["feasible"],
                    "ratios": np.array2string(np.asarray(point["ratios"]), precision=5),
                    "detail": point["detail"],
                }
            )

    # Item 9: the demand sweep as data.
    with DEMAND_OUT.open("w", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "demand_mmscmd",
                "power_mw",
                "fuel_mmscmd",
                "fuel_pct_of_throughput",
                "delivery_bar",
                "max_pressure_bar",
                "feasible",
                "surge_cap",
                "cap_binding",
                "simulator_calls",
                "wall_time_s",
                "ratios",
                "detail",
            ],
        )
        writer.writeheader()
        for row in demand_rows:
            writer.writerow(
                {
                    "demand_mmscmd": row["demand_mmscmd"],
                    "power_mw": row["power_mw"],
                    "fuel_mmscmd": row["fuel_mmscmd"],
                    "fuel_pct_of_throughput": 100.0
                    * row["fuel_mmscmd"]
                    / row["demand_mmscmd"],
                    "delivery_bar": row["delivery_bar"],
                    "max_pressure_bar": row["max_pressure_bar"],
                    "feasible": row["feasible"],
                    "surge_cap": row["surge_cap"],
                    "cap_binding": row["cap_binding"],
                    "simulator_calls": row["simulator_calls"],
                    "wall_time_s": row["wall_time_s"],
                    "ratios": np.array2string(
                        np.asarray(row["ratios"]), precision=5
                    ),
                    "detail": row["detail"],
                }
            )

    # Item 6: the learning curve as data, then as a figure.
    with SWEEP_OUT.open("w", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "budget",
                "power_mw",
                "power_error_mw",
                "power_error_pct",
                "delivery_bar",
                "max_pressure_bar",
                "feasible",
                "r2_power",
                "r2_delivery",
                "mae_power",
                "sample_time_s",
                "fit_time_s",
                "search_time_s",
                "wall_time_s",
                "ratios",
                "detail",
            ],
        )
        writer.writeheader()
        for point in sweep:
            writer.writerow(
                {
                    "budget": point["simulator_calls"],
                    "power_mw": point["power_mw"],
                    "power_error_mw": point["power_error_mw"],
                    "power_error_pct": point["power_error_pct"],
                    "delivery_bar": point["delivery_bar"],
                    "max_pressure_bar": point["max_pressure_bar"],
                    "feasible": point["feasible"],
                    "r2_power": point["surrogate_r2"]["power_mw"],
                    "r2_delivery": point["surrogate_r2"]["delivery_bar"],
                    "mae_power": point["heldout"]["power_mw"]["mae"],
                    "sample_time_s": point["data_time_s"],
                    "fit_time_s": point["fit_time_s"],
                    "search_time_s": point["opt_time_s"],
                    "wall_time_s": point["wall_time_s"],
                    "ratios": np.array2string(
                        np.asarray(point["ratios"]), precision=5
                    ),
                    "detail": point["detail"],
                }
            )
    plotted = plot_budget_sweep(sweep, SWEEP_PNG, backend)

    print(f"wrote {OUT.relative_to(ROOT)}, {TRADEOFF_OUT.relative_to(ROOT)} and "
          f"{DEMAND_OUT.relative_to(ROOT)}")
    print(
        f"mode: {'slow (transient, ~0.5 s/call)' if slow else 'fast (steady analytic)'}"
        f", budget: {budget} calls, total wall clock: {total:.1f} s\n"
    )
    header = (
        f"{'method':38s} {'power_MW':>9s} {'fuel_MMSCMD':>12s} {'delivery':>9s} "
        f"{'peak':>7s} {'ok':>4s} {'calls':>6s} {'time_s':>8s}"
    )
    print(header)
    print("-" * len(header))
    for run in runs:
        fuel = run.get("fuel_mmscmd")
        fuel_text = f"{fuel:12.6f}" if fuel is not None else f"{'-':>12s}"
        print(
            f"{run['method']:38s} {run['power_mw']:9.4f} {fuel_text} {run['delivery_bar']:9.2f} "
            f"{run['max_pressure_bar']:7.2f} {str(run['feasible']):>4s} "
            f"{str(run['simulator_calls']):>6s} {run['wall_time_s']:8.3f}"
        )

    # Item 3: the power/fuel curve.
    print()
    print("power/fuel trade-off (weighted sum, steady model):")
    thead = f"{'weight':>6s} {'power_MW':>9s} {'fuel_MMSCMD':>12s} {'fuel_%':>7s} {'ratios':>24s}"
    print(thead)
    print("-" * len(thead))
    for point in curve:
        print(
            f"{point['weight']:6.2f} {point['power_mw']:9.4f} {point['fuel_mmscmd']:12.6f} "
            f"{100.0 * point['fuel_mmscmd'] / Q_MMSCMD:7.3f} "
            f"{np.array2string(np.asarray(point['ratios']), precision=3):>24s}"
        )
    print()
    for run in main_runs:
        print(f"  {run['method']}: {run['detail']}")

    # Item 7: what the flow split is worth.
    print()
    print("branched network, two delivery points (split = share of throughput on branch A):")
    print(
        f"  free split: s = {float(branched['ratios'][-1]):.3f}, "
        f"power {branched['power_mw']:.4f} MW, "
        + ", ".join(
            f"{name} {value:.2f} bar (min {p_min:.0f})"
            for name, value, p_min in zip(
                BRANCH_NAMES, simulate_branched(branched["ratios"]).deliveries, BRANCH_MIN_BAR
            )
        )
    )
    print(
        f"  split fixed at 0.50: power {branched_fixed['power_mw']:.4f} MW "
        f"({branched_fixed['power_mw'] - branched['power_mw']:+.4f} MW, "
        f"{100.0 * (branched_fixed['power_mw'] - branched['power_mw']) / branched['power_mw']:+.2f}%)"
    )

    # Item 9: how the optimum moves with demand.
    print()
    print("demand sweep (single-line optimum re-derived at each throughput):")
    dhead = (
        f"{'Q_MMSCMD':>8s} {'power_MW':>9s} {'fuel_MMSCMD':>12s} {'delivery':>9s} "
        f"{'peak':>7s} {'cap':>6s} {'r0':>6s} {'r1':>6s} {'r2':>6s} {'ok':>4s}"
    )
    print(dhead)
    print("-" * len(dhead))
    for row in demand_rows:
        ratios = np.asarray(row["ratios"])
        print(
            f"{row['demand_mmscmd']:8.1f} {row['power_mw']:9.4f} "
            f"{row['fuel_mmscmd']:12.6f} {row['delivery_bar']:9.2f} "
            f"{row['max_pressure_bar']:7.2f} {row['surge_cap']:6.3f} "
            f"{ratios[0]:6.3f} {ratios[1]:6.3f} {ratios[2]:6.3f} "
            f"{str(row['feasible']):>4s}"
        )
    for row in demand_rows:
        print(f"  {row['method']}: {row['detail']}")

    # Item 6: power error against cost, one row per training budget.
    print()
    print(f"training-budget sweep ({backend} simulator, error vs "
          f"{direct['power_mw']:.4f} MW direct optimum):")
    shead = (
        f"{'n':>5s} {'power_MW':>9s} {'error_MW':>9s} {'error_%':>8s} "
        f"{'R2_power':>9s} {'sample_s':>9s} {'fit_s':>6s} {'ok':>4s}"
    )
    print(shead)
    print("-" * len(shead))
    for point in sweep:
        print(
            f"{point['simulator_calls']:5d} {point['power_mw']:9.4f} "
            f"{point['power_error_mw']:+9.4f} {point['power_error_pct']:+8.2f} "
            f"{point['surrogate_r2']['power_mw']:9.3f} {point['data_time_s']:9.2f} "
            f"{point['fit_time_s']:6.2f} {str(point['feasible']):>4s}"
        )
    if plotted:
        print(f"  figure: {SWEEP_PNG.relative_to(ROOT)} and "
              f"{SWEEP_OUT.relative_to(ROOT)}")
    else:
        print("  matplotlib not installed: wrote the curve as "
              f"{SWEEP_OUT.relative_to(ROOT)} only, no figure")

    # Item 4: the GP's predictive interval on delivery pressure.
    for run in main_runs:
        line = delivery_interval_report(run)
        if line:
            print()
            print(f"delivery-pressure predictive interval ({run['method']}):")
            print(f"  {line}")

    # Item 5: the two surrogates on identical held-out data.
    surrogates = [r for r in main_runs if r.get("heldout")]
    if surrogates:
        print()
        print("held-out error, GP vs gradient-boosted trees (same sample, same split):")
        chead = f"{'target':20s} " + " ".join(f"{r['surrogate_kind']:>18s}" for r in surrogates)
        print(chead)
        print("-" * len(chead))
        for target in surrogates[0]["heldout"]:
            cells = []
            for run in surrogates:
                m = run["heldout"][target]
                cells.append(f"R2 {m['r2']:.3f} MAE {m['mae']:>7.3g}")
            print(f"{target:20s} " + " ".join(f"{c:>18s}" for c in cells))
        for run in surrogates:
            n_test = int(round(budget * 0.2))
            worst = max(run["heldout"], key=lambda k: run["heldout"][k]["mae"])
            print(
                f"  {run['method']}: worst held-out MAE {run['heldout'][worst]['mae']:.3g} "
                f"on {worst} (n_test={n_test}); simulator calls {run['simulator_calls']}, "
                f"wall clock {run['wall_time_s']:.1f} s"
            )

    # The question item 2 asks: does the surrogate win on wall clock, not just
    # on call count?
    base = direct["wall_time_s"]
    if slow:
        print()
    for run in (runs[1:4] if slow else []):
        if run["feasible"] and base > 0:
            delta = 100.0 * (run["wall_time_s"] - base) / base
            print(
                f"  {run['method']}: {run['wall_time_s']:.1f} s vs {base:.1f} s direct "
                f"({delta:+.0f}% wall clock), power {run['power_mw']:.3f} vs "
                f"{direct['power_mw']:.3f} MW"
            )


if __name__ == "__main__":
    main()
