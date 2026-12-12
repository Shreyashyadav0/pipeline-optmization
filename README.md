# pipeline-opt

A small, reproducible benchmark for **surrogate-assisted optimisation on a gas transmission line**.

Three compressor stations sit on a five-pipe line carrying 5 MMSCMD. You choose the three pressure ratios. You want the lowest total compression power that still delivers 30 bar at the end of the line without exceeding 85 bar anywhere. That is a genuinely constrained nonlinear problem, and it is the shape of problem that shows up in pipeline optimisation literature.

This repo is a **scaffold and a benchmark**, not a study of any real pipeline. See *Scope* below.

---

## Results

Measured on this machine with `python scripts/run_benchmark.py`. Budget: 200 simulator calls for the model-free and surrogate methods.

| Method | Power (MW) | Delivery (bar) | Peak (bar) | Feasible | Simulator calls |
|---|---:|---:|---:|:---:|---:|
| SLSQP directly on simulator | **1.851** | 30.00 | 77.8 | yes | 93 |
| Naive surrogate + SLSQP | 1.587 | 4.69 | 71.9 | **no** | 200 |
| Adaptive surrogate + SLSQP | 1.865 | 30.83 | 78.1 | yes | 200 |
| Random search, same budget | 2.300 | 36.40 | 70.0 | yes | 200 |
| Transient line-pack, at the SLSQP optimum | 1.851 | 30.00 | 77.8 | yes | 1 |

Surrogate fit on held-out data: R² = 0.979 for power, 0.850 for delivery pressure, 0.694 for peak pressure.

The last row is the same point as row one, scored on the **transient** simulator: it agrees to 1e-6 bar on every pressure, and one call takes **0.49 s** instead of 0.004 s — about 130x the cost, which is what makes the surrogate comparison meaningful in the first place.

### Two things worth reading off that table

**1. The naive surrogate cheats.** It reports 1.587 MW — better than the true optimum — because it optimises its own error. It asks for a point the model believes delivers 30 bar, and the real network delivers 4.69. Peak-pressure prediction is the weak spot (R² = 0.69), and the optimiser walks straight into it. This is the standard failure mode of surrogate-based optimisation and it is why the final answer must always be scored on the simulator.

**2. The adaptive version recovers, and random search does not.** Asking for 6 bar of delivery headroom, scoring each round on the real simulator, and resampling locally around each proposal gets within 0.8% of the direct optimum inside the same 200-call budget. Random search with that budget is 24% worse.

### The honest caveat

Direct SLSQP wins here on every axis, because the simulator in `src/network.py` is analytic and costs microseconds. A surrogate only pays for itself when one simulation is expensive — a transient solver, a CFD run, a field-calibrated model with an inner loop. **This benchmark does not yet demonstrate the case for surrogates.** Making the simulator expensive is the next experiment: `simulate_transient()` now does exactly that (item 1 on the roadmap, ~0.5 s per call), but the table above still runs every method on the fast steady model. Re-running it in slow mode is item 2.

---

## Related work

This benchmark sits in the problem class reviewed in:

> Arya, A. K., Jain, R., **Yadav, S.**, Bisht, S., & Gautam, S. (2022).
> *Recent trends in gas pipeline optimization.*
> Materials Today: Proceedings, 57, 1455-1461.
> DOI: 10.1016/j.matpr.2021.11.232

That article is a review. It sets out the network topologies (linear, branched, cyclic), the flow and mass-balance equations that govern a compressor-station problem, and the split between deterministic methods (dynamic programming, generalised reduced gradient, linear programming) and stochastic ones (ant colony, particle swarm, genetic algorithms). It publishes no model and no dataset.

This repo takes one case from it — **linear topology, minimum compression power** — and turns it into runnable code, so the method families can be compared on a fixed simulator budget rather than in prose. The paper's own conclusion, that classical gradient methods stall in local optima on non-convex objectives while stochastic methods are expensive, is exactly the tension the results table above measures.

The PDF is not redistributed here. Use the DOI.

---

## Reproduce

```bash
pip install -r requirements.txt
python scripts/run_benchmark.py
```

Writes `results/results.csv` and prints the table above. Everything is seeded; the numbers should be stable to the last digit or two.

## Layout

```
src/network.py       steady-state line model, line-pack transient mode, constants
src/optimize.py      SLSQP directly on the simulator
src/surrogate.py     Latin hypercube sampling, MLP surrogate, naive and adaptive searches
scripts/run_benchmark.py   runs every method, writes results.csv
ROADMAP.md           the next twelve weeks of work
```

## Scope

The pressure-drop relation is Weymouth-shaped — proportional to Q² and to D⁻⁵ — and compressor power uses the adiabatic head relation with a lumped efficiency. The coefficients are chosen so the numbers land in a believable range for a 5 MMSCMD line. **They are not calibrated to any real pipeline, and nothing here should be read as an engineering conclusion.** The deliverable is the method and the harness.

## Data

None yet. The network is fully synthetic. When a real problem and dataset arrive, `src/network.py` is the single file that changes.

## Licence

MIT.
