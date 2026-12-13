# pipeline-opt

A small, reproducible benchmark for **surrogate-assisted optimisation on a gas transmission line**.

Three compressor stations sit on a five-pipe line carrying 5 MMSCMD. You choose the three pressure ratios. You want the lowest total compression power that still delivers 30 bar at the end of the line without exceeding 85 bar anywhere. That is a genuinely constrained nonlinear problem, and it is the shape of problem that shows up in pipeline optimisation literature.

This repo is a **scaffold and a benchmark**, not a study of any real pipeline. See *Scope* below.

---

## Results

**Slow mode is the default.** Every method now runs against the transient line-pack solver, where one call costs about 0.5 s instead of microseconds. `python scripts/run_benchmark.py` reproduces this table; the budget is 100 calls because 200 calls at half a second each puts a single run past six minutes. One full run takes about three minutes.

| Method | Power (MW) | Delivery (bar) | Peak (bar) | Feasible | Simulator calls | Wall clock (s) |
|---|---:|---:|---:|:---:|---:|---:|
| SLSQP directly on simulator | **1.851** | 30.00 | 77.8 | yes | 137 | 66.0 |
| Naive surrogate + SLSQP (n=100) | 1.567 | 1.00 | 71.6 | **no** | 100 | 36.3 |
| Adaptive surrogate + SLSQP (n=100) | 1.956 | 35.75 | 80.2 | yes | 100 | 42.4 |
| Random search, same budget (n=100) | 2.300 | 36.40 | 70.0 | yes | 100 | 40.5 |
| Transient line-pack at the SLSQP optimum (check) | 1.851 | 30.00 | 77.8 | yes | 1 | 0.48 |

Surrogate fit on held-out data at n=100: R² = 0.982 for power, 0.900 for delivery pressure, 0.748 for peak pressure.

Fast mode is still there for method development: `python scripts/run_benchmark.py --fast` runs the same methods on the analytic steady model with the 200-call budget.

| Method | Power (MW) | Delivery (bar) | Peak (bar) | Feasible | Simulator calls | Wall clock (s) |
|---|---:|---:|---:|:---:|---:|---:|
| SLSQP directly on simulator | **1.851** | 30.00 | 77.8 | yes | 93 | 0.003 |
| Naive surrogate + SLSQP (n=200) | 1.587 | 4.69 | 71.9 | **no** | 200 | 0.024 |
| Adaptive surrogate + SLSQP (n=200) | 1.865 | 30.83 | 78.1 | yes | 200 | 2.82 |
| Random search, same budget (n=200) | 2.300 | 36.40 | 70.0 | yes | 200 | 0.001 |

Fast-mode R²: 0.979 power, 0.850 delivery, 0.694 peak.

### Three things worth reading off the tables

**1. The naive surrogate still cheats, and worse in slow mode.** It reports 1.567 MW — better than the true optimum — because it optimises its own error. It asks for a point the model believes delivers 30 bar, and the real line collapses to 1.00 bar. Peak-pressure prediction is the weak spot, and the optimiser walks straight into it. This is the standard failure mode of surrogate-based optimisation and it is why the final answer must always be scored on the simulator.

**2. In slow mode the adaptive surrogate does win on wall clock — and only on wall clock.** 42.4 s against 66.0 s for direct SLSQP, a 36% saving, because it spends a fixed 100 calls while SLSQP needs 137. The price is real: 1.956 MW against 1.851, 5.7% more compression power, and it stops 5.7 bar above the delivery minimum instead of on it. At a 100-call budget the surrogate buys time, not quality. The fair statement is that the surrogate's advantage is bounded by how many calls the direct method needs, and here that is 1.4x, not the several-fold margin a surrogate needs to earn back its sampling and training cost.

**3. Direct SLSQP costs 47% more calls in slow mode than in fast mode (137 against 93).** The transient stops on a relative change of 1e-9 per 20 steps, so its pressures carry about a microbar of noise and the constraint boundary is slightly fuzzy; SLSQP spends iterations re-confirming a direction. Feasibility is therefore judged to 1e-5 bar in both models (`PRESSURE_TOL`), because the two solvers disagree by 1.2e-6 bar at a converged point and without a tolerance the flag flips on that disagreement: the slow-mode optimum reads 29.999999999 bar on the transient and 29.999998844 on the steady model, one pass and one fail for the same operating point. The returned optimum is unchanged to four decimal places.

### The honest caveat

Direct SLSQP still wins on solution quality, and on wall clock too whenever one simulation is cheap. What slow mode shows is narrower than "surrogates pay": at this problem size a surrogate pays back its sampling budget only if the direct method needs several times more calls than the surrogate's fixed budget, and here it needs only 1.4x. The 200-call fast-mode run is dominated by surrogate training time (2.8 s), not simulation, which is why call count was the only meaningful axis there.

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
python scripts/run_benchmark.py          # slow mode, ~3 min, writes results/results.csv
python scripts/run_benchmark.py --fast   # steady model, ~5 s
```

Writes `results/results.csv` and prints the table above. Everything is seeded, so the operating points are stable; wall-clock columns vary with the machine and with load.

## Layout

```
src/network.py       steady-state line model, line-pack transient mode, constants
src/optimize.py      SLSQP directly on the simulator, pluggable simulator backend
src/surrogate.py     Latin hypercube sampling, MLP surrogate, naive and adaptive searches
scripts/run_benchmark.py   runs every method in slow (transient) or fast mode, writes results.csv
ROADMAP.md           the next twelve weeks of work
```

## Scope

The pressure-drop relation is Weymouth-shaped — proportional to Q² and to D⁻⁵ — and compressor power uses the adiabatic head relation with a lumped efficiency. The coefficients are chosen so the numbers land in a believable range for a 5 MMSCMD line. **They are not calibrated to any real pipeline, and nothing here should be read as an engineering conclusion.** The deliverable is the method and the harness.

## Data

None yet. The network is fully synthetic. When a real problem and dataset arrive, `src/network.py` is the single file that changes.

## Licence

MIT.
