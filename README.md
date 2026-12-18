# pipeline-opt

A small, reproducible benchmark for **surrogate-assisted optimisation on a gas transmission line**.

Three compressor stations sit on a five-pipe line carrying 5 MMSCMD. You choose the three pressure ratios. Roadmap item 7 adds a branched variant of the same line: it forks after the third station into two delivery points, so the share of gas that goes each way becomes a fourth decision. You want the lowest total compression power that still delivers 30 bar at the end of the line without exceeding 85 bar anywhere. Every operating point is also scored on the fuel gas its drivers burn, and the power/fuel trade-off is swept explicitly. That is a genuinely constrained nonlinear problem, and it is the shape of problem that shows up in pipeline optimisation literature.

This repo is a **scaffold and a benchmark**, not a study of any real pipeline. See *Scope* below.

---

## Results

**Slow mode is the default.** Every method now runs against the transient line-pack solver, where one call costs about 0.5 s instead of microseconds. `python scripts/run_benchmark.py` reproduces this table; the budget is 100 calls because 200 calls at half a second each puts a single run past six minutes. One full run takes about four minutes (221 s on the machine that produced this table).

| Method | Power (MW) | Fuel gas (MMSCMD) | Delivery (bar) | Peak (bar) | Feasible | Simulator calls | Wall clock (s) |
|---|---:|---:|---:|---:|:---:|---:|---:|
| SLSQP directly on simulator | **1.851** | 0.01338 | 30.00 | 77.8 | yes | 137 | 65.9 |
| Naive GP surrogate + SLSQP (n=100) | 1.885 | 0.01266 | 1.00 | 53.7 | **no** | 100 | 36.7 |
| GBT surrogate, derivative-free proposal (n=100) | 1.696 | 0.01164 | 9.02 | 71.8 | **no** | 100 | 37.7 |
| Adaptive GP surrogate + SLSQP (n=100) | 1.856 | 0.01343 | 30.26 | 77.9 | yes | 100 | 37.1 |
| Random search, same budget (n=100) | 2.300 | 0.01555 | 36.40 | 70.0 | yes | 100 | 40.7 |
| Fuel-optimal end of the trade-off curve (w=1.0) | 1.874 | 0.01337 | 30.00 | 76.7 | yes | 1 | 0.48 |
| Transient line-pack at the SLSQP optimum (check) | 1.851 | 0.01338 | 30.00 | 77.8 | yes | 1 | 0.48 |
| Branched network + flow split, SLSQP | 1.919 | 0.01412 | 30.00 (A) / 27.00 (B) | 79.4 | yes | 119 | 0.006 |
| Branched network, split fixed at 0.50, SLSQP | 2.004 | 0.01511 | 30.00 (A) / 35.04 (B) | 81.3 | yes | 122 | 0.006 |
| Branched transient trunk at that optimum (check) | 1.919 | 0.01412 | 30.00 (A) / 27.00 (B) | 79.4 | yes | 1 | 0.45 |

Surrogate fit on held-out data at n=100, on the same sample and the same 80/20 split: the GP gets R² = 0.998 for power, 0.991 for delivery pressure, 0.993 for peak pressure; gradient-boosted trees get 0.959 / 0.954 / 0.945. Mean held-out absolute error: GP 0.027 MW, 3.28 bar, 1.70 bar; trees 0.172 MW, 7.30 bar, 4.35 bar. The GP's nominal 90% interval on delivery pressure covers 80% of the held-out points at a mean half-width of 5.15 bar.

The training-budget sweep (item 6) adds one row per budget to `results/results.csv` and writes the full curve to `results/budget_sweep.csv` and `results/budget_sweep.png`; it is read off in its own section below.

Fast mode is still there for method development: `python scripts/run_benchmark.py --fast` runs the same methods on the analytic steady model with the 200-call budget.

| Method | Power (MW) | Fuel gas (MMSCMD) | Delivery (bar) | Peak (bar) | Feasible | Simulator calls | Wall clock (s) |
|---|---:|---:|---:|---:|:---:|---:|---:|
| SLSQP directly on simulator | **1.851** | 0.01338 | 30.00 | 77.8 | yes | 93 | 0.004 |
| Naive GP surrogate + SLSQP (n=200) | 1.826 | 0.01313 | 28.52 | 77.3 | **no** | 200 | 0.098 |
| GBT surrogate, derivative-free proposal (n=200) | 1.768 | 0.01238 | 21.04 | 74.5 | **no** | 200 | 0.68 |
| Adaptive GP surrogate + SLSQP (n=200) | 1.851 | 0.01338 | 30.00 | 77.8 | yes | 200 | 2.45 |
| Random search, same budget (n=200) | 2.300 | 0.01555 | 36.40 | 70.0 | yes | 200 | 0.003 |
| Fuel-optimal end of the trade-off curve (w=1.0) | 1.874 | 0.01337 | 30.00 | 76.7 | yes | 1 | 0.00 |

Fast-mode R² at n=200: GP 1.000 power, 0.986 delivery, 0.991 peak; trees 0.966 / 0.953 / 0.981. Held-out MAE: GP 0.009 MW, 3.34 bar, 1.59 bar; trees 0.134 MW, 6.60 bar, 2.27 bar. The 90% delivery interval covers 75% of the held-out points at a mean half-width of 4.55 bar.

### Three things worth reading off the tables

**1. The naive surrogate still cheats, GP or no GP.** It reports 1.885 MW — better than the true optimum — because it optimises its own error. It asks for a point the model believes delivers 30 bar, and the real line collapses to 1.00 bar with the peak down at 53.7 bar, so the point is not merely infeasible, it is off the end of the line. This is the standard failure mode of surrogate-based optimisation and it is why the final answer must always be scored on the simulator.

**2. In slow mode the adaptive surrogate now wins on both axes, narrowly.** 37.1 s against 65.9 s for direct SLSQP, a 44% saving, because it spends a fixed 100 calls while SLSQP needs 137 — and it pays almost nothing for the speed: 1.856 MW against 1.851, 0.24% more compression power, 30.26 bar at the delivery point against a 30 bar minimum. The confidence-bound constraint is what closed the gap; the earlier hand-tuned 6-bar margin cost 5.7% of power for the same call budget. The advantage is still bounded by how many calls the direct method needs — 1.4x here, not the several-fold margin a surrogate needs to earn back its sampling and training cost.

**3. Direct SLSQP costs 47% more calls in slow mode than in fast mode (137 against 93).** The transient stops on a relative change of 1e-9 per 20 steps, so its pressures carry about a microbar of noise and the constraint boundary is slightly fuzzy; SLSQP spends iterations re-confirming a direction. Feasibility is therefore judged to 1e-5 bar in both models (`PRESSURE_TOL`), because the two solvers disagree by 1.2e-6 bar at a converged point and without a tolerance the flag flips on that disagreement: the slow-mode optimum reads 29.999999999 bar on the transient and 29.999998844 on the steady model, one pass and one fail for the same operating point. The returned optimum is unchanged to four decimal places.

### The third objective: fuel gas, and why its curve is nearly flat

Fuel gas is the gas the compressor drivers burn, and it is a separate objective from
compression power: `fuel = power / (LHV x eta)`, with the driver's thermal efficiency at
0.36 at its design ratio of 1.35 and falling quadratically above that, where the turbine
runs off-design. At the optimum the three stations burn 0.0134 MMSCMD between them, 0.27%
of the 5 MMSCMD throughput. `results/fuel_tradeoff.csv` holds the whole curve.

Sweeping a weighted sum from pure power (w=0) to pure fuel (w=1) gives a nearly degenerate
front. Weights 0.0 to 0.8 all land on the power optimum, `[1.656, 1.000, 1.000]`. At w=1
the solver moves to `[1.635, 1.021, 1.000]`: **1.24% more power (1.874 against 1.851 MW) to
burn 0.13% less gas (0.01337 against 0.01338 MMSCMD)**, giving up 1.1 bar of peak pressure
to do it. That is the answer the item asks for, and it is not the answer one might expect:
on this network fuel is not an independent axis. Fuel is power divided by a driver
efficiency that only spans 0.30-0.36 across the whole envelope, while feasible power spans
far more, so the two objectives are near-collinear and minimising one nearly minimises the
other. A turbine map with a real part-load penalty, or electric drives mixed with gas
drives, is what would open the front out; neither is in this model.

The fuel column still earns its place, because it prices each method's suboptimality in gas
as well as in megawatts. The adaptive surrogate burns 0.3% more fuel than direct SLSQP
(0.01343 against 0.01338 MMSCMD) for its 0.24% power penalty, random search burns 16% more,
and the naive surrogate's apparently excellent 0.01266 MMSCMD is the same cheat as its
1.885 MW: it is the point where the line collapses to 1 bar.

### Item 4: a Gaussian process, and what its intervals actually say

The MLP is gone. `src/surrogate.py` now fits a Gaussian process — constant x RBF
plus a white-noise kernel, standardised inputs and targets — so every prediction
carries a standard deviation. Held-out fit improves on every target: in slow mode
R² = 0.998 power, 0.991 delivery, 0.993 peak, against 0.982 / 0.900 / 0.748 for the
MLP. Peak pressure, the target the MLP was worst at exactly where feasibility is
decided, goes from 0.75 to 0.99.

The intervals are the point of the item, and they are not flattering. At a nominal
90%, the delivery-pressure interval covers 80% of the held-out fold in slow mode
(75% in fast mode) at a mean half-width of 5.15 bar. It is honest about its width
and slightly too narrow in its coverage — the usual result when the same 80 points
both fit the kernel hyperparameters and then judge them, and no correction is
applied here.

At the operating point the naive surrogate actually returns, the GP predicts
delivery 10.99 +/- 6.21 bar and the simulator delivers 1.00 bar. The interval is
wrong by four half-widths, in the one place that matters: the corner the optimiser
walks into is outside the training distribution, and a GP's interval there is
computed from a kernel that has never seen the region. A high R² on random samples
says nothing about that corner. The final answer still has to be scored on the
simulator.

Where the interval does earn its place is the adaptive search, which now constrains
on `mu - 1.645 sigma >= 30` for delivery and `mu + 1.645 sigma <= 85` for peak
instead of a hand-tuned margin. An unexplored corner becomes infeasible by
construction, and the slow-mode result moves from 1.956 MW to 1.856 MW at the same
100 calls. The margin was never a number anyone could defend; the standard
deviation is at least the model's own.

### Item 5: a second surrogate — gradient-boosted trees

`src/surrogate.py` now carries a second model, `GBTSurrogate`: one
`GradientBoostingRegressor` per target (400 trees, depth 3, learning rate 0.05),
fitted on exactly the same Latin-hypercube sample, with the same seed and the same
80/20 split as the GP, so the two held-out errors are measured on identical points.
Both rows are in the table above and the benchmark prints the comparison.

**On held-out error the GP wins, and not narrowly.** At n=100 the trees get
R² = 0.954 delivery, 0.945 peak, 0.959 power against the GP's 0.991 / 0.993 / 0.998.
In bars and megawatts, which is what the optimiser actually feels, the trees are
roughly twice as wrong on delivery pressure (MAE 7.30 vs 3.28 bar), two and a half
times as wrong on peak pressure (4.35 vs 1.70 bar) and six times as wrong on power
(0.172 vs 0.027 MW). The fast-mode run at n=200 says the same thing.

That is not the result one might expect from the usual "trees beat kernels on tabular
data" folklore, and the reason is visible in the problem: three smooth inputs, 80
training points, and a target — delivery pressure — that falls off a cliff at the far
corner of the box. A boosted ensemble can only answer with the average of the leaf a
point lands in, so it smooths that cliff into a staircase; the GP's RBF kernel, given
the same 80 points, interpolates the smooth part and is honest about the rest.

**Trees also break the optimiser, in two ways.** First, an ensemble has no predictive
variance, so there is no `mu - beta * sigma` margin to constrain on: `predict(...,
return_std=True)` raises rather than returning a fake zero. The adaptive scheme from
item 4 cannot be built on this model at all. Second, the fitted surface is piecewise
constant, so the finite-difference gradient SLSQP relies on is zero almost everywhere;
pointed at the tree surrogate, SLSQP either stalls where it starts or drifts to a point
the model never meant to recommend. The row in the table therefore uses a
derivative-free proposal — a 20 000-point candidate cloud scored on the surrogate,
then a Nelder-Mead polish on a penalised objective — which costs no extra simulator
calls (0.30 s of surrogate evaluation).

The result is the same failure mode as the naive GP, only louder. The trees predict
40.8 bar of delivery at the point they choose; the simulator delivers 9.02 bar. The
reported 1.696 MW and 0.01164 MMSCMD are not a better optimum, they are the same
cheat: a model that is over-confident exactly where the constraint bites, with no
interval to warn anyone. The trees are not even cheaper to fit here: 0.35 s against
0.05 s for the GP, whose kernel is nearly free at 80 points and three inputs. They
need no kernel hyperparameters, and that is all they buy — at the price of the
calibrated statement of uncertainty that made the surrogate usable at all.

### Item 6: the training budget — power error against cost

`src/surrogate.py` now carries `budget_sweep_point()` and `plot_budget_sweep()`,
and `scripts/run_benchmark.py` runs the sweep on whichever simulator the run uses.
Each point fits the GP on a Latin-hypercube sample of the stated size, optimises
the surrogate exactly as the naive row does, and scores the point it chose on the
simulator. The error is measured against the power at the **direct** optimum
(1.8511 MW) on the same backend, so the curve says how much power a cheaper
sample costs, not how one surrogate compares with another. Cost is the simulator
calls the sample took and the wall clock they burned.

The slow-mode budget is 100 calls, so the transient sweep covers the two budgets
that fit inside one run; the full 50/100/200/400 sweep runs in fast mode.

| Budget (calls) | Power (MW) | Error vs direct (MW) | Delivery (bar) | Peak (bar) | Feasible | Held-out R² power | Sample cost (s) | Fit (s) |
|---|---:|---:|---:|---:|:---:|---:|---:|---:|
| 50 | 1.814 | −0.037 (−2.0%) | 27.76 | 77.0 | **no** | 0.995 | 18.4 | 0.04 |
| 100 | 1.885 | +0.034 (+1.8%) | 1.00 | 53.7 | **no** | 0.998 | 36.9 | 0.05 |

**The curve does not converge, and the sign flip is the result.** At 50 calls the
surrogate reports 1.814 MW — cheaper than the true optimum — by proposing a point
that delivers 27.8 bar against a 30 bar minimum. At 100 calls it goes the other
way, +0.034 MW, and the point it proposes collapses the line to 1.00 bar. Neither
point is an operating point, so neither error is a measure of quality: the naive
surrogate's power error is dominated by *where* it cheats, not by how well it fits.
Its held-out power R² barely moves across the sweep (0.995 to 0.998), which is the
warning — held-out error on power is the wrong diagnostic for a model that is
asked to decide feasibility on delivery pressure, where R² goes 0.879 → 0.991.

The fast-mode run of the same sweep, with all four budgets, says the same thing
more bluntly: +0.323 MW at 50 samples, +0.015 at 100, −0.025 at 200 and −0.017 at
400, and the 400-sample point is still infeasible (29.0 bar delivered). Four
times the sampling budget does not buy a feasible answer from this surrogate. The
budget was never the binding constraint; the constraint handling is.

That is the honest reading of item 6, and it is why item 6 does not change the
recommendation: the adaptive surrogate, which spends its budget where the
confidence bound is violated instead of spreading it over a Latin hypercube, is
still the only surrogate row that lands feasible.

### Item 7: a branched network, and what the flow split is worth

After the third station the line now forks. Branch A is 90 km of 0.50 m pipe and
feeds delivery point A under a 30 bar contract; branch B is 60 km of 0.55 m and
feeds point B under 27 bar. The decision vector gains a fourth entry — the share
of the 5 MMSCMD that goes down branch A — so the optimiser now chooses how much
gas goes each way: `(r0, r1, r2, split)`. `src/network.py` carries
`simulate_branched()`, `src/optimize.py` carries `optimise_branched()`, and both
rows below are in `results/results.csv`.

The split is a real decision, not a formatting change. Branch A is the longer and
narrower leg, so it costs far more pressure per unit of flow, but starving it
breaks its 30 bar contract while starving B breaks the 27 bar one. At the optimum
**both contracts are active at once**: `[1.685, 1.000, 1.000, 0.330]` delivers
30.00 bar at A and 27.00 bar at B off a fork pressure of 33.83 bar, for 1.9194 MW
and 0.014116 MMSCMD of fuel. Pin the split at 0.50 and the same two contracts need
38.21 bar at the fork — **2.0044 MW, 0.085 MW or 4.4% more compression** — because
the gas is then being pushed down the expensive leg. That 4.4% is what the fourth
decision buys.

Two things this is not. It is not the old problem with an extra column: the
single-line optimum `[1.656, 1.000, 1.000]` is *infeasible* here — at that fork
pressure branch A collapses to 0 bar — so the branched optimum is a different
operating point on a different network, and its 1.919 MW should not be read as a
3.7% regression against 1.851 MW, only as the cost of a second delivery contract.
And the branches carry no line pack worth solving: they are passive at steady
state, so the slow-mode score marches the trunk on the transient and takes the two
branch drops in closed form. The check row confirms the two agree at the fork to
1.0e-6 bar for 0.45 s, which is why the branched search costs 6 ms on the steady
model rather than 119 transient calls.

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

Writes `results/results.csv`, `results/fuel_tradeoff.csv`, `results/budget_sweep.csv`,
`results/budget_sweep.png` and prints the tables above, including the GP's
delivery-pressure predictive interval and the training-budget sweep. Everything is
seeded, so the operating points are stable; wall-clock columns vary with the machine and with load.

## Layout

```
src/network.py       steady-state line model, branched (two-delivery-point) variant, line-pack
                     transient mode, fuel-gas model, constants
src/optimize.py      SLSQP directly on the simulator, power/fuel weighted-sum sweep,
                     SLSQP on the branched network with the flow split as a decision
src/surrogate.py     Latin hypercube sampling, Gaussian-process surrogate with predictive
                     intervals, naive and adaptive (confidence-bound) searches,
                     training-budget sweep and its figure
scripts/run_benchmark.py   runs every method in slow (transient) or fast mode, writes
                     results/results.csv, results/fuel_tradeoff.csv,
                     results/budget_sweep.csv and results/budget_sweep.png
ROADMAP.md           the next twelve weeks of work
```

## Scope

The pressure-drop relation is Weymouth-shaped — proportional to Q² and to D⁻⁵ — and compressor power uses the adiabatic head relation with a lumped efficiency. The coefficients are chosen so the numbers land in a believable range for a 5 MMSCMD line. **They are not calibrated to any real pipeline, and nothing here should be read as an engineering conclusion.** The deliverable is the method and the harness.

## Data

None yet. The network is fully synthetic. When a real problem and dataset arrive, `src/network.py` is the single file that changes.

## Licence

MIT.
