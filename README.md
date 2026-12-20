# pipeline-opt

A small, reproducible benchmark for **surrogate-assisted optimisation on a gas transmission line**.

Three compressor stations sit on a five-pipe line carrying 5 MMSCMD, each running on a compressor map with a surge line and an efficiency island (roadmap item 8). You choose the three pressure ratios. Roadmap item 7 adds a branched variant of the same line: it forks after the third station into two delivery points, so the share of gas that goes each way becomes a fourth decision. You want the lowest total compression power that still delivers 30 bar at the end of the line, without exceeding 85 bar anywhere and without taking any machine inside its surge margin. Every operating point is also scored on the fuel gas its drivers burn, and the power/fuel trade-off is swept explicitly. That is a genuinely constrained nonlinear problem, and it is the shape of problem that shows up in pipeline optimisation literature.

This repo is a **scaffold and a benchmark**, not a study of any real pipeline. See *Scope* below.

---

## Results

**Slow mode is the default.** Every method now runs against the transient line-pack solver, where one call costs about 0.5 s instead of microseconds. `python scripts/run_benchmark.py` reproduces this table; the budget is 100 calls because 200 calls at half a second each puts a single run past six minutes. One full run takes about three and a half minutes (212 s on the machine that produced this table).

| Method | Power (MW) | Fuel gas (MMSCMD) | Delivery (bar) | Peak (bar) | Feasible | Simulator calls | Wall clock (s) |
|---|---:|---:|---:|---:|:---:|---:|---:|
| SLSQP directly on simulator | **1.976** | 0.01398 | 30.00 | 75.9 | yes | 90 | 45.0 |
| Naive GP surrogate + SLSQP (n=100) | 1.848 | 0.01312 | 1.00 | 50.0 | **no** | 100 | 34.1 |
| GBT surrogate, derivative-free proposal (n=100) | 1.656 | 0.01127 | 1.00 | 70.3 | **no** | 100 | 34.2 |
| Adaptive GP surrogate + SLSQP (n=100) | 1.988 | 0.01405 | 30.46 | 75.9 | yes | 100 | 43.3 |
| Random search, same budget (n=100) | 2.374 | 0.01621 | 36.76 | 72.2 | yes | 100 | 36.2 |
| Fuel-optimal end of the trade-off curve (w=1.0) | 2.003 | 0.01392 | 30.00 | 74.1 | yes | 1 | 0.51 |
| Transient line-pack at the SLSQP optimum (check) | 1.976 | 0.01398 | 30.00 | 75.9 | yes | 1 | 0.48 |
| Branched network + flow split, SLSQP | 2.077 | 0.01465 | 30.00 (A) / 27.00 (B) | 75.9 | yes | 119 | 0.007 |
| Branched network, split fixed at 0.50, SLSQP | 2.198 | 0.01545 | 30.00 (A) / 35.04 (B) | 75.9 | yes | 122 | 0.008 |
| Branched transient trunk at that optimum (check) | 2.077 | 0.01465 | 30.00 (A) / 27.00 (B) | 75.9 | yes | 1 | 0.48 |

Surrogate fit on held-out data at n=100, on the same sample and the same 80/20 split: the GP gets R² = 0.995 for power, 0.971 for delivery pressure, 0.948 for peak pressure; gradient-boosted trees get 0.954 / 0.969 / 0.898. Mean held-out absolute error: GP 0.037 MW, 3.27 bar, 1.15 bar; trees 0.151 MW, 3.89 bar, 1.67 bar. The GP's nominal 90% interval on delivery pressure covers 85% of the held-out points at a mean half-width of 4.81 bar.

The training-budget sweep (item 6) adds one row per budget to `results/results.csv` and writes the full curve to `results/budget_sweep.csv` and `results/budget_sweep.png`; it is read off in its own section below. The demand sweep (item 9) adds three rows, one per throughput, to `results/results.csv` and writes the full table to `results/demand_sweep.csv`; it is read off below too.

Fast mode is still there for method development: `python scripts/run_benchmark.py --fast` runs the same methods on the analytic steady model with the 200-call budget.

| Method | Power (MW) | Fuel gas (MMSCMD) | Delivery (bar) | Peak (bar) | Feasible | Simulator calls | Wall clock (s) |
|---|---:|---:|---:|---:|:---:|---:|---:|
| SLSQP directly on simulator | **1.976** | 0.01398 | 30.00 | 75.9 | yes | 90 | 0.008 |
| Naive GP surrogate + SLSQP (n=200) | 0.777 | 0.00518 | 0.00 | 50.0 | **no** | 200 | 0.119 |
| GBT surrogate, derivative-free proposal (n=200) | 2.025 | 0.01363 | 20.58 | 68.4 | **no** | 200 | 0.69 |
| Adaptive GP surrogate + SLSQP (n=200) | 1.976 | 0.01398 | 30.00 | 75.9 | yes | 200 | 1.89 |
| Random search, same budget (n=200) | 2.330 | 0.01593 | 33.92 | 72.5 | yes | 200 | 0.005 |
| Fuel-optimal end of the trade-off curve (w=1.0) | 2.003 | 0.01392 | 30.00 | 74.1 | yes | 1 | 0.00 |

Fast-mode R² at n=200: GP 1.000 power, 0.992 delivery, 0.996 peak; trees 0.961 / 0.968 / 0.990. Held-out MAE: GP 0.010 MW, 1.74 bar, 0.51 bar; trees 0.115 MW, 3.21 bar, 0.62 bar. The 90% delivery interval covers 82% of the held-out points at a mean half-width of 3.11 bar.

### Three things worth reading off the tables

**1. The naive surrogate still cheats, GP or no GP.** It reports 1.848 MW — better than the true optimum — because it optimises its own error. It asks for a point the model believes delivers 30 bar, and the real line collapses to 1.00 bar with the peak down at 50.0 bar, so the point is not merely infeasible, it is off the end of the line. This is the standard failure mode of surrogate-based optimisation and it is why the final answer must always be scored on the simulator.

**2. In slow mode the adaptive surrogate is now level on wall clock and behind on quality.** 43.3 s against 45.0 s for direct SLSQP, a 4% saving, because it spends a fixed 100 calls while SLSQP now needs 90 — and it pays for the speed: 1.988 MW against 1.976, 0.6% more compression power, 30.46 bar at the delivery point against a 30 bar minimum. The surge cap of item 8 is what changed this. It cut the direct method's call count from 137 to 90, so the surrogate's fixed budget no longer undercuts it by much, and the confidence-bound constraint that closed the gap before now has a smaller box to search in.

**3. The surge cap collapsed the call-count gap between the two modes.** Direct SLSQP needs 90 calls on the transient and 90 on the steady model. Before item 8 it needed 137 against 93: the transient stops on a relative change of 1e-9 per 20 steps, so its pressures carry about a microbar of noise, and SLSQP spent iterations re-confirming a direction along a fuzzy constraint boundary. The operable box is now 0.6 of a ratio unit wide instead of 0.8, which is enough that the extra iterations no longer appear. Feasibility is still judged to 1e-5 bar in both models (`PRESSURE_TOL`), because the two solvers disagree by 1.2e-6 bar at a converged point and without a tolerance the flag flips on that disagreement; the returned optimum is unchanged to four decimal places.

### The third objective: fuel gas, and why its curve is nearly flat

Fuel gas is the gas the compressor drivers burn, and it is a separate objective from
compression power: `fuel = power / (LHV x eta)`, with the driver's thermal efficiency at
0.36 at its design ratio of 1.35 and falling quadratically above that, where the turbine
runs off-design. At the optimum the three stations burn 0.01398 MMSCMD between them, 0.28%
of the 5 MMSCMD throughput. `results/fuel_tradeoff.csv` holds the whole curve.

Sweeping a weighted sum from pure power (w=0) to pure fuel (w=1) gives a truncated front.
Weights 0.0 to 0.6 all land on the power optimum, `[1.620, 1.036, 1.000]`, because that
point is already sitting on the surge cap of item 8 and there is no cheaper place to be.
At w=1 the solver moves to `[1.587, 1.074, 1.000]`: **1.34% more power (2.003 against 1.976
MW) to burn 0.38% less gas (0.013922 against 0.013975 MMSCMD)**, giving up 1.8 bar of peak
pressure to do it. That is the answer the item asks for, and it is not the answer one might
expect: on this network fuel is not an independent axis. Fuel is power divided by a driver
efficiency that only spans 0.30-0.36 across the whole envelope, while feasible power spans
far more, so the two objectives are near-collinear and minimising one nearly minimises the
other. A turbine map with a real part-load penalty, or electric drives mixed with gas
drives, is what would open the front out; neither is in this model.

The fuel column still earns its place, because it prices each method's suboptimality in gas
as well as in megawatts. The adaptive surrogate burns 0.6% more fuel than direct SLSQP
(0.014053 against 0.013975 MMSCMD) for its 0.6% power penalty, random search burns 16% more,
and the naive surrogate's apparently excellent 0.013121 MMSCMD is the same cheat as its
1.848 MW: it is the point where the line collapses to 1 bar.

### Item 4: a Gaussian process, and what its intervals actually say

The MLP is gone. `src/surrogate.py` now fits a Gaussian process — constant x RBF
plus a white-noise kernel, standardised inputs and targets — so every prediction
carries a standard deviation. Held-out fit in slow mode is R² = 0.995 power, 0.971
delivery, 0.948 peak. Peak pressure is still the weakest target, which is the
weakness item 8 was written for: the surge cap now limits how far up the peak can
go, and the model still tracks it worst.

The intervals are the point of the item, and they are not flattering. At a nominal
90%, the delivery-pressure interval covers 85% of the held-out fold in slow mode
(82% in fast mode) at a mean half-width of 4.81 bar. It is honest about its width
and slightly too narrow in its coverage — the usual result when the same 80 points
both fit the kernel hyperparameters and then judge them, and no correction is
applied here.

At the operating point the naive surrogate actually returns, the GP predicts
delivery 3.90 +/- 21.25 bar and the simulator delivers 1.00 bar. The interval
covers the truth only because it is 21 bar wide against a 30 bar floor: the model
is saying, in the one place where a decision has to be made, that it has no idea.
The corner the optimiser walks into is outside the training distribution, and a
GP's interval there is computed from a kernel that has never seen the region. A
high R² on random samples says nothing about that corner. The final answer still
has to be scored on the simulator.

Where the interval does earn its place is the adaptive search, which now constrains
on `mu - 1.645 sigma >= 30` for delivery and `mu + 1.645 sigma <= 85` for peak
instead of a hand-tuned margin. An unexplored corner becomes infeasible by
construction, and the slow-mode result is 1.988 MW at 100 calls — feasible, 0.6%
above the direct optimum of 1.976 MW, and the only surrogate row that does not
collapse the line. The margin was never a number anyone could defend; the standard
deviation is at least the model's own.

### Item 5: a second surrogate — gradient-boosted trees

`src/surrogate.py` now carries a second model, `GBTSurrogate`: one
`GradientBoostingRegressor` per target (400 trees, depth 3, learning rate 0.05),
fitted on exactly the same Latin-hypercube sample, with the same seed and the same
80/20 split as the GP, so the two held-out errors are measured on identical points.
Both rows are in the table above and the benchmark prints the comparison.

**On held-out error the GP wins on the two targets the optimiser feels, and ties on delivery.** At n=100 the trees get R² = 0.954 power, 0.969 delivery, 0.898 peak against the GP's 0.995 / 0.971 / 0.948. In bars and megawatts, the trees are four times as wrong on power (MAE 0.151 vs 0.037 MW), one and a half times as wrong on peak pressure (1.67 vs 1.15 bar) and level on delivery pressure (3.89 vs 3.27 bar). The fast-mode run at n=200 says the same thing, and separates delivery too (3.21 vs 1.74 bar).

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
30.28 bar of delivery at the point they choose; the simulator delivers 1.00 bar. The
reported 1.656 MW and 0.01127 MMSCMD are not a better optimum, they are the same
cheat: a model that is over-confident exactly where the constraint bites, with no
interval to warn anyone. The trees are not even cheaper to fit here: 0.39 s against
0.05 s for the GP, whose kernel is nearly free at 80 points and three inputs. They
need no kernel hyperparameters, and that is all they buy — at the price of the
calibrated statement of uncertainty that made the surrogate usable at all.

### Item 6: the training budget — power error against cost

`src/surrogate.py` now carries `budget_sweep_point()` and `plot_budget_sweep()`,
and `scripts/run_benchmark.py` runs the sweep on whichever simulator the run uses.
Each point fits the GP on a Latin-hypercube sample of the stated size, optimises
the surrogate exactly as the naive row does, and scores the point it chose on the
simulator. The error is measured against the power at the **direct** optimum
(1.9763 MW) on the same backend, so the curve says how much power a cheaper
sample costs, not how one surrogate compares with another. Cost is the simulator
calls the sample took and the wall clock they burned.

The slow-mode budget is 100 calls, so the transient sweep covers the two budgets
that fit inside one run; the full 50/100/200/400 sweep runs in fast mode.

| Budget (calls) | Power (MW) | Error vs direct (MW) | Delivery (bar) | Peak (bar) | Feasible | Held-out R² power | Sample cost (s) | Fit (s) |
|---|---:|---:|---:|---:|:---:|---:|---:|---:|
| 50 | 1.775 | −0.201 (−10.2%) | 18.97 | 73.2 | **no** | 0.993 | 15.7 | 0.05 |
| 100 | 1.848 | −0.128 (−6.5%) | 1.00 | 50.0 | **no** | 0.995 | 33.9 | 0.05 |

**The curve does not converge, and every error has the wrong sign.** At 50 calls the
surrogate reports 1.775 MW — 0.20 MW cheaper than the true optimum — by proposing a
point that delivers 19.0 bar against a 30 bar minimum. At 100 calls it reports
1.848 MW, 0.13 MW cheaper, and the point it proposes collapses the line to 1.00 bar.
Neither point is an operating point, so neither error is a measure of quality: the
naive surrogate's power error is dominated by *where* it cheats, not by how well it
fits. Its held-out power R² barely moves across the sweep (0.993 to 0.995), which is
the warning — held-out error on power is the wrong diagnostic for a model that is
asked to decide feasibility on delivery pressure, where R² goes 0.556 → 0.971.

The fast-mode run of the same sweep, with all four budgets, says the same thing
more bluntly: −0.198 MW at 50 samples, −0.128 at 100, −1.199 at 200 and +0.017 at
400, and the 400-sample point is still infeasible (29.7 bar delivered). Four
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
**both contracts are active at once**: `[1.620, 1.066, 1.000, 0.330]` delivers
30.00 bar at A and 27.00 bar at B off a fork pressure of 33.83 bar, for 2.0769 MW
and 0.014645 MMSCMD of fuel. Pin the split at 0.50 and the same two contracts need
38.21 bar at the fork — **2.1982 MW, 0.121 MW or 5.8% more compression** — because
the gas is then being pushed down the expensive leg. That 5.8% is what the fourth
decision buys.

Two things this is not. It is not the old problem with an extra column: the
single-line optimum `[1.620, 1.036, 1.000]` is *infeasible* here — at that fork
pressure branch A collapses to 18.5 bar and B to 25.9 bar — so the branched optimum
is a different operating point on a different network, and its 2.077 MW should not
be read as a 5.1% regression against 1.976 MW, only as the cost of a second delivery
contract. And the branches carry no line pack worth solving: they are passive at
steady state, so the slow-mode score marches the trunk on the transient and takes
the two branch drops in closed form. The check row confirms the two agree at the
fork to 1.0e-6 bar for 0.48 s, which is why the branched search costs 8 ms on the
steady model rather than 119 transient calls.

### Item 8: a compressor map, and the surge margin it imposes

A station used to be a pure ratio: any head was available at `POWER_COEF * Q *
(r^HEAD_EXP - 1)`, with the machine's efficiency folded into the constant. Item 8
puts a map under it, in `src/network.py`, with the two features that change an
answer:

* **The surge line.** A centrifugal stage surges below a minimum flow for its head.
  The line rises with flow, `r_surge(Q) = 1.75 (Q/5)^0.20`, and the model keeps a
  fractional margin below it, `SM = r_surge(Q)/r - 1 >= 0.08`. At the benchmark's
  fixed 5 MMSCMD that collapses to a constant ratio cap of **1.620**, which is the
  operable envelope: `OPERATING_RATIO_BOUNDS = (1.0, 1.620)`. The flow dependence is
  written out in full because item 9 sweeps demand, and then it stops being constant.
* **The efficiency island.** Isentropic efficiency peaks at 0.82 at a ratio of 1.30
  and falls off as `0.35 (r - 1.30)^2`, so a station pushed off design costs more
  shaft power for the same head. At the design point the factor is exactly 1.0, so
  the map reduces to the old relation there and the numbers move only where an
  operating point leaves the island.

The margin is enforced as a bound rather than as a third SLSQP constraint, and that
is a deliberate choice: at fixed throughput the surge line *is* a ratio cap, so the
margin is exactly a bound, and a bound costs the optimiser no simulator calls where
a constraint would cost one per evaluation of every point it visits. `simulate()`,
`simulate_transient()` and `simulate_branched()` each also return the tightest surge
margin in the train and flag a violation below 8%, so any caller that steps outside
the envelope is told, rather than silently scored.

The map changes the optimum rather than decorating it. The unconstrained optimum
loaded station 1 with `r0 = 1.656`; the cap holds it at `1.620` — the margin is
binding, at exactly 8.0% — and the boost it cannot take moves to station 2
(`r1 = 1.036`). The cost is **1.976 MW against 1.851 MW, 6.8% more compression**, and
the gain is a lower peak (75.9 bar against 77.8) and a tighter search: direct SLSQP
now converges in 90 calls instead of 137, because the box it searches is smaller.
Every other row moved with it — the branched optimum is 2.077 MW against 1.919, and
the fuel-optimal point 2.003 against 1.874.

One consequence is worth stating plainly: the cap sits below the point where power
and fuel trade off, so the trade-off curve is truncated. Weights 0.0 to 0.6 all sit
at the capped power optimum and only 0.8 and 1.0 move off it. That is the map doing
its job, not a regression — but it is why `results/fuel_tradeoff.csv` now holds four
identical rows.

### Item 9: demand, and how the optimum moves with it

Everything above runs at one throughput, 5 MMSCMD. Item 9 asks what happens at
3 and at 7. The answer is not a scaling: demand enters the model in two places
that pull in opposite directions. The pipe drops go as Q², so a higher demand
costs more pressure for the same steel; the surge line goes as Q^0.20, so the
ratio cap that item 8 imposed *loosens* as demand rises — 1.463 at 3 MMSCMD,
1.620 at 5, 1.733 at 7. `simulate()`, `simulate_transient()`, `simulate_branched()`
and `optimise_true()` now all take a `demand_mmscmd`, and `demand_sweep()` in
`src/optimize.py` re-derives the optimum at each demand. The three rows are in
`results/results.csv`; the full table, with the cap and its state, is in
`results/demand_sweep.csv`.

| Demand (MMSCMD) | Power (MW) | Fuel (MMSCMD) | Delivery (bar) | Peak (bar) | Surge cap | r0 | r1 | r2 | Cap state |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:---|
| 3 | 0.208 | 0.00139 | 30.00 | 52.5 | 1.463 | 1.103 | 1.000 | 1.000 | slack (margin 43%) |
| 5 | **1.976** | 0.01398 | 30.00 | 75.9 | 1.620 | 1.620 | 1.036 | 1.000 | binding at r0 |
| 7 | 6.591 | 0.04957 | 30.00 | 77.1 | 1.733 | 1.733 | 1.733 | 1.112 | binding at r0 and r1 |

The ratios move for both reasons. At 3 MMSCMD the line needs very little boost
and the surge cap is nowhere near it — one station at 1.103 and the other two at
their 1.000 floor deliver the contract with a 43% margin, so item 8's map is not
the binding physics at low demand. At 5 MMSCMD the cap is exactly what stops the
optimum, at 8.0% margin, and the boost it cannot take moves to station 2
(1.036). At 7 MMSCMD the first *two* stations sit on the raised cap of 1.733 and
the third has to carry the rest at 1.112, because the pressure drop has grown
faster than the cap did.

Power per MMSCMD rises 0.069 → 0.395 → 0.942 MW, a factor of 13.6 across the
sweep, while total power rises 0.208 → 1.976 → 6.591 MW (31.6×). So the last two
MMSCMD cost 4.6 MW against the first five's 2.0 MW: a line sized for 5 cannot be
asked for 7 without paying roughly 3.3× the compression. Fuel per MMSCMD rises
slightly faster still (0.046% → 0.279% → 0.708% of throughput) because at 1.733
the drivers sit past the 1.35 design knee, where thermal efficiency has fallen
from 0.36 to about 0.32. That is the item 3 trade-off reappearing as a function
of demand rather than of weighting.

Two caveats on the numbers. At 7 MMSCMD only 0.15% of the operable envelope is
feasible — the line is close to its MAOP and the collapse region is large — so
the sweep optimises from the cheapest few of a short random scan as well as from
the previous scenario's optimum, and keeps the best feasible result; a single
continuation start walks down into the collapse, where power is zero and the
contract is broken. The sweep is stable across seeds (checked at eight), and its
5 MMSCMD row reproduces the design point exactly, which is the check that making
demand a parameter did not move the baseline.

### The honest caveat

Direct SLSQP still wins on solution quality, and here it also wins on cost: with the surge cap in place it needs 90 calls, fewer than the 100-call budget every surrogate row is given, so no surrogate can undercut it. What slow mode shows is narrower than "surrogates pay": at this problem size a surrogate pays back its sampling budget only if the direct method needs several times more calls than the surrogate's fixed budget, and here it needs fewer. The 200-call fast-mode run is dominated by surrogate training time (1.9 s), not simulation, which is why call count was the only meaningful axis there.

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
python scripts/run_benchmark.py          # slow mode, ~3.5 min, writes results/results.csv
python scripts/run_benchmark.py --fast   # steady model, ~5 s
```

Writes `results/results.csv`, `results/fuel_tradeoff.csv`, `results/budget_sweep.csv`,
`results/budget_sweep.png` and `results/demand_sweep.csv`, and prints the tables
above, including the GP's delivery-pressure predictive interval, the
training-budget sweep and the demand sweep. Everything is seeded, so the
operating points are stable; wall-clock columns vary with the machine and with
load.

## Layout

```
src/network.py       steady-state line model, branched (two-delivery-point) variant, line-pack
                     transient mode, fuel-gas model, compressor map (surge line and
                     efficiency island), constants
src/optimize.py      SLSQP directly on the simulator, power/fuel weighted-sum sweep,
                     SLSQP on the branched network with the flow split as a decision,
                     demand sweep (3, 5, 7 MMSCMD)
src/surrogate.py     Latin hypercube sampling, Gaussian-process surrogate with predictive
                     intervals, naive and adaptive (confidence-bound) searches,
                     training-budget sweep and its figure
scripts/run_benchmark.py   runs every method in slow (transient) or fast mode, writes
                     results/results.csv, results/fuel_tradeoff.csv,
                     results/budget_sweep.csv, results/budget_sweep.png and
                     results/demand_sweep.csv
ROADMAP.md           the next twelve weeks of work
```

## Scope

The pressure-drop relation is Weymouth-shaped — proportional to Q² and to D⁻⁵ — and compressor power uses the adiabatic head relation with a lumped efficiency, now divided by an isentropic efficiency from the station map. The coefficients are chosen so the numbers land in a believable range for a 5 MMSCMD line. **They are not calibrated to any real pipeline, and nothing here should be read as an engineering conclusion.** The deliverable is the method and the harness.

## Data

None yet. The network is fully synthetic. When a real problem and dataset arrive, `src/network.py` is the single file that changes.

## Licence

MIT.
