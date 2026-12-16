"""Surrogate-assisted optimisation.

Sample the ratio space with a Latin hypercube, fit a Gaussian process to
predict (delivery pressure, peak pressure, power), then optimise the cheap
surrogate instead of the simulator. The surrogate's answer is then scored on
the real simulator -- that last step is the only number worth reporting.

The GP replaces the MLP of item 4 of the roadmap. Unlike the MLP it returns a
predictive standard deviation per target, so every delivery-pressure prediction
carries an interval, and the interval is what the peak-pressure weakness can be
read against: a wide interval is the model saying it does not know.
"""

from __future__ import annotations

import time

import numpy as np
from scipy.optimize import minimize
from scipy.stats import qmc
from scipy.stats import norm
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from .network import (
    MAOP_BAR,
    MIN_DELIVERY_BAR,
    RATIO_BOUNDS,
    STATION_PIPE_INDEX,
    simulate,
)

N_RATIOS = len(STATION_PIPE_INDEX)
TARGETS = ("delivery_bar", "max_pressure_bar", "power_mw")


def _evaluate(ratios, sim=simulate) -> list[float]:
    r = sim(ratios)
    return [r.delivery_bar, r.max_pressure_bar, r.power_mw]


def build_dataset(n_samples: int, seed: int = 0, sim=simulate):
    sampler = qmc.LatinHypercube(d=N_RATIOS, seed=seed)
    X = qmc.scale(sampler.random(n_samples), *RATIO_BOUNDS)
    y = np.array([_evaluate(row, sim) for row in X])
    return X, y


PI_LEVEL = 0.90          # nominal coverage of the reported intervals


class GPSurrogate:
    """Multi-output Gaussian process with per-target predictive intervals.

    Inputs and targets are standardised by hand so that a single
    `predict(..., return_std=True)` call gives an interval in bar for
    delivery pressure, bar for peak pressure and MW for power. The
    WhiteKernel absorbs the ~microbar solver noise the transient carries.
    """

    def __init__(self, seed: int = 0, n_restarts: int = 1):
        self.scaler_x = StandardScaler()
        self.scaler_y = StandardScaler()
        self.gp = GaussianProcessRegressor(
            kernel=(
                ConstantKernel(1.0, (1e-2, 1e2))
                * RBF(np.full(N_RATIOS, 0.5), (1e-2, 1e3))
                + WhiteKernel(1e-4, (1e-9, 1e-1))
            ),
            normalize_y=False,
            n_restarts_optimizer=n_restarts,
            random_state=seed,
        )

    def fit(self, X, y):
        self.scaler_x.fit(X)
        self.scaler_y.fit(y)
        self.gp.fit(self.scaler_x.transform(X), self.scaler_y.transform(y))
        return self

    def predict(self, X, return_std: bool = False):
        Xs = self.scaler_x.transform(np.atleast_2d(np.asarray(X, dtype=float)))
        if not return_std:
            return self.scaler_y.inverse_transform(self.gp.predict(Xs))
        mean, std = self.gp.predict(Xs, return_std=True)
        # The GP is fitted on standardised targets, so the standard deviation
        # must be rescaled by the same factor before it means anything in bar.
        return self.scaler_y.inverse_transform(mean), std * self.scaler_y.scale_


def fit_surrogate(X, y, seed: int = 0):
    return GPSurrogate(seed=seed).fit(X, y)


def interval_half_width(std, level: float = PI_LEVEL):
    """Two-sided normal interval half-width for a nominal coverage `level`."""
    return norm.ppf(0.5 + 0.5 * level) * std


class GBTSurrogate:
    """Gradient-boosted regression trees -- one ensemble per target.

    Item 5 of the roadmap: the second surrogate. Trees split the ratio space
    into boxes and fit a constant in each, so they capture the sharp
    nonlinearity in the pressure relations that the GP's smooth RBF kernel has
    to average over. What they do not give is a predictive standard deviation,
    so there is no interval to put on delivery pressure and no confidence-bound
    margin to optimise against -- `predict(..., return_std=True)` refuses rather
    than returning a fake zero. That absence is part of the comparison.
    """

    def __init__(self, seed: int = 0, n_estimators: int = 400,
                 learning_rate: float = 0.05, max_depth: int = 3,
                 subsample: float = 0.9):
        self.seed = seed
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.subsample = subsample
        self.models: list[GradientBoostingRegressor] = []

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        self.models = [
            GradientBoostingRegressor(
                n_estimators=self.n_estimators,
                learning_rate=self.learning_rate,
                max_depth=self.max_depth,
                subsample=self.subsample,
                random_state=self.seed,
            ).fit(X, y[:, i])
            for i in range(y.shape[1])
        ]
        return self

    def predict(self, X, return_std: bool = False):
        X = np.atleast_2d(np.asarray(X, dtype=float))
        mean = np.column_stack([m.predict(X) for m in self.models])
        if not return_std:
            return mean
        raise NotImplementedError(
            "a tree ensemble has no closed-form predictive variance; "
            "use the GP when an interval is needed"
        )


def fit_gbt(X, y, seed: int = 0):
    return GBTSurrogate(seed=seed).fit(X, y)


def heldout_metrics(mu_te, y_te) -> dict:
    """Per-target held-out R2 and MAE -- the numbers item 5 compares on."""
    return {
        name: {
            "r2": float(r2_score(y_te[:, i], mu_te[:, i])),
            "mae": float(np.mean(np.abs(y_te[:, i] - mu_te[:, i]))),
        }
        for i, name in enumerate(TARGETS)
    }


def optimise_surrogate(n_samples: int = 200, seed: int = 0, sim=simulate):
    t0 = time.perf_counter()
    X, y = build_dataset(n_samples, seed=seed, sim=sim)
    t_data = time.perf_counter() - t0

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=seed)
    model = fit_surrogate(X_tr, y_tr, seed=seed)
    mu_te, sd_te = model.predict(X_te, return_std=True)
    heldout = heldout_metrics(mu_te, y_te)
    r2 = {name: heldout[name]["r2"] for name in TARGETS}

    # Item 4: predictive intervals on delivery pressure, the target whose R2
    # was worst under the MLP. Coverage is measured on the held-out fold; the
    # width is the mean 90% half-width in bar, and it is reported next to the
    # simulator's own answer so the interval can be judged, not trusted.
    half_te = interval_half_width(sd_te[:, 0])
    covered = (y_te[:, 0] >= mu_te[:, 0] - half_te) & (y_te[:, 0] <= mu_te[:, 0] + half_te)
    pi = {
        "level": PI_LEVEL,
        "coverage": float(np.mean(covered)),
        "half_width_bar": float(np.mean(half_te)),
        "n_test": int(len(y_te)),
    }

    def predicted(ratios):
        return model.predict(np.asarray(ratios, dtype=float).reshape(1, -1))[0]

    def objective(ratios):
        return predicted(ratios)[2]

    def delivery_constraint(ratios):
        return predicted(ratios)[0] - MIN_DELIVERY_BAR

    def maop_constraint(ratios):
        return MAOP_BAR - predicted(ratios)[1]

    # Start from the best sampled point so the surrogate search begins inside
    # the feasible region rather than from an arbitrary corner.
    best = int(np.argmin(y[:, 2]))
    t1 = time.perf_counter()
    result = minimize(
        objective,
        X[best],
        method="SLSQP",
        bounds=[RATIO_BOUNDS] * N_RATIOS,
        constraints=[
            {"type": "ineq", "fun": delivery_constraint},
            {"type": "ineq", "fun": maop_constraint},
        ],
        options={"maxiter": 200, "ftol": 1e-9},
    )
    t_opt = time.perf_counter() - t1

    true = sim(result.x)

    # The interval at the point the optimiser chose -- the one that decides
    # whether the answer is feasible -- against what the simulator says.
    mu_x, sd_x = model.predict(result.x, return_std=True)
    half_x = float(interval_half_width(sd_x[0, 0]))
    pi["opt_predicted_bar"] = float(mu_x[0, 0])
    pi["opt_half_width_bar"] = half_x
    pi["opt_true_bar"] = float(true.delivery_bar)
    pi["opt_covered"] = bool(abs(true.delivery_bar - mu_x[0, 0]) <= half_x)

    return {
        "method": f"GP surrogate + SLSQP (n={n_samples})",
        "ratios": result.x,
        "power_mw": true.power_mw,
        "delivery_bar": true.delivery_bar,
        "max_pressure_bar": true.max_pressure_bar,
        "feasible": bool(true.feasible and result.success),
        "simulator_calls": n_samples,
        "wall_time_s": t_data + t_opt,
        "detail": (
            f"GP R2: " + ", ".join(f"{k}={v:.3f}" for k, v in r2.items())
            + f"; {100 * PI_LEVEL:.0f}% delivery PI on held-out {pi['n_test']}: "
            f"coverage {pi['coverage']:.2f}, half-width {pi['half_width_bar']:.2f} bar"
            + f"; PI at opt {pi['opt_predicted_bar']:.2f} +/- {half_x:.2f} bar, "
            f"simulator {true.delivery_bar:.2f} bar"
        ),
        "surrogate_r2": r2,
        "heldout": heldout,
        "surrogate_kind": "GP",
        "delivery_pi": pi,
    }


def gbt_propose(model, seed: int = 0, n_candidates: int = 20000,
                penalty: float = 10.0):
    """Pick a point for the tree surrogate without asking for a gradient.

    A boosted ensemble is piecewise constant, so the finite-difference gradient
    SLSQP relies on is zero almost everywhere: a gradient search either stalls
    where it starts or drifts to a point the model never meant to recommend.
    Instead: draw a dense candidate cloud, keep the cheapest feasible
    prediction, then polish with Nelder-Mead on a penalised objective. No extra
    simulator calls -- every evaluation is on the surrogate.
    """
    rng = np.random.default_rng(seed)
    C = rng.uniform(*RATIO_BOUNDS, size=(n_candidates, N_RATIOS))
    P = model.predict(C)
    feasible = (P[:, 0] >= MIN_DELIVERY_BAR) & (P[:, 1] <= MAOP_BAR)
    if feasible.any():
        idx = np.flatnonzero(feasible)
        x0 = C[idx[int(np.argmin(P[idx, 2]))]]
    else:
        violation = np.maximum(MIN_DELIVERY_BAR - P[:, 0], 0.0) + np.maximum(
            P[:, 1] - MAOP_BAR, 0.0
        )
        x0 = C[int(np.argmin(violation))]

    def objective(ratios):
        p = model.predict(ratios.reshape(1, -1))[0]
        violation = max(MIN_DELIVERY_BAR - p[0], 0.0) + max(p[1] - MAOP_BAR, 0.0)
        return float(p[2] + penalty * violation)

    start = objective(x0)
    res = minimize(
        objective,
        x0,
        method="Nelder-Mead",
        options={"maxiter": 400, "xatol": 1e-3, "fatol": 1e-6},
    )
    x = np.clip(res.x, *RATIO_BOUNDS)
    if objective(x) > start:
        x = np.asarray(x0, dtype=float)
    return x


def optimise_surrogate_gbt(n_samples: int = 200, seed: int = 0, sim=simulate):
    """Item 5: the same pipeline on gradient-boosted trees instead of the GP.

    Same Latin-hypercube sample, same seed, same 80/20 split as
    `optimise_surrogate`, so the held-out error of the two models is measured
    on identical data and the comparison is like for like. The proposal stage
    differs by necessity: the trees carry no predictive variance to build a
    confidence-bound margin from, and no gradient for SLSQP to follow, so the
    point is chosen by dense sampling plus a derivative-free polish.
    """
    t0 = time.perf_counter()
    X, y = build_dataset(n_samples, seed=seed, sim=sim)
    t_data = time.perf_counter() - t0

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=seed)
    model = fit_gbt(X_tr, y_tr, seed=seed)
    t_fit = time.perf_counter() - t0 - t_data
    heldout = heldout_metrics(model.predict(X_te), y_te)
    r2 = {name: heldout[name]["r2"] for name in TARGETS}

    t1 = time.perf_counter()
    x_opt = gbt_propose(model, seed=seed)
    t_opt = time.perf_counter() - t1

    true = sim(x_opt)
    mu_x = model.predict(x_opt)[0]
    # How far the ensemble's prediction sits from the simulator at the point it
    # chose -- the same reading the GP's interval is judged against, but with no
    # interval around it.
    gap = float(abs(mu_x[0] - true.delivery_bar))

    return {
        "method": f"GBT surrogate (n={n_samples})",
        "ratios": x_opt,
        "power_mw": true.power_mw,
        "delivery_bar": true.delivery_bar,
        "max_pressure_bar": true.max_pressure_bar,
        "feasible": bool(true.feasible),
        "simulator_calls": n_samples,
        "wall_time_s": t_data + t_fit + t_opt,
        "detail": (
            f"GBT R2: " + ", ".join(f"{k}={v:.3f}" for k, v in r2.items())
            + f"; held-out MAE: "
            + ", ".join(f"{k}={v['mae']:.3g}" for k, v in heldout.items())
            + f"; no predictive interval (tree ensemble), derivative-free proposal "
            f"(candidate cloud + Nelder-Mead, {t_opt:.2f} s); predicted delivery at opt "
            f"{mu_x[0]:.2f} bar vs simulator {true.delivery_bar:.2f} bar "
            f"(gap {gap:.2f} bar); fit {t_fit:.2f} s"
        ),
        "surrogate_r2": r2,
        "heldout": heldout,
        "surrogate_kind": "GBT",
    }


def optimise_random_search(n_samples: int = 200, seed: int = 0, sim=simulate):
    """Same simulator budget, no model. The honest control."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    X = rng.uniform(*RATIO_BOUNDS, size=(n_samples, N_RATIOS))

    best = None
    for row in X:
        res = sim(row)
        if not res.feasible:
            continue
        if best is None or res.power_mw < best[1].power_mw:
            best = (row, res)

    elapsed = time.perf_counter() - t0
    if best is None:
        return {
            "method": f"Random search (n={n_samples})",
            "ratios": np.full(N_RATIOS, np.nan),
            "power_mw": float("nan"),
            "delivery_bar": float("nan"),
            "max_pressure_bar": float("nan"),
            "feasible": False,
            "simulator_calls": n_samples,
            "wall_time_s": elapsed,
            "detail": "no feasible sample found",
        }

    row, res = best
    return {
        "method": f"Random search (n={n_samples})",
        "ratios": row,
        "power_mw": res.power_mw,
        "delivery_bar": res.delivery_bar,
        "max_pressure_bar": res.max_pressure_bar,
        "feasible": True,
        "simulator_calls": n_samples,
        "wall_time_s": elapsed,
        "detail": "best feasible of the sample",
    }


def delivery_interval_report(run: dict) -> str | None:
    """One line describing the GP's delivery-pressure interval, for the printout."""
    pi = run.get("delivery_pi")
    if not pi:
        return None
    return (
        f"{100 * pi['level']:.0f}% PI, held-out n={pi['n_test']}: "
        f"coverage {pi['coverage']:.2f} (nominal {pi['level']:.2f}), "
        f"mean half-width {pi['half_width_bar']:.2f} bar; "
        f"at the proposed point {pi['opt_predicted_bar']:.2f} +/- "
        f"{pi['opt_half_width_bar']:.2f} bar vs simulator {pi['opt_true_bar']:.2f} bar "
        f"({'covered' if pi['opt_covered'] else 'not covered'})"
    )


def optimise_surrogate_adaptive(n_init: int = 40, rounds: int = 8, per_round: int = 19,
                                beta: float = 1.645, seed: int = 0, sim=simulate):
    """Surrogate with a confidence-bound margin and local resampling.

    The naive surrogate above optimises its own error: it happily returns a
    point the model believes delivers 30 bar while the simulator delivers 1.
    Here the constraint is the GP's *lower* confidence bound on delivery
    pressure, `mu - beta * sd`, so a point the model is unsure about is treated
    as infeasible rather than feasible-on-average; peak pressure is bounded the
    same way from above. That is the interval from item 4 doing work: the
    margin is no longer a hand-tuned constant, it is the model's own standard
    deviation, wide in unexplored corners and narrow where the samples are.
    Each round is scored on the real simulator and sampled locally around the
    proposal, so the model improves exactly where the optimiser keeps going.
    """
    t0 = time.perf_counter()
    X, y = build_dataset(n_init, seed=seed, sim=sim)
    calls = n_init
    best = None
    best_x = None
    start = X[int(np.argmin(y[:, 2]))]

    for k in range(rounds):
        model = fit_surrogate(X, y, seed=seed + k)

        def predicted(ratios):
            return model.predict(np.asarray(ratios, dtype=float).reshape(1, -1))[0]

        def bounds_at(ratios):
            mu, sd = model.predict(np.asarray(ratios, dtype=float).reshape(1, -1), return_std=True)
            return mu[0], sd[0]

        def delivery_lcb(ratios):
            mu, sd = bounds_at(ratios)
            return mu[0] - beta * sd[0] - MIN_DELIVERY_BAR

        def maop_ucb(ratios):
            mu, sd = bounds_at(ratios)
            return MAOP_BAR - (mu[1] + beta * sd[1])

        res = minimize(
            lambda r: predicted(r)[2],
            start,
            method="SLSQP",
            bounds=[RATIO_BOUNDS] * N_RATIOS,
            constraints=[
                {"type": "ineq", "fun": delivery_lcb},
                {"type": "ineq", "fun": maop_ucb},
            ],
            options={"maxiter": 200, "ftol": 1e-9},
        )

        true = sim(res.x)
        calls += 1
        if true.feasible and (best is None or true.power_mw < best.power_mw):
            best, best_x = true, res.x.copy()
        start = res.x

        rng = np.random.default_rng(seed + 100 + k)
        scale = 0.08 * (RATIO_BOUNDS[1] - RATIO_BOUNDS[0]) * (0.75 ** k)
        new_X = np.clip(res.x + rng.normal(0.0, scale, size=(per_round, N_RATIOS)), *RATIO_BOUNDS)
        new_y = np.array([_evaluate(row, sim) for row in new_X])
        calls += per_round
        X = np.vstack([X, new_X])
        y = np.vstack([y, new_y])

    elapsed = time.perf_counter() - t0
    if best is None:
        return {
            "method": f"Adaptive surrogate (n={calls})",
            "ratios": best_x if best_x is not None else np.full(N_RATIOS, np.nan),
            "power_mw": float("nan"),
            "delivery_bar": float("nan"),
            "max_pressure_bar": float("nan"),
            "feasible": False,
            "simulator_calls": calls,
            "wall_time_s": elapsed,
            "detail": "no feasible point found within budget",
        }

    return {
        "method": f"Adaptive surrogate (n={calls})",
        "ratios": best_x,
        "power_mw": best.power_mw,
        "delivery_bar": best.delivery_bar,
        "max_pressure_bar": best.max_pressure_bar,
        "feasible": True,
        "simulator_calls": calls,
        "wall_time_s": elapsed,
        "detail": f"{rounds} rounds, delivery LCB / peak UCB at {beta:.3f} sigma",
    }
