"""Surrogate-assisted optimisation.

Sample the ratio space with a Latin hypercube, fit a small regressor to
predict (delivery pressure, peak pressure, power), then optimise the cheap
surrogate instead of the simulator. The surrogate's answer is then scored on
the real simulator -- that last step is the only number worth reporting.
"""

from __future__ import annotations

import time

import numpy as np
from scipy.optimize import minimize
from scipy.stats import qmc
from sklearn.compose import TransformedTargetRegressor
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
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


def fit_surrogate(X, y, seed: int = 0):
    # Targets span very different ranges (delivery ~0-60 bar, power ~0-10 MW),
    # so scale them too -- an unscaled multi-output MLP trains poorly.
    model = TransformedTargetRegressor(
        regressor=make_pipeline(
            StandardScaler(),
            MLPRegressor(
                hidden_layer_sizes=(64, 64),
                activation="tanh",
                max_iter=6000,
                tol=1e-6,
                random_state=seed,
            ),
        ),
        transformer=StandardScaler(),
    )
    model.fit(X, y)
    return model


def optimise_surrogate(n_samples: int = 200, seed: int = 0, sim=simulate):
    t0 = time.perf_counter()
    X, y = build_dataset(n_samples, seed=seed, sim=sim)
    t_data = time.perf_counter() - t0

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=seed)
    model = fit_surrogate(X_tr, y_tr, seed=seed)
    r2 = {name: float(r2_score(y_te[:, i], model.predict(X_te)[:, i])) for i, name in enumerate(TARGETS)}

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
    return {
        "method": f"Surrogate + SLSQP (n={n_samples})",
        "ratios": result.x,
        "power_mw": true.power_mw,
        "delivery_bar": true.delivery_bar,
        "max_pressure_bar": true.max_pressure_bar,
        "feasible": bool(true.feasible and result.success),
        "simulator_calls": n_samples,
        "wall_time_s": t_data + t_opt,
        "detail": f"surrogate R2: " + ", ".join(f"{k}={v:.3f}" for k, v in r2.items()),
        "surrogate_r2": r2,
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


def optimise_surrogate_adaptive(n_init: int = 40, rounds: int = 8, per_round: int = 19,
                                margin: float = 6.0, seed: int = 0, sim=simulate):
    """Surrogate with a safety margin and local resampling.

    The naive surrogate above optimises its own error: it happily returns a
    point the model believes delivers 30 bar while the simulator delivers 5.
    Here we ask for extra delivery headroom, score the answer on the real
    simulator each round, tighten the margin as confidence grows, and add
    local samples around the proposed point so the model improves exactly
    where the optimiser keeps going.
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

        res = minimize(
            lambda r: predicted(r)[2],
            start,
            method="SLSQP",
            bounds=[RATIO_BOUNDS] * N_RATIOS,
            constraints=[
                {"type": "ineq", "fun": lambda r: predicted(r)[0] - (MIN_DELIVERY_BAR + margin)},
                {"type": "ineq", "fun": lambda r: MAOP_BAR - predicted(r)[1]},
            ],
            options={"maxiter": 200, "ftol": 1e-9},
        )

        true = sim(res.x)
        calls += 1
        if true.feasible and (best is None or true.power_mw < best.power_mw):
            best, best_x = true, res.x.copy()
            margin = max(margin * 0.5, 1.0)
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
        "detail": f"{rounds} rounds, margin tightened to {margin:.2f} bar",
    }
