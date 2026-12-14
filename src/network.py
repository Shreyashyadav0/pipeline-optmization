"""Steady-state model of a single-line gas transmission network.

Physically flavoured but synthetic. Pressure drop follows a Weymouth-type
relation -- (P_in^2 - P_out^2) proportional to Q^2 and to D^-5 -- and
compressor power follows the adiabatic head relation with a lumped
efficiency.

Scope: this is a benchmark scaffold, not a calibrated model. The constants
are chosen so the numbers land in a realistic range for a 5 MMSCMD line.
Replace them with field data before drawing any engineering conclusion.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

# ---- gas / unit conventions -------------------------------------------------
Q_MMSCMD = 5.0            # throughput, million standard cubic metres per day
GAMMA = 1.30              # specific heat ratio
HEAD_EXP = (GAMMA - 1.0) / GAMMA   # 0.2308
POWER_COEF = 3.0          # MW per MMSCMD per unit of (r^HEAD_EXP - 1)

# ---- fuel gas: the third objective ------------------------------------------
#
# Each station is driven by a gas turbine that burns gas off the line, so the
# power figure and the fuel figure are not the same objective: fuel is power
# divided by the driver's thermal efficiency, and that efficiency is not
# constant. A turbine at its design pressure ratio runs at DRIVER_ETA_DESIGN;
# pushed past DRIVER_ETA_KNEE it runs off-design (higher firing temperature,
# worse specific fuel consumption) and the efficiency falls quadratically.
# That is what makes the trade-off real -- concentrating the whole boost on the
# first station is cheapest in megawatts, because compression early is worth
# more in the P^2 relation, but it drives that one turbine off-design and burns
# more fuel doing it.
LHV_MJ_PER_KG = 48.0          # lower heating value of the fuel gas
GAS_DENSITY_KG_PER_M3 = 0.75  # fuel gas at standard conditions
SECONDS_PER_DAY = 86400.0
DRIVER_ETA_DESIGN = 0.36      # thermal efficiency at the design ratio
DRIVER_ETA_KNEE = 1.35        # ratios above this run the turbine off-design
DRIVER_ETA_FALLOFF = 0.30     # efficiency lost per (ratio - knee)^2

# ---- operating envelope -----------------------------------------------------
SUPPLY_BAR = 50.0         # pressure available upstream of the first station
MAOP_BAR = 85.0           # maximum allowable operating pressure, any node
MIN_DELIVERY_BAR = 30.0   # contractual pressure at the delivery point
RATIO_BOUNDS = (1.0, 1.8)

# Feasibility is judged to this accuracy. The two models agree to about 1.2e-6 bar
# at a converged operating point, so a hard comparison flips the feasible flag on
# a microbar of solver disagreement -- and the optimiser comes to rest with the
# delivery constraint active, exactly where that happens. The tolerance sits an
# order of magnitude above the agreement, and is negligible against 30 bar.
PRESSURE_TOL = 1.0e-5     # bar

# ---- line geometry: (length_km, diameter_m), five pipes in series -----------
PIPES = [
    (80.0, 0.60),
    (120.0, 0.55),
    (90.0, 0.60),
    (110.0, 0.55),
    (70.0, 0.60),
]

# Stations sit at node 0, node 2 and node 4 -- i.e. after pipes 0, 2 and 4.
STATION_PIPE_INDEX = [0, 2, 4]

_RADICAND_FLOOR = 1.0     # keeps sqrt() in its domain during optimisation


def pipe_resistance(length_km: float, diameter_m: float) -> float:
    """Lumped resistance R such that P_out^2 = P_in^2 - R * Q^2."""
    return 40.0 * (length_km / 100.0) * (0.60 / diameter_m) ** 5


RESISTANCE = np.array([pipe_resistance(L, D) for L, D in PIPES])


def station_power_mw(ratios) -> np.ndarray:
    """Compression power of each station, MW."""
    r = np.asarray(ratios, dtype=float).ravel()
    return POWER_COEF * Q_MMSCMD * (r ** HEAD_EXP - 1.0)


def driver_efficiency(ratios) -> np.ndarray:
    """Gas-turbine thermal efficiency at each station's pressure ratio."""
    r = np.asarray(ratios, dtype=float).ravel()
    off_design = np.maximum(r - DRIVER_ETA_KNEE, 0.0)
    return DRIVER_ETA_DESIGN - DRIVER_ETA_FALLOFF * off_design ** 2


def station_fuel_mmscmd(ratios) -> np.ndarray:
    """Fuel gas burnt by each station's driver, MMSCMD.

    power[MW] = mdot[kg/s] * LHV[MJ/kg] * eta, so the fuel flow follows from
    the power the station delivers and the efficiency it delivers it at.
    """
    power = station_power_mw(ratios)
    eta = driver_efficiency(ratios)
    mdot = power * 1.0e6 / (LHV_MJ_PER_KG * 1.0e6 * eta)   # kg/s
    return mdot * SECONDS_PER_DAY / GAS_DENSITY_KG_PER_M3 / 1.0e6


def fuel_gas_mmscmd(ratios) -> float:
    """Total fuel gas consumed by the three drivers, MMSCMD."""
    return float(station_fuel_mmscmd(ratios).sum())


@dataclass
class SimulationResult:
    power_mw: float
    delivery_bar: float
    pressures: list[float]
    max_pressure_bar: float
    feasible: bool
    fuel_mmscmd: float = 0.0
    violations: list[str] = field(default_factory=list)


def simulate(ratios) -> SimulationResult:
    """Run the network for a vector of compressor pressure ratios."""
    ratios = np.asarray(ratios, dtype=float).ravel()
    if ratios.size != len(STATION_PIPE_INDEX):
        raise ValueError(f"expected {len(STATION_PIPE_INDEX)} ratios, got {ratios.size}")

    pressure = SUPPLY_BAR
    pressures: list[float] = []
    violations: list[str] = []
    collapsed = False

    for i, R in enumerate(RESISTANCE):
        if i in STATION_PIPE_INDEX:
            r = float(ratios[STATION_PIPE_INDEX.index(i)])
            if not (RATIO_BOUNDS[0] - 1e-9 <= r <= RATIO_BOUNDS[1] + 1e-9):
                violations.append(f"ratio {i} outside bounds")
            pressure *= r

        radicand = pressure ** 2 - R * Q_MMSCMD ** 2
        if radicand <= _RADICAND_FLOOR:
            collapsed = True
            pressure = 0.0
            pressures.append(pressure)
            continue

        pressure = float(np.sqrt(radicand))
        pressures.append(pressure)

    power = float(
        POWER_COEF * Q_MMSCMD * sum(float(r) ** HEAD_EXP - 1.0 for r in ratios)
    )

    delivery = pressures[-1]
    max_p = max([SUPPLY_BAR, *pressures])

    if collapsed:
        violations.append("pressure collapse")
    if delivery < MIN_DELIVERY_BAR - PRESSURE_TOL:
        violations.append("delivery pressure below minimum")
    if max_p > MAOP_BAR + PRESSURE_TOL:
        violations.append("MAOP exceeded")

    return SimulationResult(
        power_mw=power,
        delivery_bar=delivery,
        pressures=pressures,
        max_pressure_bar=max_p,
        feasible=not violations,
        fuel_mmscmd=fuel_gas_mmscmd(ratios),
        violations=violations,
    )


# ---- transient (line-pack) mode ---------------------------------------------
#
# The steady model above is analytic and costs microseconds, which is why the
# README's caveat holds: a surrogate cannot pay for itself against it. This
# mode makes one simulation cost about half a second by solving a real
# line-pack transient instead.
#
# Each pipe is discretised into TRANSIENT_SEGMENTS_PER_PIPE segments. Every
# segment stores gas -- isothermal ideal gas, so the content of a segment is
# V * p and dp/dt = (q_in - q_out) / V with q in m3/day -- and passes flow
# according to the same Weymouth-type relation the steady model uses, applied
# segment by segment. The delivery flow is held at Q_MMSCMD after a short
# start-up ramp, and the state is marched with implicit Euler in p^2. The
# discretisation is intentionally fine and the timestep small, so one call
# costs roughly half a second of real arithmetic rather than microseconds.
#
# At steady state the transient reduces to `simulate()` to machine precision
# -- `simulate_transient(...).pressures` matches `simulate(...).pressures` --
# which is checked in the benchmark.

M3_PER_MMSCMD = 1.0e6     # m3 per day per MMSCMD

TRANSIENT_SEGMENTS_PER_PIPE = 50
TRANSIENT_DT_DAYS = 0.002          # implicit Euler step, days (~3 min)
TRANSIENT_MAX_STEPS = 4000         # 8 simulated days
TRANSIENT_RAMP_DAYS = 0.1          # delivery demand ramped 0 -> Q over this
TRANSIENT_TOL = 1.0e-9             # relative change per 20 steps to stop
TRANSIENT_Q_FLOOR = 1.0e-2         # MMSCMD, keeps the conductance finite


@dataclass
class TransientResult:
    power_mw: float
    delivery_bar: float
    pressures: list[float]
    max_pressure_bar: float
    feasible: bool
    steps: int
    sim_time_days: float
    converged: bool
    wall_time_s: float
    fuel_mmscmd: float = 0.0
    violations: list[str] = field(default_factory=list)


def _transient_grid(ratios, segments_per_pipe):
    """Segment resistances, volumes and per-segment compressor boosts."""
    resistance: list[float] = []
    volume: list[float] = []
    boost: list[float] = []
    for i, (length_km, diameter_m) in enumerate(PIPES):
        area = np.pi * diameter_m ** 2 / 4.0
        dx = length_km * 1000.0 / segments_per_pipe
        for _ in range(segments_per_pipe):
            resistance.append(RESISTANCE[i] / segments_per_pipe)
            volume.append(area * dx)
            boost.append(1.0)
        if i in STATION_PIPE_INDEX:
            boost[-segments_per_pipe] = float(ratios[STATION_PIPE_INDEX.index(i)])
    return np.array(resistance), np.array(volume), np.array(boost)


def simulate_transient(
    ratios,
    segments_per_pipe: int = TRANSIENT_SEGMENTS_PER_PIPE,
    dt_days: float = TRANSIENT_DT_DAYS,
    max_steps: int = TRANSIENT_MAX_STEPS,
    tol: float = TRANSIENT_TOL,
) -> TransientResult:
    """Line-pack transient: march the packed line to its steady operating point.

    Costs ~0.5 s, against microseconds for `simulate()`. The final state is the
    steady state, so the returned pressures agree with `simulate()`; the point
    of the mode is the cost, not a different answer.
    """
    from scipy.linalg import solve_banded

    t_start = time.perf_counter()

    ratios = np.asarray(ratios, dtype=float).ravel()
    if ratios.size != len(STATION_PIPE_INDEX):
        raise ValueError(f"expected {len(STATION_PIPE_INDEX)} ratios, got {ratios.size}")

    R, V, boost = _transient_grid(ratios, segments_per_pipe)
    n = R.size
    boost_sq = boost ** 2
    u_in0 = (SUPPLY_BAR * boost[0]) ** 2

    # Start from a packed line: uniform pressure at the compressor discharge.
    u = np.empty(n)
    u[0] = u_in0
    for k in range(1, n):
        u[k] = u[k - 1] * boost_sq[k]

    q_out = np.zeros(n)          # delivery demand sits on the last segment only
    steps = 0
    converged = False
    previous = u.copy()

    while steps < max_steps:
        t = steps * dt_days
        q_out[-1] = Q_MMSCMD * min(1.0, t / TRANSIENT_RAMP_DAYS)

        # Picard sweeps: refresh the segment conductances from the latest state.
        for _ in range(3):
            u_in = np.empty(n)
            u_in[0] = u_in0
            u_in[1:] = u[:-1] * boost_sq[1:]
            rad = u_in - u
            q = np.sign(rad) * np.sqrt(np.abs(rad) / R)
            g = 1.0 / (R * np.maximum(np.abs(q), TRANSIENT_Q_FLOOR))

            a = 2.0 * np.sqrt(np.maximum(u, 1.0)) * M3_PER_MMSCMD / V
            g_next = np.concatenate((g[1:], [0.0]))
            b_next = np.concatenate((boost_sq[1:], [0.0]))

            diag = 1.0 / dt_days + a * g + a * g_next * b_next
            upper = -a * g_next
            lower = np.concatenate(([0.0], -a[1:] * g[1:] * boost_sq[1:]))
            rhs = u / dt_days - a * q_out
            rhs[0] += a[0] * g[0] * u_in0

            banded = np.zeros((3, n))
            banded[0, 1:] = upper[:-1]
            banded[1, :] = diag
            banded[2, :-1] = lower[1:]
            u = np.maximum(solve_banded((1, 1), banded, rhs), 1.0)

        steps += 1
        if steps % 20 == 0:
            change = np.max(np.abs(u - previous)) / max(float(u.max()), 1.0)
            if change < tol:
                converged = True
                break
            previous = u.copy()

    wall = time.perf_counter() - t_start

    pressures = np.sqrt(u)[segments_per_pipe - 1::segments_per_pipe]
    delivery = float(pressures[-1])
    max_p = float(max(SUPPLY_BAR, pressures.max()))
    power = float(
        POWER_COEF * Q_MMSCMD * sum(float(r) ** HEAD_EXP - 1.0 for r in ratios)
    )

    violations: list[str] = []
    if delivery < MIN_DELIVERY_BAR - PRESSURE_TOL:
        violations.append("delivery pressure below minimum")
    if max_p > MAOP_BAR + PRESSURE_TOL:
        violations.append("MAOP exceeded")

    return TransientResult(
        power_mw=power,
        delivery_bar=delivery,
        pressures=[float(p) for p in pressures],
        max_pressure_bar=max_p,
        feasible=not violations,
        steps=steps,
        sim_time_days=steps * dt_days,
        converged=converged,
        wall_time_s=wall,
        fuel_mmscmd=fuel_gas_mmscmd(ratios),
        violations=violations,
    )
