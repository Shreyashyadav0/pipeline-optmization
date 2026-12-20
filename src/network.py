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


# ---- compressor map: surge line and efficiency island -----------------------
# Roadmap item 8.
#
# Until now a station's power was POWER_COEF * Q * (r^HEAD_EXP - 1), with the
# machine's efficiency folded into POWER_COEF: every ratio was available at the
# same cost. A real centrifugal machine has a map, and two features of it matter
# to this benchmark.
#
#   * The surge line. Below a minimum flow for its head the impeller stalls and
#     the machine surges. The line is a ratio-versus-flow limit that rises with
#     flow, and operation has to stay a margin below it. The margin is defined
#     the way a station engineer defines it, r_surge(Q) / r - 1, and
#     SURGE_MARGIN_MIN is the fraction of head kept in hand.
#   * The efficiency island. Isentropic efficiency peaks at a design ratio and
#     falls off quadratically away from it, so the same head costs more shaft
#     power once a station is pushed off design. That is what stops the optimum
#     from loading a single station: the map charges for it.
#
# At the design point (Q = Q_MMSCMD, r = MAP_R_DESIGN) the efficiency factor is
# exactly 1.0, so the map reduces to the old power relation there and the
# numbers move only where an operating point leaves the island.
#
# Throughput is fixed at Q_MMSCMD here, so the surge line collapses to a
# constant ratio cap -- SURGE_R_MAX. The flow dependence is written out in full
# anyway: item 9 sweeps demand, and then it stops being constant.
MAP_Q_DESIGN = Q_MMSCMD          # flow the map was characterised at
MAP_R_DESIGN = 1.30              # pressure ratio at the efficiency peak
MAP_ETA_DESIGN = 0.82            # isentropic efficiency at that peak
MAP_ETA_CURVATURE = 0.35         # efficiency lost per (ratio - peak ratio)^2
MAP_ETA_FLOW_PENALTY = 0.02      # efficiency lost per (flow / design flow - 1)^2
MAP_R_PEAK_FLOW_EXP = 0.15       # the peak ratio drifts up with flow
SURGE_R_REF = 1.75               # surge ratio at the design flow
SURGE_FLOW_EXP = 0.20            # surge ratio rises with flow
SURGE_MARGIN_MIN = 0.08          # minimum fractional margin below the surge line
SURGE_MARGIN_TOL = 1.0e-4        # comparison slack, so the flag does not flap


def surge_ratio(flow_mmscmd=Q_MMSCMD) -> float:
    """Pressure ratio at which a station surges, at this throughput."""
    return SURGE_R_REF * (float(flow_mmscmd) / MAP_Q_DESIGN) ** SURGE_FLOW_EXP


def surge_ratio_max(flow_mmscmd=Q_MMSCMD) -> float:
    """Highest ratio that still keeps SURGE_MARGIN_MIN in hand below surge."""
    return surge_ratio(flow_mmscmd) / (1.0 + SURGE_MARGIN_MIN)


# The operable envelope: the mechanical bound, capped by the surge line.
SURGE_R_MAX = surge_ratio_max()


def operating_ratio_bounds(demand_mmscmd=Q_MMSCMD) -> tuple[float, float]:
    """Ratio bounds at a given throughput: mechanical bound, capped by surge.

    The surge ratio rises as Q^0.20, so the cap loosens with demand -- 1.463 at
    3 MMSCMD, 1.620 at the 5 MMSCMD design point, 1.733 at 7 -- but it never
    passes the mechanical bound of 1.8. Item 9's demand sweep is where the flow
    dependence stops being a constant.
    """
    return (RATIO_BOUNDS[0], min(RATIO_BOUNDS[1], surge_ratio_max(demand_mmscmd)))


OPERATING_RATIO_BOUNDS = operating_ratio_bounds()


def peak_efficiency_ratio(flow_mmscmd=Q_MMSCMD) -> float:
    """Ratio at which the stage is most efficient, at this throughput."""
    return MAP_R_DESIGN * (float(flow_mmscmd) / MAP_Q_DESIGN) ** MAP_R_PEAK_FLOW_EXP


def map_efficiency(ratios, flow_mmscmd=Q_MMSCMD) -> np.ndarray:
    """Isentropic efficiency of each station at its operating point on the map."""
    r = np.asarray(ratios, dtype=float).ravel()
    peak = peak_efficiency_ratio(flow_mmscmd)
    eta = (
        MAP_ETA_DESIGN
        - MAP_ETA_CURVATURE * (r - peak) ** 2
        - MAP_ETA_FLOW_PENALTY * (float(flow_mmscmd) / MAP_Q_DESIGN - 1.0) ** 2
    )
    return np.maximum(eta, 0.05)


def station_surge_margin(ratios, flow_mmscmd=Q_MMSCMD) -> np.ndarray:
    """Fractional surge margin of each station: r_surge(Q) / r - 1."""
    r = np.asarray(ratios, dtype=float).ravel()
    return surge_ratio(flow_mmscmd) / r - 1.0


def surge_margin(ratios, flow_mmscmd=Q_MMSCMD) -> float:
    """The tightest surge margin in the train -- the number the constraint reads."""
    return float(np.min(station_surge_margin(ratios, flow_mmscmd)))


def station_power_mw(ratios, flow_mmscmd=Q_MMSCMD) -> np.ndarray:
    """Compression power of each station, MW, at the map's isentropic efficiency."""
    r = np.asarray(ratios, dtype=float).ravel()
    eta = map_efficiency(r, flow_mmscmd)
    return POWER_COEF * flow_mmscmd * (r ** HEAD_EXP - 1.0) * (MAP_ETA_DESIGN / eta)


def driver_efficiency(ratios) -> np.ndarray:
    """Gas-turbine thermal efficiency at each station's pressure ratio."""
    r = np.asarray(ratios, dtype=float).ravel()
    off_design = np.maximum(r - DRIVER_ETA_KNEE, 0.0)
    return DRIVER_ETA_DESIGN - DRIVER_ETA_FALLOFF * off_design ** 2


def station_fuel_mmscmd(ratios, flow_mmscmd=Q_MMSCMD) -> np.ndarray:
    """Fuel gas burnt by each station's driver, MMSCMD.

    power[MW] = mdot[kg/s] * LHV[MJ/kg] * eta, so the fuel flow follows from
    the power the station delivers and the efficiency it delivers it at.
    """
    power = station_power_mw(ratios, flow_mmscmd)
    eta = driver_efficiency(ratios)
    mdot = power * 1.0e6 / (LHV_MJ_PER_KG * 1.0e6 * eta)   # kg/s
    return mdot * SECONDS_PER_DAY / GAS_DENSITY_KG_PER_M3 / 1.0e6


def fuel_gas_mmscmd(ratios, flow_mmscmd=Q_MMSCMD) -> float:
    """Total fuel gas consumed by the three drivers, MMSCMD."""
    return float(station_fuel_mmscmd(ratios, flow_mmscmd).sum())


@dataclass
class SimulationResult:
    power_mw: float
    delivery_bar: float
    pressures: list[float]
    max_pressure_bar: float
    feasible: bool
    fuel_mmscmd: float = 0.0
    surge_margin: float = 0.0
    violations: list[str] = field(default_factory=list)


def simulate(ratios, demand_mmscmd=Q_MMSCMD) -> SimulationResult:
    """Run the network for a vector of compressor pressure ratios.

    `demand_mmscmd` is the throughput the line carries. It scales the pipe
    pressure drops as Q^2, the station power and fuel linearly in Q, and the
    surge line as Q^0.20, so the operating point moves with it. The default is
    the design flow, which reproduces the single-demand numbers exactly.
    """
    q = float(demand_mmscmd)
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

        radicand = pressure ** 2 - R * q ** 2
        if radicand <= _RADICAND_FLOOR:
            collapsed = True
            pressure = 0.0
            pressures.append(pressure)
            continue

        pressure = float(np.sqrt(radicand))
        pressures.append(pressure)

    power = float(station_power_mw(ratios, q).sum())
    margin = surge_margin(ratios, q)

    delivery = pressures[-1]
    max_p = max([SUPPLY_BAR, *pressures])

    if collapsed:
        violations.append("pressure collapse")
    if delivery < MIN_DELIVERY_BAR - PRESSURE_TOL:
        violations.append("delivery pressure below minimum")
    if max_p > MAOP_BAR + PRESSURE_TOL:
        violations.append("MAOP exceeded")
    if margin < SURGE_MARGIN_MIN - SURGE_MARGIN_TOL:
        violations.append(f"surge margin {margin:.3f} below {SURGE_MARGIN_MIN:.2f}")

    return SimulationResult(
        power_mw=power,
        delivery_bar=delivery,
        pressures=pressures,
        max_pressure_bar=max_p,
        feasible=not violations,
        fuel_mmscmd=fuel_gas_mmscmd(ratios, q),
        surge_margin=margin,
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
    surge_margin: float = 0.0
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
    demand_mmscmd: float = Q_MMSCMD,
) -> TransientResult:
    """Line-pack transient: march the packed line to its steady operating point.

    Costs ~0.5 s, against microseconds for `simulate()`. The final state is the
    steady state, so the returned pressures agree with `simulate()`; the point
    of the mode is the cost, not a different answer.
    """
    from scipy.linalg import solve_banded

    t_start = time.perf_counter()

    q_demand = float(demand_mmscmd)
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
        q_out[-1] = q_demand * min(1.0, t / TRANSIENT_RAMP_DAYS)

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
    power = float(station_power_mw(ratios, q_demand).sum())
    margin = surge_margin(ratios, q_demand)

    violations: list[str] = []
    if delivery < MIN_DELIVERY_BAR - PRESSURE_TOL:
        violations.append("delivery pressure below minimum")
    if max_p > MAOP_BAR + PRESSURE_TOL:
        violations.append("MAOP exceeded")
    if margin < SURGE_MARGIN_MIN - SURGE_MARGIN_TOL:
        violations.append(f"surge margin {margin:.3f} below {SURGE_MARGIN_MIN:.2f}")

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
        surge_margin=margin,
        violations=violations,
    )


# ---- branched configuration: two delivery points and a flow split -----------
#
# Roadmap item 7. After the third station the line forks. Branch A -- 90 km of
# 0.50 m pipe -- feeds delivery point A, which is under a 30 bar contract;
# branch B -- 60 km of 0.55 m pipe -- feeds point B under a 27 bar contract.
# The split fraction `s`, the share of the throughput that goes down branch A,
# is now a decision variable alongside the three ratios, so the decision vector
# is (r0, r1, r2, s) and the optimiser chooses how much gas goes each way.
#
# The split is not free to ignore. Branch A is the longer, narrower leg, so
# pushing flow its way costs far more pressure per unit of flow than branch B
# does; but starving A breaks its 30 bar contract while starving B breaks the
# 27 bar one. At the optimum both contracts are active at once and `s` is what
# balances them: at s = 0.33 the fork needs 33.8 bar, at s = 0.50 it needs
# 38.2 bar to satisfy the same two contracts, which is compression power the
# operator pays for.
#
# The fork itself is passive: it passes no gas, it only divides the flow, so
# the power and fuel are those of the three trunk stations and the split
# enters through the two branch pressure drops.

BRANCHES = (
    ("A", 90.0, 0.50, 30.0),
    ("B", 60.0, 0.55, 27.0),
)
BRANCH_NAMES = tuple(name for name, *_ in BRANCHES)
BRANCH_RESISTANCE = np.array([pipe_resistance(L, D) for _, L, D, _ in BRANCHES])
BRANCH_MIN_BAR = np.array([p_min for *_, p_min in BRANCHES])
SPLIT_BOUNDS = (0.20, 0.80)      # fraction of throughput down branch A
N_DECISION = len(STATION_PIPE_INDEX) + 1   # three ratios plus the split


@dataclass
class BranchedResult:
    power_mw: float
    fuel_mmscmd: float
    split: float
    deliveries: list[float]
    delivery_bar: float          # the binding (lowest) delivery pressure
    split_node_bar: float
    max_pressure_bar: float
    feasible: bool
    surge_margin: float = 0.0
    violations: list[str] = field(default_factory=list)
    wall_time_s: float = 0.0
    backend: str = "steady"


def branch_deliveries(
    split_node_bar: float, split: float, demand_mmscmd: float = Q_MMSCMD
) -> np.ndarray:
    """Pressure at each branch's delivery point for a fork pressure and a split."""
    flows = np.array([split, 1.0 - split]) * float(demand_mmscmd)
    radicand = split_node_bar ** 2 - BRANCH_RESISTANCE * flows ** 2
    return np.sqrt(np.maximum(radicand, 0.0))


def _score_branched(
    x, split_node_bar, max_pressure_bar, demand_mmscmd: float = Q_MMSCMD
) -> BranchedResult:
    """Assemble a branched result from the trunk's fork pressure and peak."""
    x = np.asarray(x, dtype=float).ravel()
    q = float(demand_mmscmd)
    ratios = x[:-1]
    split = float(x[-1])

    deliveries = branch_deliveries(split_node_bar, split, q)
    violations: list[str] = []
    if ratios.size != len(STATION_PIPE_INDEX):
        raise ValueError(
            f"expected {len(STATION_PIPE_INDEX)} ratios, got {ratios.size}"
        )
    if not (RATIO_BOUNDS[0] - 1e-9 <= ratios).all() or not (
        ratios <= RATIO_BOUNDS[1] + 1e-9
    ).all():
        violations.append("ratio outside bounds")
    if not (SPLIT_BOUNDS[0] - 1e-9 <= split <= SPLIT_BOUNDS[1] + 1e-9):
        violations.append("flow split outside bounds")
    if split_node_bar <= _RADICAND_FLOOR:
        violations.append("pressure collapse at the fork")
    for name, delivery, p_min in zip(BRANCH_NAMES, deliveries, BRANCH_MIN_BAR):
        if delivery < p_min - PRESSURE_TOL:
            violations.append(f"delivery {name} below {p_min:.0f} bar")
    if max_pressure_bar > MAOP_BAR + PRESSURE_TOL:
        violations.append("MAOP exceeded")
    margin = surge_margin(ratios, q)
    if margin < SURGE_MARGIN_MIN - SURGE_MARGIN_TOL:
        violations.append(f"surge margin {margin:.3f} below {SURGE_MARGIN_MIN:.2f}")

    power = float(station_power_mw(ratios, q).sum())
    return BranchedResult(
        power_mw=power,
        fuel_mmscmd=fuel_gas_mmscmd(ratios, q),
        split=split,
        deliveries=[float(d) for d in deliveries],
        delivery_bar=float(deliveries.min()),
        split_node_bar=float(split_node_bar),
        max_pressure_bar=float(max_pressure_bar),
        feasible=not violations,
        surge_margin=margin,
        violations=violations,
    )


def simulate_branched(x, demand_mmscmd: float = Q_MMSCMD) -> BranchedResult:
    """Run the branched network for (r0, r1, r2, split) on the steady model."""
    q = float(demand_mmscmd)
    x = np.asarray(x, dtype=float).ravel()
    if x.size != N_DECISION:
        raise ValueError(f"expected {N_DECISION} decisions, got {x.size}")
    ratios = x[:-1]

    pressure = SUPPLY_BAR
    pressures: list[float] = []
    collapsed = False
    for i, R in enumerate(RESISTANCE):
        if i in STATION_PIPE_INDEX:
            pressure *= float(ratios[STATION_PIPE_INDEX.index(i)])
        radicand = pressure ** 2 - R * q ** 2
        if radicand <= _RADICAND_FLOOR:
            collapsed = True
            pressure = 0.0
            pressures.append(0.0)
            continue
        pressure = float(np.sqrt(radicand))
        pressures.append(pressure)

    result = _score_branched(
        x, pressures[-1], max([SUPPLY_BAR, *pressures]), q
    )
    if collapsed:
        result.violations.insert(0, "pressure collapse")
        result.feasible = False
    result.backend = "steady"
    return result


def simulate_branched_transient(
    x, demand_mmscmd: float = Q_MMSCMD, **kwargs
) -> BranchedResult:
    """The branched network with the trunk solved as a line-pack transient.

    The fork and the two branches are passive at steady state, so the branch
    pressure drops are closed-form: the trunk is marched to its steady state
    by `simulate_transient` and the two branch deliveries follow from the fork
    pressure it returns. That keeps the slow-mode score of a branched point at
    one transient call, and it is exact -- the branches hold no line pack that
    the steady relation misses.
    """
    x = np.asarray(x, dtype=float).ravel()
    if x.size != N_DECISION:
        raise ValueError(f"expected {N_DECISION} decisions, got {x.size}")
    run = simulate_transient(x[:-1], demand_mmscmd=demand_mmscmd, **kwargs)
    result = _score_branched(
        x, run.delivery_bar, run.max_pressure_bar, demand_mmscmd
    )
    if not run.converged:
        result.violations.append("transient did not converge")
        result.feasible = False
    result.wall_time_s = run.wall_time_s
    result.backend = "transient"
    return result
