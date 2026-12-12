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

from dataclasses import dataclass, field

import numpy as np

# ---- gas / unit conventions -------------------------------------------------
Q_MMSCMD = 5.0            # throughput, million standard cubic metres per day
GAMMA = 1.30              # specific heat ratio
HEAD_EXP = (GAMMA - 1.0) / GAMMA   # 0.2308
POWER_COEF = 3.0          # MW per MMSCMD per unit of (r^HEAD_EXP - 1)

# ---- operating envelope -----------------------------------------------------
SUPPLY_BAR = 50.0         # pressure available upstream of the first station
MAOP_BAR = 85.0           # maximum allowable operating pressure, any node
MIN_DELIVERY_BAR = 30.0   # contractual pressure at the delivery point
RATIO_BOUNDS = (1.0, 1.8)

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


@dataclass
class SimulationResult:
    power_mw: float
    delivery_bar: float
    pressures: list[float]
    max_pressure_bar: float
    feasible: bool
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
    if delivery < MIN_DELIVERY_BAR:
        violations.append("delivery pressure below minimum")
    if max_p > MAOP_BAR:
        violations.append("MAOP exceeded")

    return SimulationResult(
        power_mw=power,
        delivery_bar=delivery,
        pressures=pressures,
        max_pressure_bar=max_p,
        feasible=not violations,
        violations=violations,
    )
