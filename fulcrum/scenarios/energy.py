"""Grid-scale battery storage twin.

Thermal and electrochemical state both accumulate, and the cooling actuators
are scheduled against ambient temperature. That scheduling confounds
`fan_speed_pct` with cell temperature: fans only run hard when it is already
hot, so observationally fans look harmful.
"""

from __future__ import annotations

import numpy as np

from fulcrum.core.types import KnowledgeBase, VarKind, Variable
from fulcrum.scenarios.base import Fault, NodeSpec, Scenario

DAY = 1440  # samples per day at 60 s cadence


def _v(name, kind, unit, desc, bounds=None, nominal=None,
       actionable=False, cost=1.0):
    return Variable(name=name, kind=kind, unit=unit, description=desc,
                    bounds=bounds, nominal=nominal, actionable=actionable,
                    cost_per_sigma=cost)


VARIABLES = {
    "ambient_temp_c": _v("ambient_temp_c", VarKind.EXOGENOUS, "degC",
                         "Outdoor ambient temperature", (-10, 50), (12, 32)),
    "grid_demand_mw": _v("grid_demand_mw", VarKind.EXOGENOUS, "MW",
                         "Dispatch demand on the storage asset", (-40, 40),
                         (-18, 18)),
    "dispatch_event": _v("dispatch_event", VarKind.EVENT, "flag",
                         "Frequency-response fast dispatch call", (0, 1), (0, 0)),
    "charge_rate_c": _v("charge_rate_c", VarKind.ACTUATOR, "C",
                        "Commanded charge/discharge C-rate limit", (0.1, 2.5),
                        (0.3, 1.1), actionable=True, cost=2.2),
    "coolant_setpoint_c": _v("coolant_setpoint_c", VarKind.ACTUATOR, "degC",
                             "Chiller outlet setpoint", (8, 32), (14, 22),
                             actionable=True, cost=1.1),
    "fan_speed_pct": _v("fan_speed_pct", VarKind.ACTUATOR, "%",
                        "Pack cooling fan duty", (0, 100), (25, 70),
                        actionable=True, cost=0.7),
    "soc_pct": _v("soc_pct", VarKind.SENSOR, "%",
                  "Pack state of charge", (0, 100), (25, 85)),
    "pack_current_a": _v("pack_current_a", VarKind.SENSOR, "A",
                         "Pack-level current magnitude", (0, 1600), (80, 700)),
    "cell_temp_c": _v("cell_temp_c", VarKind.SENSOR, "degC",
                      "Hottest-cell temperature", (0, 90), (22, 42)),
    "cell_imbalance_mv": _v("cell_imbalance_mv", VarKind.SENSOR, "mV",
                            "Max-min cell voltage spread", (0, 400), (4, 35)),
    "internal_resistance_mohm": _v("internal_resistance_mohm", VarKind.SENSOR,
                                   "mOhm", "Pack DC internal resistance",
                                   (0.2, 12), (0.8, 2.4)),
    "cycle_count": _v("cycle_count", VarKind.SENSOR, "cycles",
                      "Equivalent full cycles accumulated", (0, 10000),
                      (0, 4000)),
    "pack_voltage_v": _v("pack_voltage_v", VarKind.SENSOR, "V",
                         "Pack terminal voltage", (500, 1000), (700, 860)),
    "inverter_temp_c": _v("inverter_temp_c", VarKind.SENSOR, "degC",
                          "Power conversion system heatsink temperature",
                          (0, 120), (28, 62)),
    "coolant_dp_kpa": _v("coolant_dp_kpa", VarKind.SENSOR, "kPa",
                         "Coolant loop differential pressure", (0, 300),
                         (40, 140)),
    "thermal_risk_index": _v("thermal_risk_index", VarKind.KPI, "index",
                             "Thermal runaway propensity (>1.0 trips derate)",
                             (0, 20), (0, 0.6)),
}


def _nodes() -> dict[str, NodeSpec]:
    n: dict[str, NodeSpec] = {}

    def add(name, parents, fn, noise=1.0, kind="gauss", init=0.0, clip=None):
        n[name] = NodeSpec(name, parents, fn, noise, kind, init, clip)

    add("ambient_temp_c", {},
        lambda p, e, t, prev: 21.0 + 9.0 * np.sin(2 * np.pi * t / DAY - 1.4) + 1.1 * e,
        clip=(-10, 50), init=21)

    add("grid_demand_mw", {},
        lambda p, e, t, prev: (
            14.0 * np.sin(2 * np.pi * t / DAY + 0.6)
            + 6.0 * np.sin(2 * np.pi * t / (DAY / 6)) + 2.6 * e
        ),
        clip=(-40, 40), init=6)

    add("dispatch_event", {}, lambda p, e, t, prev: float(e > 2.5), clip=(0, 1))

    add("charge_rate_c", {"grid_demand_mw": 1, "dispatch_event": 0},
        lambda p, e, t, prev: (
            0.32 + 0.030 * abs(p["grid_demand_mw"]) + 0.42 * p["dispatch_event"] + 0.06 * e
        ),
        clip=(0.08, 2.5), init=0.6)

    # Cooling is scheduled against ambient -> the confounding trap.
    add("coolant_setpoint_c", {"ambient_temp_c": 1},
        lambda p, e, t, prev: 24.5 - 0.30 * p["ambient_temp_c"] + 0.9 * e,
        clip=(8, 32), init=18)

    add("fan_speed_pct", {"ambient_temp_c": 1, "grid_demand_mw": 1},
        lambda p, e, t, prev: (
            -6.0 + 2.1 * p["ambient_temp_c"] + 0.55 * abs(p["grid_demand_mw"]) + 4.5 * e
        ),
        clip=(0, 100), init=45)

    add("soc_pct", {"grid_demand_mw": 1},
        lambda p, e, t, prev: (
            np.clip((prev if prev > 0 else 55.0) - 0.055 * p["grid_demand_mw"], 8, 96)
            + 0.25 * e
        ),
        clip=(5, 98), init=55)

    # Per-rack current. Dispatch sets the magnitude; the commanded C-rate
    # limit scales how aggressively it is delivered.
    add("pack_current_a", {"grid_demand_mw": 0, "charge_rate_c": 0},
        lambda p, e, t, prev: (
            abs(p["grid_demand_mw"]) * 30.0 * min(p["charge_rate_c"] / 0.6, 1.5)
            + 40.0 * e
        ),
        clip=(0, 1600), init=320)

    add("coolant_dp_kpa", {"fan_speed_pct": 0, "coolant_setpoint_c": 0},
        lambda p, e, t, prev: (
            25.0 + 1.35 * p["fan_speed_pct"] - 0.9 * p["coolant_setpoint_c"] + 4.0 * e
        ),
        clip=(0, 300), init=85)

    # Thermal integrator: cooling faults land here.
    add("cell_temp_c",
        {"pack_current_a": 0, "ambient_temp_c": 0, "coolant_setpoint_c": 0,
         "fan_speed_pct": 0, "internal_resistance_mohm": 1},
        lambda p, e, t, prev: (
            0.62 * (prev if prev > 0 else 30.0)
            + 0.38 * (
                0.34 * p["ambient_temp_c"] + 0.42 * p["coolant_setpoint_c"]
                + 1.0e-5 * p["pack_current_a"] ** 2 * p["internal_resistance_mohm"]
                - 0.085 * p["fan_speed_pct"] + 24.0
            )
            + 0.30 * e
        ),
        clip=(0, 95), init=31)

    add("cycle_count", {"pack_current_a": 0},
        lambda p, e, t, prev: (
            (prev if prev > 0 else 1200.0) + p["pack_current_a"] / 46000.0 + 0.0009 * e
        ),
        noise=1.0, clip=(0, 10000), init=1200)

    add("internal_resistance_mohm", {"cell_temp_c": 1, "cycle_count": 0},
        lambda p, e, t, prev: (
            0.70 + 0.00042 * p["cycle_count"]
            + 0.0085 * max(p["cell_temp_c"] - 34.0, 0.0) + 0.035 * e
        ),
        kind="gamma", clip=(0.2, 12), init=1.3)

    # Degradation faults land here as a ramping offset.
    add("cell_imbalance_mv",
        {"cell_temp_c": 0, "soc_pct": 0, "internal_resistance_mohm": 0},
        lambda p, e, t, prev: (
            1.5 + 0.42 * max(p["cell_temp_c"] - 28.0, 0.0)
            + 0.075 * abs(p["soc_pct"] - 55.0)
            + 6.2 * p["internal_resistance_mohm"] + 1.2 * e
        ),
        kind="gamma", clip=(0, 400), init=14)

    add("pack_voltage_v",
        {"soc_pct": 0, "pack_current_a": 0, "internal_resistance_mohm": 0},
        lambda p, e, t, prev: (
            660.0 + 1.85 * p["soc_pct"]
            - 0.055 * p["pack_current_a"] * p["internal_resistance_mohm"] + 12.0 * e
        ),
        clip=(500, 1000), init=770)

    # Decoy: hot, obvious, and causally downstream of everything that matters.
    add("inverter_temp_c",
        {"pack_current_a": 0, "ambient_temp_c": 0, "fan_speed_pct": 0},
        lambda p, e, t, prev: (
            16.0 + 0.055 * p["pack_current_a"] + 0.78 * p["ambient_temp_c"]
            - 0.075 * p["fan_speed_pct"] + 3.2 * e
        ),
        clip=(0, 120), init=48)

    add("thermal_risk_index",
        {"cell_temp_c": 0, "cell_imbalance_mv": 0, "internal_resistance_mohm": 0},
        lambda p, e, t, prev: (
            (0.065 * max(p["cell_temp_c"] - 34.0, 0.0)
             + 0.020 * max(p["cell_imbalance_mv"] - 22.0, 0.0)
             + 0.200 * max(p["internal_resistance_mohm"] - 1.5, 0.0))
            * (1.0 + 0.15 * e) + 0.055 * abs(e)
        ),
        clip=(0, 20), init=0.3)

    return n


PRIOR = KnowledgeBase(
    roots=["ambient_temp_c", "grid_demand_mw", "dispatch_event"],
    sinks=["thermal_risk_index"],
    forbidden_edges=[
        ("cell_temp_c", "ambient_temp_c"),
        ("inverter_temp_c", "cell_temp_c"),
        ("inverter_temp_c", "thermal_risk_index"),
        ("coolant_dp_kpa", "cell_temp_c"),
        ("thermal_risk_index", "cell_imbalance_mv"),
        ("cycle_count", "pack_current_a"),
    ],
    required_edges=[("cell_temp_c", "cell_imbalance_mv")],
    tiers={
        "ambient_temp_c": 0, "grid_demand_mw": 0, "dispatch_event": 0,
        "charge_rate_c": 1, "coolant_setpoint_c": 1, "fan_speed_pct": 1,
        "soc_pct": 2, "pack_current_a": 2, "coolant_dp_kpa": 2,
        "cell_temp_c": 3, "cycle_count": 3,
        "internal_resistance_mohm": 4,
        "cell_imbalance_mv": 5, "pack_voltage_v": 5, "inverter_temp_c": 5,
        "thermal_risk_index": 6,
    },
)

FAULTS = [
    Fault(name="coolant_pump_degradation", target="coolant_dp_kpa", start=1200,
          ramp=700, magnitude=-35.0, mode="offset",
          description="Pump impeller wear collapses loop differential pressure."),
    Fault(name="cell_degradation", target="cell_imbalance_mv", start=1500,
          ramp=1000, magnitude=18.0, mode="offset",
          description="A weak module drifts, widening the voltage spread."),
    Fault(name="chiller_loss", target="cell_temp_c", start=1900, ramp=600,
          magnitude=4.5, mode="offset",
          description="Partial chiller capacity loss raises pack temperature."),
]

SCENARIO = Scenario(
    key="energy",
    title="Grid-Scale Battery Storage",
    domain="Energy systems",
    description=(
        "A BESS asset with thermal integration, electrochemical ageing and "
        "schedule-driven cooling. Faults: coolant pump degradation, module "
        "imbalance drift and partial chiller loss."
    ),
    variables=VARIABLES,
    nodes=_nodes(),
    kpi="thermal_risk_index",
    failure_threshold=1.0,
    failure_direction="above",
    sample_seconds=60.0,
    slow_channels={"internal_resistance_mohm": 5, "cell_imbalance_mv": 3,
                   "cycle_count": 15},
    event_channels=["dispatch_event"],
    categorical_channels={"inverter_temp_c": ["cold", "nominal", "warm", "hot"]},
    faults=FAULTS,
    prior=PRIOR,
    narrative={
        "decoy": "coolant_dp_kpa",
        "sign_flip": "fan_speed_pct",
        "true_root": "cell_temp_c",
        "story": (
            "Thermal risk climbs. Fan duty correlates positively with every "
            "temperature on the asset because fans ramp in response to heat. "
            "Reading that correlation causally would tell you to turn the "
            "fans down, which is exactly wrong."
        ),
    },
)
