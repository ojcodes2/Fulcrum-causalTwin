"""CNC machining line twin.

Key structure: `tool_wear_um` is a slow integrator that maintenance events
reset. Because wear accumulates, instantaneous correlations badly understate
its causal role, while `acoustic_db` is a loud, highly-correlated symptom
that causes nothing at all.
"""

from __future__ import annotations

import numpy as np

from fulcrum.core.types import KnowledgeBase, VarKind, Variable
from fulcrum.scenarios.base import Fault, NodeSpec, Scenario

SHIFT = 960  # samples per 8 h shift at 30 s cadence


def _v(name, kind, unit, desc, bounds=None, nominal=None,
       actionable=False, cost=1.0):
    return Variable(name=name, kind=kind, unit=unit, description=desc,
                    bounds=bounds, nominal=nominal, actionable=actionable,
                    cost_per_sigma=cost)


VARIABLES = {
    "ambient_temp_c": _v("ambient_temp_c", VarKind.EXOGENOUS, "degC",
                         "Shop-floor ambient temperature", (10, 45), (19, 26)),
    "material_hardness": _v("material_hardness", VarKind.EXOGENOUS, "HRC",
                            "Incoming billet hardness (varies by batch)",
                            (20, 62), (28, 38)),
    "maintenance": _v("maintenance", VarKind.EVENT, "flag",
                      "Tool change / preventive maintenance", (0, 1), (0, 0),
                      actionable=True, cost=5.0),
    "spindle_speed_rpm": _v("spindle_speed_rpm", VarKind.ACTUATOR, "rpm",
                            "Spindle rotational speed", (2000, 14000),
                            (7000, 9500), actionable=True, cost=1.0),
    "feed_rate_mm_min": _v("feed_rate_mm_min", VarKind.ACTUATOR, "mm/min",
                           "Tool feed rate", (80, 900), (220, 420),
                           actionable=True, cost=1.2),
    "coolant_flow_lpm": _v("coolant_flow_lpm", VarKind.ACTUATOR, "L/min",
                           "Cutting fluid flow", (2, 40), (12, 26),
                           actionable=True, cost=0.6),
    "coolant_temp_c": _v("coolant_temp_c", VarKind.SENSOR, "degC",
                         "Cutting fluid temperature at nozzle", (10, 80),
                         (20, 34)),
    "tool_wear_um": _v("tool_wear_um", VarKind.SENSOR, "um",
                       "Estimated flank wear (accumulates, reset on tool change)",
                       (0, 600), (0, 160)),
    "spindle_load_pct": _v("spindle_load_pct", VarKind.SENSOR, "%",
                           "Spindle motor load", (0, 100), (30, 65)),
    "spindle_vibration_mm_s": _v("spindle_vibration_mm_s", VarKind.SENSOR, "mm/s",
                                 "RMS vibration at spindle housing", (0, 30),
                                 (0.5, 3.0)),
    "bearing_temp_c": _v("bearing_temp_c", VarKind.SENSOR, "degC",
                         "Front bearing temperature", (15, 120), (32, 55)),
    "acoustic_db": _v("acoustic_db", VarKind.SENSOR, "dB",
                      "Machining acoustic emission", (50, 130), (72, 92)),
    "surface_roughness_um": _v("surface_roughness_um", VarKind.SENSOR, "um",
                               "Measured Ra on finished face", (0, 20),
                               (0.2, 1.6)),
    "dimensional_error_um": _v("dimensional_error_um", VarKind.SENSOR, "um",
                               "Deviation from nominal bore diameter",
                               (0, 200), (0, 18)),
    "scrap_rate_pct": _v("scrap_rate_pct", VarKind.KPI, "%",
                         "Parts rejected at inspection", (0, 100), (0, 2.5)),
}


def _nodes() -> dict[str, NodeSpec]:
    n: dict[str, NodeSpec] = {}

    def add(name, parents, fn, noise=1.0, kind="gauss", init=0.0, clip=None):
        n[name] = NodeSpec(name, parents, fn, noise, kind, init, clip)

    add("ambient_temp_c", {},
        lambda p, e, t, prev: 22.0 + 4.5 * np.sin(2 * np.pi * t / (SHIFT * 3)) + 0.6 * e,
        clip=(8, 45), init=22)

    # Hardness changes in batches: occasional steps around a supplier spec.
    add("material_hardness", {},
        lambda p, e, t, prev: (
            (prev if prev > 0 else 33.0) + 0.04 * (33.0 - (prev if prev > 0 else 33.0))
            + (3.5 * e if abs(e) > 1.9 else 0.05 * e)
        ),
        kind="laplace", clip=(20, 62), init=33)

    add("maintenance", {"tool_wear_um": 1},
        lambda p, e, t, prev: float(e > 2.4 or p["tool_wear_um"] > 300),
        clip=(0, 1))

    add("spindle_speed_rpm", {"material_hardness": 1},
        lambda p, e, t, prev: 10600.0 - 85.0 * p["material_hardness"] + 260.0 * e,
        clip=(2000, 14000), init=8200)

    add("feed_rate_mm_min", {"material_hardness": 1},
        lambda p, e, t, prev: 470.0 - 5.2 * p["material_hardness"] + 34.0 * e,
        clip=(80, 900), init=300)

    add("coolant_flow_lpm", {"ambient_temp_c": 1},
        lambda p, e, t, prev: 9.0 + 0.42 * p["ambient_temp_c"] + 2.4 * e,
        clip=(2, 40), init=18)

    add("coolant_temp_c",
        {"ambient_temp_c": 0, "coolant_flow_lpm": 0, "spindle_load_pct": 1},
        lambda p, e, t, prev: (
            0.80 * p["ambient_temp_c"] + 72.0 / max(p["coolant_flow_lpm"], 1.5)
            + 0.14 * p["spindle_load_pct"] + 0.55 * e
        ),
        clip=(8, 80), init=27)

    # Wear integrator with maintenance reset.
    add("tool_wear_um",
        {"spindle_speed_rpm": 1, "feed_rate_mm_min": 1,
         "material_hardness": 1, "coolant_temp_c": 1, "maintenance": 0},
        lambda p, e, t, prev: (
            prev * (1.0 - 0.97 * p["maintenance"])
            + (1.0 - p["maintenance"]) * max(
                0.0,
                0.00022 * p["spindle_speed_rpm"]
                + 0.0032 * p["feed_rate_mm_min"]
                + 0.012 * p["material_hardness"]
                + 0.010 * max(p["coolant_temp_c"] - 24.0, 0.0)
                + 0.05 * e,
            )
        ),
        kind="gamma", clip=(0, 600), init=40)

    add("spindle_load_pct",
        {"feed_rate_mm_min": 0, "material_hardness": 0, "tool_wear_um": 0},
        lambda p, e, t, prev: (
            6.0 + 0.052 * p["feed_rate_mm_min"] + 0.58 * p["material_hardness"]
            + 0.052 * p["tool_wear_um"] + 1.4 * e
        ),
        clip=(0, 100), init=45)

    # Bearing degradation faults land here as a gain.
    add("spindle_vibration_mm_s",
        {"spindle_load_pct": 0, "tool_wear_um": 0, "spindle_speed_rpm": 0},
        lambda p, e, t, prev: (
            0.22 + 0.0125 * p["spindle_load_pct"] + 0.0068 * p["tool_wear_um"]
            + 0.000075 * p["spindle_speed_rpm"] + 0.09 * e
        ),
        kind="gamma", clip=(0, 30), init=1.3)

    add("bearing_temp_c",
        {"spindle_load_pct": 0, "ambient_temp_c": 0, "spindle_vibration_mm_s": 0},
        lambda p, e, t, prev: (
            0.92 * p["ambient_temp_c"] + 0.26 * p["spindle_load_pct"]
            + 2.6 * p["spindle_vibration_mm_s"] + 1.6 * e
        ),
        clip=(10, 120), init=42)

    # Decoy: the loudest signal on the floor, and causally inert.
    add("acoustic_db",
        {"spindle_vibration_mm_s": 0, "spindle_speed_rpm": 0, "spindle_load_pct": 0},
        lambda p, e, t, prev: (
            58.0 + 3.1 * p["spindle_vibration_mm_s"] + 0.00125 * p["spindle_speed_rpm"]
            + 0.085 * p["spindle_load_pct"] + 1.7 * e
        ),
        clip=(45, 130), init=80)

    add("surface_roughness_um",
        {"spindle_vibration_mm_s": 0, "tool_wear_um": 0, "feed_rate_mm_min": 0},
        lambda p, e, t, prev: (
            (0.10 + 0.185 * p["spindle_vibration_mm_s"] + 0.0030 * p["tool_wear_um"]
             + 0.00095 * p["feed_rate_mm_min"]) * (1.0 + 0.10 * e) + 0.085 * e
        ),
        kind="gamma", clip=(0.02, 20), init=0.9)

    add("dimensional_error_um",
        {"tool_wear_um": 0, "coolant_temp_c": 0, "spindle_vibration_mm_s": 0},
        lambda p, e, t, prev: (
            (0.5 + 0.052 * p["tool_wear_um"]
             + 0.62 * max(p["coolant_temp_c"] - 24.0, 0.0)
             + 1.35 * p["spindle_vibration_mm_s"]) * (1.0 + 0.10 * e) + 1.5 * e
        ),
        kind="gamma", clip=(0, 200), init=9)

    add("scrap_rate_pct",
        {"surface_roughness_um": 0, "dimensional_error_um": 0},
        lambda p, e, t, prev: (
            # Scrap is estimated from sampled inspection, so it is noisy.
            (0.15 + 1.25 * max(p["surface_roughness_um"] - 0.95, 0.0)
             + 0.085 * max(p["dimensional_error_um"] - 13.0, 0.0))
            * (1.0 + 0.11 * e) + 0.13 * abs(e)
        ),
        clip=(0, 100), init=0.6)

    return n


PRIOR = KnowledgeBase(
    roots=["ambient_temp_c", "material_hardness"],
    sinks=["scrap_rate_pct"],
    forbidden_edges=[
        ("scrap_rate_pct", "surface_roughness_um"),
        ("acoustic_db", "spindle_vibration_mm_s"),
        ("acoustic_db", "surface_roughness_um"),
        ("bearing_temp_c", "spindle_load_pct"),
        ("tool_wear_um", "material_hardness"),
        ("coolant_temp_c", "ambient_temp_c"),
    ],
    required_edges=[("tool_wear_um", "spindle_load_pct")],
    tiers={
        "ambient_temp_c": 0, "material_hardness": 0,
        "spindle_speed_rpm": 1, "feed_rate_mm_min": 1,
        "coolant_flow_lpm": 1, "maintenance": 1,
        "coolant_temp_c": 2, "tool_wear_um": 2,
        "spindle_load_pct": 3,
        "spindle_vibration_mm_s": 4,
        "bearing_temp_c": 5, "acoustic_db": 5,
        "surface_roughness_um": 6, "dimensional_error_um": 6,
        "scrap_rate_pct": 7,
    },
)

FAULTS = [
    Fault(name="bearing_wear", target="spindle_vibration_mm_s", start=1400,
          ramp=1100, magnitude=1.35, mode="gain",
          description="Front bearing raceway spalling raises vibration "
                      "transmissibility for the same cutting load."),
    Fault(name="coolant_fouling", target="coolant_flow_lpm", start=1700,
          ramp=800, magnitude=-9.5, mode="offset",
          description="Clogged filter steadily starves coolant delivery."),
]

SCENARIO = Scenario(
    key="manufacturing",
    title="CNC Machining Cell",
    domain="Discrete manufacturing",
    description=(
        "A precision boring cell with tool-wear accumulation, coolant thermal "
        "dynamics and inspection-driven scrap. Faults: progressive bearing "
        "spalling and a fouling coolant filter."
    ),
    variables=VARIABLES,
    nodes=_nodes(),
    kpi="scrap_rate_pct",
    failure_threshold=3.0,
    failure_direction="above",
    sample_seconds=30.0,
    # Roughness, bore error and scrap all come from the same inspection
    # station, so they share one cadence. Sampling the KPI faster than the
    # measurements it is computed from would be a reporting artefact, not
    # physics.
    slow_channels={"surface_roughness_um": 6, "dimensional_error_um": 6,
                   "scrap_rate_pct": 6, "material_hardness": 10},
    event_channels=["maintenance"],
    categorical_channels={"bearing_temp_c": ["cool", "normal", "warm", "hot"]},
    faults=FAULTS,
    prior=PRIOR,
    narrative={
        "decoy": "acoustic_db",
        "sign_flip": "spindle_speed_rpm",
        "true_root": "spindle_vibration_mm_s",
        "story": (
            "Scrap climbs and the cell gets loud. Acoustic emission is the "
            "most correlated sensor on the line but silencing it is "
            "meaningless; vibration and coolant starvation drive the defects."
        ),
    },
)
