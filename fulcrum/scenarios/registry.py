"""Scenario registry. Add a Scenario here and it appears everywhere."""

from __future__ import annotations

from fulcrum.scenarios.base import Fault, NodeSpec, Scenario
from fulcrum.scenarios.cloud import SCENARIO as CLOUD
from fulcrum.scenarios.energy import SCENARIO as ENERGY
from fulcrum.scenarios.manufacturing import SCENARIO as MANUFACTURING

_REGISTRY: dict[str, Scenario] = {
    CLOUD.key: CLOUD,
    MANUFACTURING.key: MANUFACTURING,
    ENERGY.key: ENERGY,
}


def available() -> list[str]:
    return list(_REGISTRY)


def get(key: str) -> Scenario:
    if key not in _REGISTRY:
        raise KeyError(f"unknown scenario {key!r}; available: {available()}")
    return _REGISTRY[key]


def describe() -> list[dict]:
    return [
        {
            "key": s.key,
            "title": s.title,
            "domain": s.domain,
            "description": s.description,
            "kpi": s.kpi,
            "threshold": s.failure_threshold,
            "direction": s.failure_direction,
            "n_variables": len(s.variables),
            "n_true_edges": len(s.true_edges()),
            "actionable": [v.name for v in s.variables.values() if v.actionable],
            "faults": [
                {"name": f.name, "target": f.target, "start": f.start,
                 "description": f.description}
                for f in s.faults
            ],
            "narrative": s.narrative,
        }
        for s in _REGISTRY.values()
    ]


__all__ = ["available", "get", "describe", "Scenario", "NodeSpec", "Fault"]
