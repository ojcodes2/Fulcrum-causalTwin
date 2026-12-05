"""Shared data structures for the causal digital twin."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Literal, Sequence

import numpy as np
import pandas as pd


class VarKind(str, Enum):
    """How a variable behaves physically, which constrains what we may do to it."""

    SENSOR = "sensor"            # measured continuous signal
    ACTUATOR = "actuator"        # continuous setpoint an operator can move
    EVENT = "event"              # discrete occurrence (deploy, alarm, maintenance)
    STATE = "state"              # categorical regime / mode
    KPI = "kpi"                  # outcome we care about
    EXOGENOUS = "exogenous"      # environment, observable but not controllable


@dataclass(frozen=True)
class Variable:
    """Declarative description of one channel in the twin."""

    name: str
    kind: VarKind
    unit: str = ""
    description: str = ""
    # Physically reachable range. Used to clip simulations and bound the search.
    bounds: tuple[float, float] | None = None
    # Normal operating band, used to define "nominal" counterfactual values.
    nominal: tuple[float, float] | None = None
    # Whether an operator can actually set this value. Only actionable vars
    # are candidates for a recommended intervention.
    actionable: bool = False
    # Relative cost of moving this variable one standard deviation.
    cost_per_sigma: float = 1.0
    # How long (in samples) before a change here shows up downstream.
    typical_lag: int = 1
    categories: tuple[str, ...] | None = None

    @property
    def controllable(self) -> bool:
        return self.actionable and self.kind in (VarKind.ACTUATOR, VarKind.STATE, VarKind.SENSOR)


@dataclass
class Edge:
    """A directed causal edge with provenance from each discovery method."""

    source: str
    target: str
    lag: int = 0
    # Aggregate confidence in [0, 1] that this edge exists and points this way.
    confidence: float = 0.0
    # Per-method evidence, e.g. {"pc": 0.9, "lingam": 0.4, "granger": 0.8}.
    evidence: dict[str, float] = field(default_factory=dict)
    # Fitted linear effect size (standardised), filled in by the SCM.
    weight: float = 0.0
    origin: Literal["discovered", "prior", "forbidden"] = "discovered"

    def key(self) -> tuple[str, str, int]:
        return (self.source, self.target, self.lag)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "target": self.target,
            "lag": self.lag,
            "confidence": round(self.confidence, 4),
            "weight": round(self.weight, 4),
            "evidence": {k: round(v, 4) for k, v in self.evidence.items()},
            "origin": self.origin,
        }


@dataclass
class KnowledgeBase:
    """Domain priors that constrain discovery. Hard constraints, not hints."""

    required_edges: list[tuple[str, str]] = field(default_factory=list)
    forbidden_edges: list[tuple[str, str]] = field(default_factory=list)
    # Variables that can never have parents (true exogenous roots).
    roots: list[str] = field(default_factory=list)
    # Variables that can never have children (pure outcomes).
    sinks: list[str] = field(default_factory=list)
    # Partial temporal/topological tiers: an edge may only go from a lower
    # tier to an equal-or-higher tier. {"ambient_temp": 0, "cell_temp": 1, ...}
    tiers: dict[str, int] = field(default_factory=dict)

    def allows(self, source: str, target: str) -> bool:
        if source == target:
            return False
        if (source, target) in self.forbidden_edges:
            return False
        if target in self.roots or source in self.sinks:
            return False
        if self.tiers:
            ts, tt = self.tiers.get(source), self.tiers.get(target)
            if ts is not None and tt is not None and ts > tt:
                return False
        return True


@dataclass
class Intervention:
    """A do(X := v) assignment, possibly on several variables at once."""

    assignments: dict[str, float]
    # Sample index at which the intervention starts taking effect.
    start: int = 0
    label: str = ""

    def __len__(self) -> int:
        return len(self.assignments)

    def to_dict(self) -> dict[str, Any]:
        return {
            "assignments": {k: round(v, 4) for k, v in self.assignments.items()},
            "start": self.start,
            "label": self.label,
        }


@dataclass
class EffectEstimate:
    """Result of asking 'what does intervening on X do to Y?'"""

    treatment: str
    outcome: str
    # Naive observational association (what a correlation-based model sees).
    correlation: float
    # Interventional effect after blocking back-door paths.
    ate: float
    ci_low: float
    ci_high: float
    adjustment_set: list[str]
    identified: bool
    # Why the two numbers differ.
    verdict: str
    confounders: list[str] = field(default_factory=list)
    mediators: list[str] = field(default_factory=list)
    refutations: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "treatment": self.treatment,
            "outcome": self.outcome,
            "correlation": round(self.correlation, 4),
            "ate": round(self.ate, 4),
            "ci": [round(self.ci_low, 4), round(self.ci_high, 4)],
            "adjustment_set": self.adjustment_set,
            "identified": self.identified,
            "verdict": self.verdict,
            "confounders": self.confounders,
            "mediators": self.mediators,
            "refutations": {k: round(v, 4) for k, v in self.refutations.items()},
        }


@dataclass
class RootCause:
    """Counterfactual attribution for one variable against an observed failure."""

    variable: str
    observed_value: float
    nominal_value: float
    deviation_sigma: float
    # How far the node sits from what its OWN PARENTS predict, in units of
    # its historical residual spread. This is the localiser: a victim of an
    # upstream fault looks abnormal but stays consistent with its inputs,
    # whereas the faulty component breaks its own structural equation.
    residual_sigma: float
    # P(failure would not have happened | this var had been nominal).
    necessity: float
    # P(failure happens | only this var is pushed to its observed value).
    sufficiency: float
    # Combined, normalised blame score.
    attribution: float
    path_to_failure: list[str] = field(default_factory=list)
    is_root: bool = False
    explained_by: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "variable": self.variable,
            "observed_value": round(self.observed_value, 4),
            "nominal_value": round(self.nominal_value, 4),
            "deviation_sigma": round(self.deviation_sigma, 3),
            "residual_sigma": round(self.residual_sigma, 3),
            "necessity": round(self.necessity, 4),
            "sufficiency": round(self.sufficiency, 4),
            "attribution": round(self.attribution, 4),
            "path_to_failure": self.path_to_failure,
            "is_root": self.is_root,
            "explained_by": self.explained_by,
        }


@dataclass
class Recommendation:
    """A candidate fix, with its predicted downstream consequences."""

    intervention: Intervention
    baseline_risk: float
    post_risk: float
    risk_reduction: float
    cost: float
    n_knobs: int
    effort_sigma: float
    feasible: bool
    # Predicted change in every other variable, so operators see side effects.
    side_effects: dict[str, float] = field(default_factory=dict)
    confidence_low: float = 0.0
    confidence_high: float = 0.0
    rationale: str = ""

    @property
    def efficiency(self) -> float:
        return self.risk_reduction / max(self.cost, 1e-9)

    def to_dict(self) -> dict[str, Any]:
        return {
            "intervention": self.intervention.to_dict(),
            "baseline_risk": round(self.baseline_risk, 4),
            "post_risk": round(self.post_risk, 4),
            "risk_reduction": round(self.risk_reduction, 4),
            "risk_ci": [round(self.confidence_low, 4), round(self.confidence_high, 4)],
            "cost": round(self.cost, 4),
            "n_knobs": self.n_knobs,
            "effort_sigma": round(self.effort_sigma, 3),
            "feasible": self.feasible,
            "efficiency": round(self.efficiency, 4),
            "side_effects": {k: round(v, 4) for k, v in self.side_effects.items()},
            "rationale": self.rationale,
        }


@dataclass
class Panel:
    """Aligned, model-ready view of heterogeneous inputs."""

    frame: pd.DataFrame
    variables: dict[str, Variable]
    # Columns derived from raw channels (lags, event decays) -> parent column.
    derived_from: dict[str, str] = field(default_factory=dict)
    sample_seconds: float = 1.0

    @property
    def columns(self) -> list[str]:
        return list(self.frame.columns)

    def values(self, cols: Sequence[str] | None = None) -> np.ndarray:
        cols = list(cols) if cols is not None else self.columns
        return self.frame[cols].to_numpy(dtype=float)

    def base_columns(self) -> list[str]:
        """Columns that correspond to real channels, not engineered lags."""
        return [c for c in self.frame.columns if c not in self.derived_from]
