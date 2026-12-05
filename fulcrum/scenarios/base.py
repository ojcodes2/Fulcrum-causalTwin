"""Ground-truth structural causal models used to generate realistic twin data.

These scenarios play two roles:

1. They emit *heterogeneous* raw streams (irregular sensors, event logs,
   categorical modes) so the ingestion layer has something real to do.
2. They hold a known DAG, so discovery can be scored honestly instead of
   being taken on faith.

The engine deliberately mixes confounders, mediators and colliders so that
observational correlation and interventional effect genuinely disagree.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

from fulcrum.core.types import KnowledgeBase, Variable

# A node equation receives: parent values (already lag-resolved), its own noise
# draw for this step, the step index, and its own previous value.
NodeFn = Callable[[dict, float, int, float], float]


@dataclass
class NodeSpec:
    name: str
    parents: dict[str, int]  # parent name -> lag in samples (0 = contemporaneous)
    fn: NodeFn
    noise_scale: float = 1.0
    noise_kind: str = "gauss"  # gauss | laplace | uniform | gamma
    init: float = 0.0
    clip: tuple[float, float] | None = None


@dataclass
class Fault:
    """A latent degradation injected into the ground-truth process."""

    name: str
    target: str            # node whose equation gets perturbed
    start: int
    ramp: int              # samples to reach full magnitude
    magnitude: float
    mode: str = "offset"   # offset | gain | noise
    description: str = ""

    def amount(self, t: int) -> float:
        if t < self.start:
            return 0.0
        if self.ramp <= 0:
            return self.magnitude
        return self.magnitude * min(1.0, (t - self.start) / self.ramp)


@dataclass
class Scenario:
    key: str
    title: str
    domain: str
    description: str
    variables: dict[str, Variable]
    nodes: dict[str, NodeSpec]
    kpi: str
    failure_threshold: float
    failure_direction: str = "above"  # above | below
    sample_seconds: float = 30.0
    # Channels emitted at a slower cadence than the base clock, name -> factor.
    slow_channels: dict[str, int] = field(default_factory=dict)
    # Channels delivered as an event log instead of a dense series.
    event_channels: list[str] = field(default_factory=list)
    # Channels delivered as categorical strings.
    categorical_channels: dict[str, list[str]] = field(default_factory=dict)
    faults: list[Fault] = field(default_factory=list)
    prior: KnowledgeBase = field(default_factory=KnowledgeBase)
    narrative: dict[str, str] = field(default_factory=dict)

    # ---------------------------------------------------------------- graph

    def true_edges(self) -> list[tuple[str, str]]:
        out = []
        for node in self.nodes.values():
            for p in node.parents:
                if (p, node.name) not in out:
                    out.append((p, node.name))
        return out

    def topo_order(self) -> list[str]:
        """Topological order over contemporaneous (lag-0) edges only."""
        pending = {n: {p for p, lag in s.parents.items() if lag == 0 and p in self.nodes}
                   for n, s in self.nodes.items()}
        order: list[str] = []
        while pending:
            ready = [n for n, ps in pending.items() if not ps - set(order)]
            if not ready:
                # Cycle through lag-0 edges should not happen; break defensively.
                ready = [next(iter(pending))]
            ready.sort()
            for n in ready:
                order.append(n)
                pending.pop(n)
        return order

    # ------------------------------------------------------------ simulate

    def _noise(self, rng: np.random.Generator, spec: NodeSpec) -> float:
        if spec.noise_kind == "laplace":
            return float(rng.laplace(0.0, spec.noise_scale / np.sqrt(2)))
        if spec.noise_kind == "uniform":
            b = spec.noise_scale * np.sqrt(3)
            return float(rng.uniform(-b, b))
        if spec.noise_kind == "gamma":
            k = 2.0
            return float((rng.gamma(k, 1.0) - k) * spec.noise_scale / np.sqrt(k))
        return float(rng.normal(0.0, spec.noise_scale))

    def simulate(
        self,
        n: int = 3000,
        seed: int = 0,
        faults: list[Fault] | None = None,
        interventions: dict[str, np.ndarray] | None = None,
        burn_in: int = 200,
    ) -> pd.DataFrame:
        """Run the ground-truth process forward.

        `interventions` maps a node name to a full-length array of forced
        values; those nodes have their incoming edges cut, which is exactly
        what `do()` means. This is how we build the interventional ground
        truth used to grade the causal engine.
        """
        rng = np.random.default_rng(seed)
        faults = faults if faults is not None else self.faults
        order = self.topo_order()
        total = n + burn_in
        hist = {name: np.full(total, spec.init, dtype=float)
                for name, spec in self.nodes.items()}

        fault_by_target: dict[str, list[Fault]] = {}
        for f in faults:
            fault_by_target.setdefault(f.target, []).append(f)

        for t in range(total):
            tt = t - burn_in  # fault clock starts after burn-in
            for name in order:
                spec = self.nodes[name]
                if interventions and name in interventions:
                    arr = interventions[name]
                    hist[name][t] = float(arr[min(max(tt, 0), len(arr) - 1)])
                    continue

                pvals = {}
                for p, lag in spec.parents.items():
                    idx = t - lag
                    pvals[p] = hist[p][idx] if idx >= 0 else self.nodes[p].init

                eps = self._noise(rng, spec)
                prev = hist[name][t - 1] if t > 0 else spec.init

                boost, gain = 0.0, 1.0
                for f in fault_by_target.get(name, []):
                    a = f.amount(tt)
                    if f.mode == "offset":
                        boost += a
                    elif f.mode == "gain":
                        gain *= 1.0 + a
                    elif f.mode == "noise":
                        eps *= 1.0 + a

                val = spec.fn(pvals, eps, max(tt, 0), prev) * gain + boost
                if spec.clip:
                    val = float(np.clip(val, *spec.clip))
                hist[name][t] = val

        frame = pd.DataFrame({k: v[burn_in:] for k, v in hist.items()})
        frame.index = pd.date_range(
            "2026-01-01", periods=n, freq=pd.Timedelta(seconds=self.sample_seconds)
        )
        frame.index.name = "timestamp"
        return frame

    # ------------------------------------------------------------- failure

    def failure_mask(self, frame: pd.DataFrame) -> np.ndarray:
        s = frame[self.kpi].to_numpy(dtype=float)
        if self.failure_direction == "above":
            return s > self.failure_threshold
        return s < self.failure_threshold

    def failure_rate(self, frame: pd.DataFrame) -> float:
        return float(self.failure_mask(frame).mean())

    # ----------------------------------------------------------- transport

    def emit_streams(self, frame: pd.DataFrame, seed: int = 0) -> dict:
        """Break the dense truth into the messy, heterogeneous feeds a real
        plant would actually hand you: multi-rate sensors with dropouts, an
        append-only event log, and categorical mode strings."""
        rng = np.random.default_rng(seed + 991)
        streams: dict = {"sensors": {}, "events": None, "modes": None}

        fast_cols = [
            c for c in frame.columns
            if c not in self.slow_channels
            and c not in self.event_channels
            and c not in self.categorical_channels
        ]
        fast = frame[fast_cols].copy()
        # Random dropouts: real telemetry loses samples.
        drop = rng.random(fast.shape) < 0.015
        fast = fast.mask(drop)
        streams["sensors"]["fast"] = fast

        for col, factor in self.slow_channels.items():
            if col not in frame.columns:
                continue
            sub = frame[[col]].iloc[::factor].copy()
            streams["sensors"][f"slow_{col}"] = sub

        if self.event_channels:
            rows = []
            for col in self.event_channels:
                if col not in frame.columns:
                    continue
                series = frame[col]
                fired = series.to_numpy() > 0.5
                for ts, val in zip(frame.index[fired], series.to_numpy()[fired]):
                    rows.append({"timestamp": ts, "event_type": col,
                                 "magnitude": float(val)})
            streams["events"] = (
                pd.DataFrame(rows).sort_values("timestamp").reset_index(drop=True)
                if rows else pd.DataFrame(columns=["timestamp", "event_type", "magnitude"])
            )

        if self.categorical_channels:
            data = {}
            for col, labels in self.categorical_channels.items():
                if col not in frame.columns:
                    continue
                vals = frame[col].to_numpy()
                edges = np.quantile(vals, np.linspace(0, 1, len(labels) + 1)[1:-1])
                idx = np.digitize(vals, edges)
                data[col] = [labels[min(i, len(labels) - 1)] for i in idx]
            streams["modes"] = pd.DataFrame(data, index=frame.index)

        return streams
