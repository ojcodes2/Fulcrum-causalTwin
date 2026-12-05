"""Fulcrum engine: orchestration and continuous updating.

Holds the live causal representation of one system and keeps it current as
new telemetry arrives. The expensive stages (structure learning, SCM
fitting) are cached and only redone when the data has actually moved,
because re-learning a graph on every batch is both wasteful and unstable.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import networkx as nx
import numpy as np
import pandas as pd

from fulcrum.core.types import (
    Intervention,
    KnowledgeBase,
    Panel,
    Recommendation,
    RootCause,
    Variable,
)
from fulcrum.discovery import CausalDiscovery, DiscoveryConfig, score_graph
from fulcrum.explain import AttributionConfig, RootCauseAnalyzer
from fulcrum.identify import effect_table, estimate_effect, to_dag
from fulcrum.ingest import IngestConfig, Ingestor
from fulcrum.recommend import InterventionRecommender, RecommendConfig
from fulcrum.scenarios import registry
from fulcrum.scm import SCMConfig, StructuralCausalModel


@dataclass
class EngineConfig:
    kpi: str = ""
    failure_threshold: float = 1.0
    failure_direction: str = "above"
    ingest: IngestConfig = field(default_factory=IngestConfig)
    discovery: DiscoveryConfig = field(default_factory=DiscoveryConfig)
    scm: SCMConfig = field(default_factory=SCMConfig)
    attribution: AttributionConfig = field(default_factory=AttributionConfig)
    recommend: RecommendConfig = field(default_factory=RecommendConfig)
    # Fraction of channels that must drift before structure is relearned.
    redicover_drift_fraction: float = 0.25
    # Length of the window treated as "now" when diagnosing.
    episode_length: int = 320
    # Length of the healthy baseline window.
    reference_length: int = 900


class CausalTwin:
    """A live causal digital twin of one system."""

    def __init__(self, variables: dict[str, Variable],
                 knowledge: KnowledgeBase | None = None,
                 config: EngineConfig | None = None):
        self.variables = variables
        self.knowledge = knowledge or KnowledgeBase()
        self.cfg = config or EngineConfig()

        self.panel: Panel | None = None
        self.graph: nx.DiGraph | None = None
        self.scm: StructuralCausalModel | None = None
        self.ingestor = Ingestor(variables, self.cfg.ingest)

        self._effects: pd.DataFrame | None = None
        self._diagnosis: list[RootCause] | None = None
        self._recommendations: list[Recommendation] | None = None
        self.timings: dict[str, float] = {}
        self.log: list[str] = []
        self.version: int = 0

    # ------------------------------------------------------------- build

    @classmethod
    def from_scenario(cls, key: str, n: int = 3000, seed: int = 1,
                      with_faults: bool = True,
                      config: EngineConfig | None = None) -> "CausalTwin":
        """Build a twin from one of the bundled synthetic systems."""
        sc = registry.get(key)
        cfg = config or EngineConfig()
        cfg.kpi = sc.kpi
        cfg.failure_threshold = sc.failure_threshold
        cfg.failure_direction = sc.failure_direction
        cfg.ingest.freq_seconds = sc.sample_seconds
        cfg.scm.kpi = sc.kpi
        cfg.scm.failure_threshold = sc.failure_threshold
        cfg.scm.failure_direction = sc.failure_direction

        twin = cls(sc.variables, sc.prior, cfg)
        twin.scenario = sc
        frame = sc.simulate(n=n, seed=seed, faults=sc.faults if with_faults else [])
        twin.truth_frame = frame
        twin.ingest(sc.emit_streams(frame, seed=seed))
        return twin

    # ------------------------------------------------- serialisation

    def __getstate__(self) -> dict:
        """Pickle everything except the scenario.

        A Scenario carries its structural equations as Python lambdas, which
        cannot be pickled, and there is no reason to: scenarios are
        deterministic and reconstructible from the registry by key. The
        expensive parts -- the learned graph and the fitted models -- are
        what we actually want to persist.
        """
        state = self.__dict__.copy()
        sc = state.pop("scenario", None)
        state["_scenario_key"] = getattr(sc, "key", None)
        return state

    def __setstate__(self, state: dict) -> None:
        key = state.pop("_scenario_key", None)
        self.__dict__.update(state)
        if key:
            self.scenario = registry.get(key)

    def ingest(self, streams: dict) -> Panel:
        t0 = time.time()
        self.panel = self.ingestor.run(streams)
        self.timings["ingest"] = time.time() - t0
        self.log.append(
            f"ingested {self.panel.frame.shape[0]} samples x "
            f"{self.panel.frame.shape[1]} channels")
        self._invalidate()
        return self.panel

    def _invalidate(self) -> None:
        self._effects = None
        self._diagnosis = None
        self._recommendations = None

    # ---------------------------------------------------------- discover

    def discover(self, force: bool = False) -> nx.DiGraph:
        if self.graph is not None and not force:
            return self.graph
        assert self.panel is not None, "ingest data first"
        t0 = time.time()
        disc = CausalDiscovery(self.cfg.discovery, self.knowledge)
        self.graph = disc.fit(self.panel, healthy_mask=self._healthy_mask())
        self.discovery_report = disc.report_
        self.timings["discover"] = time.time() - t0
        self.version += 1
        self.log.append(
            f"discovered {self.graph.number_of_edges()} edges over "
            f"{self.graph.number_of_nodes()} nodes "
            f"(v{self.version}, {self.timings['discover']:.1f}s)")
        self.scm = None
        self._invalidate()
        return self.graph

    def _healthy_mask(self, frac: float = 0.45) -> np.ndarray | None:
        """A contiguous stretch of known-good operation, for structure learning.

        Selecting scattered rows where the KPI happened to be in bounds is
        not enough: a developing fault inflates its channel long before the
        KPI breaches, so most "healthy" rows still carry the fault's
        variance, and that variance drowns out the ordinary parents of the
        affected channel. A contiguous window placed where the system was
        genuinely quiet gives the discovery methods a clean view of normal
        structure. In production this is the period an operator marks as
        known-good; here we locate it automatically.
        """
        f = self.panel.frame
        kpi = self.cfg.kpi
        if kpi not in f.columns or len(f) < 600:
            return None
        viol = (f[kpi] > self.cfg.failure_threshold
                if self.cfg.failure_direction == "above"
                else f[kpi] < self.cfg.failure_threshold).astype(float)
        w = max(int(len(f) * frac), 400)
        if w >= len(f):
            return None
        roll = viol.rolling(w).mean().to_numpy()
        end = int(np.nanargmin(roll[w - 1:])) + w
        mask = np.zeros(len(f), dtype=bool)
        mask[end - w:end] = True
        # Also admit quiet rows outside that window. The contiguous block
        # alone is small enough that the extra sampling noise costs more
        # precision than the cleaner view buys back.
        mask |= ~viol.to_numpy().astype(bool)
        return mask if 0.2 < mask.mean() < 0.99 else None

    def fit(self, force: bool = False) -> StructuralCausalModel:
        if self.scm is not None and not force:
            return self.scm
        assert self.panel is not None
        G = self.discover()
        t0 = time.time()
        cfg = self.cfg.scm
        cfg.kpi = self.cfg.kpi
        cfg.failure_threshold = self.cfg.failure_threshold
        cfg.failure_direction = self.cfg.failure_direction
        self.scm = StructuralCausalModel(cfg, self.variables).fit(self.panel, G)
        self.timings["fit_scm"] = time.time() - t0
        self.log.append(
            f"fitted SCM, mean R2 {self.scm.report_['mean_r2']:.3f} "
            f"({self.timings['fit_scm']:.1f}s)")
        self._invalidate()
        return self.scm

    # ------------------------------------------------------------ update

    def update(self, streams: dict, relearn: bool | None = None) -> dict:
        """Fold in newly arrived telemetry.

        Structure is only relearned when enough channels have genuinely
        shifted. A causal graph that is re-estimated from scratch on every
        batch flickers between near-equivalent structures and destroys the
        operator's trust in it.
        """
        prev = self.panel.frame if self.panel else None
        new_panel = self.ingestor.run(streams)
        if prev is not None:
            merged = pd.concat([prev, new_panel.frame])
            merged = merged[~merged.index.duplicated(keep="last")].sort_index()
            new_panel = Panel(frame=merged, variables=new_panel.variables,
                              derived_from=new_panel.derived_from,
                              sample_seconds=new_panel.sample_seconds)
        self.panel = new_panel

        drift = self.ingestor.drift(self.panel)
        frac = float(drift["drifting"].mean()) if len(drift) else 0.0
        should = (frac >= self.cfg.redicover_drift_fraction
                  if relearn is None else relearn)

        self._invalidate()
        if should:
            self.log.append(
                f"{frac:.0%} of channels drifted -> relearning structure")
            self.discover(force=True)
            self.fit(force=True)
        else:
            self.log.append(
                f"{frac:.0%} of channels drifted -> keeping graph v{self.version}, "
                "refitting equations")
            if self.graph is not None:
                self.fit(force=True)

        return {"drift_fraction": frac, "relearned": bool(should),
                "version": self.version,
                "drifting_channels": drift[drift["drifting"]]["channel"].tolist()}

    # ----------------------------------------------------------- windows

    def episode(self, end: int | None = None) -> pd.DataFrame:
        """The stretch of recent history currently under investigation."""
        f = self.panel.frame
        end = len(f) if end is None else end
        start = max(0, end - self.cfg.episode_length)
        return f.iloc[start:end]

    def reference(self) -> pd.DataFrame:
        """The healthiest stretch available, used as the 'normal' baseline.

        We pick the window with the lowest KPI violation rate rather than
        simply taking the start of the series, so the baseline is actually
        healthy even if the recording begins mid-incident.
        """
        f = self.panel.frame
        kpi, L = self.cfg.kpi, self.cfg.reference_length
        if kpi not in f.columns or len(f) <= L:
            return f.iloc[: max(len(f) // 3, 10)]
        viol = (f[kpi] > self.cfg.failure_threshold
                if self.cfg.failure_direction == "above"
                else f[kpi] < self.cfg.failure_threshold).astype(float)
        roll = viol.rolling(L).mean()
        end = int(np.nanargmin(roll.to_numpy()[L - 1:])) + L
        return f.iloc[end - L:end]

    def risk_now(self) -> float:
        scm = self.fit()
        return scm.risk(self.episode())

    # ---------------------------------------------------------- analysis

    def effects(self, refresh: bool = False) -> pd.DataFrame:
        if self._effects is not None and not refresh:
            return self._effects
        G = self.discover()
        t0 = time.time()
        self._effects = effect_table(self.panel.frame, G, self.cfg.kpi,
                                     n_boot=12)
        self.timings["effects"] = time.time() - t0
        return self._effects

    def effect(self, treatment: str, outcome: str | None = None):
        G = self.discover()
        return estimate_effect(self.panel.frame, G, treatment,
                               outcome or self.cfg.kpi, n_boot=24,
                               run_refutations=True)

    def diagnose(self, end: int | None = None, refresh: bool = False
                 ) -> list[RootCause]:
        if self._diagnosis is not None and not refresh and end is None:
            return self._diagnosis
        scm = self.fit()
        t0 = time.time()
        analyzer = RootCauseAnalyzer(scm, self.graph, self.cfg.attribution)
        out = analyzer.analyze(self.episode(end), self.reference())
        self.timings["diagnose"] = time.time() - t0
        if end is None:
            self._diagnosis = out
        return out

    def recommend(self, end: int | None = None, top_k: int = 5,
                  refresh: bool = False) -> list[Recommendation]:
        if self._recommendations is not None and not refresh and end is None:
            return self._recommendations
        scm = self.fit()
        t0 = time.time()
        rec = InterventionRecommender(scm, self.graph, self.variables,
                                      self.cfg.recommend)
        out = rec.recommend(self.episode(end), top_k=top_k)
        self.timings["recommend"] = time.time() - t0
        self.recommend_trace = rec.trace_
        if end is None:
            self._recommendations = out
        return out

    def simulate_intervention(self, assignments: dict[str, float],
                              end: int | None = None) -> dict:
        """Answer one explicit what-if, with its downstream consequences."""
        scm = self.fit()
        ep = self.episode(end)
        iv = Intervention(assignments, 0, "manual")
        after = scm.counterfactual(ep, iv)
        base_risk, new_risk = scm.risk(ep), scm.risk(after)
        deltas = {}
        for c in after.columns:
            sd = float(ep[c].std()) + 1e-12
            deltas[c] = {
                "before": float(ep[c].mean()),
                "after": float(after[c].mean()),
                "delta_sigma": float((after[c].mean() - ep[c].mean()) / sd),
            }
        return {
            "assignments": assignments,
            "baseline_risk": base_risk,
            "post_risk": new_risk,
            "risk_reduction": base_risk - new_risk,
            "channels": deltas,
            "before": ep,
            "after": after,
        }

    # ------------------------------------------------------------ report

    def graph_payload(self) -> dict:
        G = self.discover()
        dag = to_dag(G)
        kpi = self.cfg.kpi
        nodes = []
        for n in G.nodes:
            var = self.variables.get(n)
            upstream = (kpi in dag and n in dag and n != kpi
                        and nx.has_path(dag, n, kpi))
            nodes.append({
                "id": n,
                "kind": var.kind.value if var else "sensor",
                "unit": var.unit if var else "",
                "description": var.description if var else "",
                "actionable": bool(var.actionable) if var else False,
                "is_kpi": n == kpi,
                "affects_kpi": bool(upstream),
                "in_degree": G.in_degree(n),
                "out_degree": G.out_degree(n),
            })
        edges = [{"source": u, "target": v,
                  "lag": d.get("lag", 0),
                  "confidence": d.get("confidence", 0.0),
                  "origin": d.get("origin", "discovered"),
                  "evidence": d.get("evidence", {})}
                 for u, v, d in G.edges(data=True)]
        return {"nodes": nodes, "edges": edges, "version": self.version}

    def score_against_truth(self) -> dict | None:
        """Only available for the bundled scenarios, which know their DAG."""
        sc = getattr(self, "scenario", None)
        if sc is None or self.graph is None:
            return None
        return score_graph(self.graph, sc.true_edges(), list(self.graph.nodes))

    def summary(self) -> dict:
        out = {
            "n_samples": int(len(self.panel.frame)) if self.panel else 0,
            "n_channels": int(self.panel.frame.shape[1]) if self.panel else 0,
            "kpi": self.cfg.kpi,
            "threshold": self.cfg.failure_threshold,
            "direction": self.cfg.failure_direction,
            "graph_version": self.version,
            "timings": {k: round(v, 2) for k, v in self.timings.items()},
            "log": self.log[-12:],
        }
        if self.graph is not None:
            out["n_edges"] = self.graph.number_of_edges()
            out["discovery"] = getattr(self, "discovery_report", {})
        if self.scm is not None:
            out["scm"] = {k: v for k, v in self.scm.report_.items() if k != "fits"}
        sc = getattr(self, "scenario", None)
        if sc is not None:
            out["scenario"] = {"key": sc.key, "title": sc.title,
                               "domain": sc.domain, "narrative": sc.narrative}
            out["truth_score"] = self.score_against_truth()
        return out
