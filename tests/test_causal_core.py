"""Tests for the causal machinery.

These check causal *correctness* on structures where the right answer is
known analytically, rather than just checking that the code runs.
"""

from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd
import pytest

from fulcrum.core.types import Intervention, KnowledgeBase, Variable, VarKind
from fulcrum.discovery import score_graph
from fulcrum.identify import (
    classify_relationship,
    estimate_effect,
    find_adjustment_set,
    is_valid_adjustment,
    to_dag,
)
from fulcrum.ingest import IngestConfig, Ingestor
from fulcrum.scenarios import registry


# --------------------------------------------------------------- fixtures

@pytest.fixture(scope="module")
def confounded_data() -> pd.DataFrame:
    """Z -> X -> Y and Z -> Y.

    X's true effect on Y is 1.0, but Z inflates the naive association.
    """
    rng = np.random.default_rng(0)
    n = 4000
    z = rng.normal(size=n)
    x = 2.0 * z + rng.normal(scale=1.0, size=n)
    y = 1.0 * x + 3.0 * z + rng.normal(scale=1.0, size=n)
    return pd.DataFrame({"Z": z, "X": x, "Y": y})


@pytest.fixture(scope="module")
def confounded_graph() -> nx.DiGraph:
    G = nx.DiGraph()
    G.add_edges_from([("Z", "X"), ("X", "Y"), ("Z", "Y")])
    return G


# --------------------------------------------------------- identification

def test_backdoor_set_blocks_the_confounder(confounded_graph):
    adj, ok = find_adjustment_set(confounded_graph, "X", "Y")
    assert ok
    assert adj == ["Z"], "Z is the only back-door path and must be adjusted for"


def test_empty_set_is_invalid_when_confounded(confounded_graph):
    assert not is_valid_adjustment(confounded_graph, "X", "Y", set())
    assert is_valid_adjustment(confounded_graph, "X", "Y", {"Z"})


def test_mediator_is_never_adjusted_for():
    """X -> M -> Y. Adjusting for M would block the very effect we want."""
    G = nx.DiGraph([("X", "M"), ("M", "Y")])
    adj, ok = find_adjustment_set(G, "X", "Y")
    assert ok
    assert "M" not in adj


def test_adjusted_estimate_recovers_the_true_effect(confounded_data,
                                                    confounded_graph):
    est = estimate_effect(confounded_data, confounded_graph, "X", "Y",
                          n_boot=12, nonlinear=False)
    sd_x = confounded_data["X"].std()
    sd_y = confounded_data["Y"].std()
    # True effect is 1.0 per unit of X, expressed per sigma of X in sigma of Y.
    expected = 1.0 * sd_x / sd_y
    assert est.ate == pytest.approx(expected, abs=0.08)
    # The naive association is substantially larger than the causal effect.
    assert abs(est.correlation) > abs(est.ate) + 0.1


def test_pure_descendant_has_exactly_zero_effect():
    """Y -> S. S is a symptom; intervening on it cannot move Y."""
    G = nx.DiGraph([("X", "Y"), ("Y", "S")])
    rng = np.random.default_rng(1)
    n = 3000
    x = rng.normal(size=n)
    y = 2 * x + rng.normal(scale=0.5, size=n)
    s = 3 * y + rng.normal(scale=0.5, size=n)
    df = pd.DataFrame({"X": x, "Y": y, "S": s})

    est = estimate_effect(df, G, "S", "Y", n_boot=8)
    assert est.ate == 0.0, "clamping a downstream reading cannot move its cause"
    assert abs(est.correlation) > 0.8, "the symptom is highly correlated"
    assert "REVERSE" in est.verdict


def test_relationship_roles():
    G = nx.DiGraph([("Z", "X"), ("Z", "Y"), ("X", "M"), ("M", "Y")])
    r = classify_relationship(G, "X", "Y")
    assert r["role"] == "indirect_cause"
    assert r["mediators"] == ["M"]
    assert r["confounders"] == ["Z"]

    r2 = classify_relationship(G, "Y", "X")
    assert r2["role"] == "reverse"


def test_to_dag_breaks_lagged_feedback_only():
    """A lagged return edge may close a loop; it is the one to drop."""
    G = nx.DiGraph()
    G.add_edge("wear", "maint", lag=1, confidence=0.9)
    G.add_edge("maint", "wear", lag=0, confidence=0.8)
    dag = to_dag(G)
    assert nx.is_directed_acyclic_graph(dag)
    assert dag.has_edge("maint", "wear"), "contemporaneous edge is kept"
    assert not dag.has_edge("wear", "maint")


# ------------------------------------------------------------- ingestion

def test_ingestion_aligns_heterogeneous_streams():
    sc = registry.get("cloud")
    frame = sc.simulate(n=600, seed=3)
    streams = sc.emit_streams(frame, seed=3)
    panel = Ingestor(sc.variables,
                     IngestConfig(freq_seconds=sc.sample_seconds)).run(streams)

    assert not panel.frame.isna().any().any(), "panel must be gap-free"
    assert len(panel.frame) >= 500
    # Event channels become an impulse plus a decay feature.
    assert "deploy" in panel.frame.columns
    assert "deploy__recency" in panel.frame.columns
    assert panel.derived_from["deploy__recency"] == "deploy"


def test_drift_detection_flags_the_faulted_channel():
    sc = registry.get("energy")
    frame = sc.simulate(n=2600, seed=2)
    ing = Ingestor(sc.variables, IngestConfig(freq_seconds=sc.sample_seconds))
    panel = ing.run(sc.emit_streams(frame, seed=2))
    drift = ing.drift(panel)
    drifting = set(drift[drift["drifting"]]["channel"])
    targets = {f.target for f in sc.faults}
    assert drifting & targets, f"expected drift in one of {targets}"


# -------------------------------------------------------------- scenarios

@pytest.mark.parametrize("key", registry.available())
def test_scenarios_are_calibrated(key):
    """Healthy when clean, genuinely broken under the injected faults."""
    sc = registry.get(key)
    clean = sc.simulate(n=3000, seed=5, faults=[])
    faulty = sc.simulate(n=3000, seed=5)

    clean_rate = sc.failure_rate(clean)
    fault_rate = sc.failure_rate(faulty)
    assert clean_rate < 0.03, f"{key} fails too often when healthy"
    assert fault_rate > 0.04, f"{key} does not actually break"
    assert fault_rate > clean_rate * 3

    assert np.isfinite(faulty.to_numpy()).all()
    assert not (faulty.std() < 1e-9).any(), "degenerate channel"


@pytest.mark.parametrize("key", registry.available())
def test_no_node_is_deterministic_given_parents(key):
    """Near-deterministic equations break faithfulness and positivity."""
    from sklearn.ensemble import HistGradientBoostingRegressor

    sc = registry.get(key)
    frame = sc.simulate(n=2000, seed=7)
    for name, spec in sc.nodes.items():
        if not spec.parents:
            continue
        X = np.column_stack([frame[p].shift(l).bfill()
                             for p, l in spec.parents.items()])
        y = frame[name].to_numpy()
        r2 = HistGradientBoostingRegressor(max_iter=80).fit(X, y).score(X, y)
        assert r2 < 0.99, f"{key}.{name} is deterministic given parents (R2={r2:.3f})"


def test_ground_truth_graph_is_acyclic_except_through_lags():
    for key in registry.available():
        sc = registry.get(key)
        contemp = nx.DiGraph()
        contemp.add_nodes_from(sc.nodes)
        for n, spec in sc.nodes.items():
            for p, lag in spec.parents.items():
                if lag == 0:
                    contemp.add_edge(p, n)
        assert nx.is_directed_acyclic_graph(contemp), \
            f"{key} has a contemporaneous cycle"


# --------------------------------------------------------------- scoring

def test_score_graph_counts_reversals():
    truth = [("A", "B"), ("B", "C")]
    G = nx.DiGraph([("B", "A"), ("B", "C")])
    s = score_graph(G, truth, ["A", "B", "C"])
    assert s["true_positives"] == 1
    assert s["reversed"] == 1
    assert s["skeleton_recall"] == 1.0, "skeleton is perfect despite the flip"


def test_knowledge_base_constraints():
    kb = KnowledgeBase(roots=["a"], sinks=["z"],
                       forbidden_edges=[("b", "c")],
                       tiers={"a": 0, "b": 1, "c": 2, "z": 3})
    assert not kb.allows("b", "a"), "nothing may cause a declared root"
    assert not kb.allows("z", "b"), "a declared sink causes nothing"
    assert not kb.allows("b", "c"), "explicitly forbidden"
    assert not kb.allows("c", "b"), "tier order violated"
    assert kb.allows("a", "c")
