"""End-to-end tests.

These build a real twin (discovery + one model per node), so they are slow.
Run them with `pytest -m slow`, or skip with `pytest -m "not slow"`.
"""

from __future__ import annotations

import networkx as nx
import numpy as np
import pytest

from fulcrum.core.types import Intervention
from fulcrum.engine import CausalTwin, EngineConfig
from fulcrum.recommend import InterventionRecommender

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def twin() -> CausalTwin:
    cfg = EngineConfig()
    cfg.discovery.n_bootstrap = 1  # keep the fixture affordable
    t = CausalTwin.from_scenario("cloud", n=2600, seed=1, config=cfg)
    t.fit()
    return t


def test_pipeline_produces_a_usable_graph(twin):
    G = twin.graph
    assert nx.is_directed_acyclic_graph(
        nx.DiGraph([(u, v) for u, v, d in G.edges(data=True)
                    if d.get("lag", 0) == 0])), \
        "the contemporaneous subgraph must be acyclic"
    assert G.number_of_edges() > 10
    score = twin.score_against_truth()
    assert score["f1"] > 0.45, f"discovery collapsed: F1={score['f1']}"


def test_episode_is_worse_than_reference(twin):
    assert twin.scm.risk(twin.episode()) > twin.scm.risk(twin.reference())


def test_root_cause_prefers_residuals_over_deviation(twin):
    """The loudest channel must not automatically be blamed."""
    causes = twin.diagnose()
    by_dev = max(causes, key=lambda c: abs(c.deviation_sigma))
    roots = [c for c in causes if c.is_root]
    assert roots, "no intrinsic fault found at all"
    # The single most deviant channel is a symptom in this scenario.
    assert not by_dev.is_root or by_dev.variable in {
        f.target for f in twin.scenario.faults}


def test_root_cause_finds_an_injected_fault(twin):
    truth = {f.target for f in twin.scenario.faults}
    flagged = {c.variable for c in twin.diagnose() if c.is_root}
    assert flagged & truth, (
        f"none of the injected faults {truth} were localised; got {flagged}")


def test_symptoms_have_small_structural_residuals(twin):
    """Pure downstream channels should stay consistent with their inputs."""
    causes = {c.variable: c for c in twin.diagnose()}
    truth = {f.target for f in twin.scenario.faults}
    downstream = [c for v, c in causes.items()
                  if v not in truth and abs(c.deviation_sigma) > 5]
    assert downstream, "expected some strongly deviating symptoms"
    assert all(abs(c.residual_sigma) < 3.0 for c in downstream), \
        "a symptom is being reported as structurally broken"


def test_decoy_variable_has_no_interventional_effect(twin):
    """The scenario's decoy is highly correlated and causally inert."""
    decoy = twin.scenario.narrative["decoy"]
    eff = twin.effects()
    row = eff[eff["variable"] == decoy]
    if not len(row):
        pytest.skip(f"{decoy} not present in the discovered graph")
    r = row.iloc[0]
    assert abs(r["correlation"]) > 0.3, "the decoy should look tempting"
    assert abs(r["ate_per_sigma"]) < 0.05, \
        f"{decoy} should be causally inert, got {r['ate_per_sigma']}"


def test_intervening_on_a_leaf_changes_nothing_upstream(twin):
    """do() on a childless node must not move the KPI."""
    G = twin.graph
    leaves = [n for n in G.nodes if G.out_degree(n) == 0
              and n != twin.cfg.kpi]
    if not leaves:
        pytest.skip("no leaf nodes")
    node = leaves[0]
    ep = twin.episode()
    base = twin.scm.risk(ep)
    shifted = float(ep[node].mean() + 2 * ep[node].std())
    after = twin.scm.counterfactual(ep, Intervention({node: shifted}))
    assert twin.scm.risk(after) == pytest.approx(base, abs=1e-9)


def test_recommender_only_proposes_actionable_knobs(twin):
    rec = InterventionRecommender(twin.scm, twin.graph, twin.variables)
    for name in rec.candidates():
        assert twin.variables[name].actionable
        assert nx.has_path(twin.graph, name, twin.cfg.kpi)


def test_recommendation_actually_reduces_simulated_risk(twin):
    recs = twin.recommend(top_k=3, refresh=True)
    if not recs:
        pytest.skip("no actionable path to the KPI in this graph")
    best = recs[0]
    assert best.risk_reduction > 0.0
    assert best.post_risk < best.baseline_risk
    # Re-simulating the proposal must reproduce the claimed risk.
    out = twin.simulate_intervention(best.intervention.assignments)
    assert out["post_risk"] == pytest.approx(best.post_risk, abs=0.08)


def test_counterfactual_is_deterministic(twin):
    """Same episode, same intervention, same answer."""
    ep = twin.episode()
    iv = Intervention({})
    a = twin.scm.counterfactual(ep, iv, seed=0)
    b = twin.scm.counterfactual(ep, iv, seed=999)
    np.testing.assert_allclose(a[twin.cfg.kpi].to_numpy(),
                               b[twin.cfg.kpi].to_numpy())


def test_null_intervention_reproduces_the_episode(twin):
    """Abduction then replay with no change must recover the original."""
    ep = twin.episode()
    out = twin.scm.counterfactual(ep, Intervention({}))
    kpi = twin.cfg.kpi
    np.testing.assert_allclose(out[kpi].to_numpy(), ep[kpi].to_numpy(),
                               atol=1e-6)


def test_update_keeps_the_twin_consistent(twin):
    before = twin.version
    sc = twin.scenario
    frame = sc.simulate(n=400, seed=77)
    info = twin.update(sc.emit_streams(frame, seed=77), relearn=False)
    assert info["version"] == before, "structure should be reused"
    assert twin.scm is not None
    assert len(twin.panel.frame) > 2000
