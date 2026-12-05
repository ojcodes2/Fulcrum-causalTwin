"""End-to-end Fulcrum walkthrough on a bundled scenario.

Runs the full pipeline the way the API and UI do, and prints the evidence
at every stage: discovered structure scored against the known DAG,
correlation versus intervention, root-cause attribution, and the smallest
intervention that clears the failure.
"""

from __future__ import annotations

import argparse
import warnings

import numpy as np
import pandas as pd

from fulcrum.engine import CausalTwin, EngineConfig
from fulcrum.explain import RootCauseAnalyzer
from fulcrum.recommend import InterventionRecommender
from fulcrum.scenarios import registry

warnings.filterwarnings("ignore")
pd.set_option("display.width", 200)
pd.set_option("display.max_colwidth", 54)

RULE = "=" * 78


def section(title: str) -> None:
    print(f"\n{RULE}\n{title}\n{RULE}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("scenario", nargs="?", default="cloud",
                    choices=registry.available())
    ap.add_argument("-n", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--quick", action="store_true",
                    help="fewer bootstraps, coarser intervention grid")
    args = ap.parse_args()

    cfg = EngineConfig()
    if args.quick:
        cfg.discovery.n_bootstrap = 1
        cfg.recommend.grid_points = 5
        cfg.recommend.max_knobs = 2

    sc = registry.get(args.scenario)
    section(f"{sc.title}  [{sc.domain}]")
    print(sc.description)
    print(f"\nKPI: {sc.kpi} {sc.failure_direction} {sc.failure_threshold}")
    print("Injected faults (hidden from the algorithms):")
    for f in sc.faults:
        print(f"  - {f.name} -> {f.target} @ t={f.start}: {f.description}")

    twin = CausalTwin.from_scenario(args.scenario, n=args.n, seed=args.seed,
                                    config=cfg)

    # ---------------------------------------------------------- ingest
    section("1. INGESTION  (heterogeneous feeds -> one aligned panel)")
    rep = twin.ingestor.report_
    print(f"samples={rep['n_samples']}  channels={rep['n_channels']}  "
          f"grid={rep['grid_seconds']}s")
    print(f"event channels : {rep['event_channels']}")
    print(f"mode channels  : {rep['mode_channels']}")
    worst = sorted(rep["imputed_fraction"].items(), key=lambda kv: -kv[1])[:5]
    print(f"most-imputed   : {[(k, f'{v:.1%}') for k, v in worst]}")

    # -------------------------------------------------------- discover
    section("2. CAUSAL DISCOVERY  (ensemble, scored against the true DAG)")
    twin.discover()
    d = twin.discovery_report
    print(f"candidate edges considered : {d['candidate_edges']}")
    print(f"edges kept                 : {d['kept_edges']}")
    print(f"per-method raw edge counts : {d['method_edge_counts']}")
    print(f"differenced (integrators)  : {d['differenced']}")
    s = twin.score_against_truth()
    print(f"\nprecision={s['precision']:.2f}  recall={s['recall']:.2f}  "
          f"F1={s['f1']:.2f}  SHD={s['shd']}  reversed={s['reversed']}")
    print(f"missed edges  : {s['missing'][:6]}")
    print(f"spurious edges: {s['spurious'][:6]}")

    # ------------------------------------------------------------- scm
    section("3. STRUCTURAL MODEL")
    scm = twin.fit()
    print(f"nodes={scm.report_['n_nodes']}  roots={scm.report_['n_roots']}  "
          f"mean R2={scm.report_['mean_r2']:.3f}")
    print(f"poorly explained nodes: {scm.report_['weak_nodes']}")

    # --------------------------------------------- correlation vs cause
    section("4. CORRELATION vs CAUSATION  (the headline question)")
    eff = twin.effects()
    cols = ["variable", "correlation", "ate_per_sigma", "overlap_r2", "verdict"]
    print(eff[cols].head(12).to_string(index=False))

    traps = eff[eff["verdict"].isin(
        ["SPURIOUS", "SIGN FLIP", "INFLATED", "INERT"])]
    if len(traps):
        print("\nVariables that would mislead a correlation-based model:")
        for _, r in traps.head(4).iterrows():
            print(f"  - {r['variable']}: corr={r['correlation']:+.2f} but "
                  f"do()-effect={r['ate_per_sigma']:+.3f}\n      {r['detail']}")

    # ------------------------------------------------------- diagnosis
    section("5. ROOT CAUSE  (why is it failing, right now?)")
    print(f"episode risk = {twin.risk_now():.1%}   "
          f"(reference window risk = {scm.risk(twin.reference()):.1%})")
    causes = twin.diagnose()
    df = RootCauseAnalyzer.to_frame(causes)
    show = ["variable", "deviation_sigma", "residual_sigma", "necessity",
            "sufficiency", "attribution", "is_root"]
    print("\n" + df[show].head(8).to_string(index=False))
    print(f"\nTRUE injected fault targets: {[f.target for f in sc.faults]}")
    found = [c.variable for c in causes if c.is_root]
    print(f"flagged as intrinsically faulty: {found}")
    print("\n" + RootCauseAnalyzer.narrative(causes, sc.kpi))

    # --------------------------------------------------- recommendation
    section("6. SMALLEST EFFECTIVE INTERVENTION")
    recs = twin.recommend(top_k=5)
    if not recs:
        print("no actionable knob reaches the KPI in the discovered graph")
    else:
        print(InterventionRecommender.to_frame(recs).to_string(index=False))
        best = recs[0]
        print(f"\nRECOMMENDED: {best.rationale}")
        print(f"  knobs={best.n_knobs}  effort={best.effort_sigma:.2f}sigma  "
              f"cost={best.cost:.2f}  clears target={best.feasible}")
        if best.side_effects:
            print("  predicted downstream effects:")
            for k, v in list(best.side_effects.items())[:6]:
                print(f"    {k:<28} {v:+.2f} sigma")

    # ------------------------------------------------------- what-if
    section("7. EXPLICIT WHAT-IF")
    knobs = InterventionRecommender(
        scm, twin.graph, twin.variables).candidates()
    if knobs:
        k = knobs[0]
        cur = float(twin.episode()[k].mean())
        sd = float(twin.panel.frame[k].std())
        for mult in (-1.5, 1.5):
            out = twin.simulate_intervention({k: cur + mult * sd})
            print(f"do({k} = {cur + mult * sd:.3f})  "
                  f"risk {out['baseline_risk']:.1%} -> {out['post_risk']:.1%}")

    # ---------------------------------------------------------- update
    section("8. CONTINUOUS UPDATE")
    more = sc.simulate(n=600, seed=args.seed + 50)
    info = twin.update(sc.emit_streams(more, seed=args.seed + 50))
    print(f"drift fraction={info['drift_fraction']:.0%}  "
          f"relearned={info['relearned']}  graph version={info['version']}")
    print(f"drifting channels: {info['drifting_channels'][:8]}")

    section("TIMINGS (seconds)")
    print(twin.summary()["timings"])


if __name__ == "__main__":
    main()
