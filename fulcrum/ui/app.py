"""Fulcrum dashboard (legacy Streamlit fallback)."""

from __future__ import annotations

import warnings

import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from fulcrum.ui.client import ApiClient, LocalClient

warnings.filterwarnings("ignore")

st.set_page_config(page_title="fulcrum", page_icon="🔗", layout="wide")

VERDICT_COLOR = {
    "GENUINE": "#1a9850", "MASKED": "#66bd63", "INFLATED": "#fdae61",
    "SPURIOUS": "#d73027", "SIGN FLIP": "#a50026", "INERT": "#999999",
    "NEGLIGIBLE": "#bbbbbb", "WEAK OVERLAP": "#8c6bb1",
    "UNCERTAIN": "#9ecae1", "NOT IDENTIFIED": "#777777",
    "REVERSE": "#762a83", "UNSTABLE": "#777777",
}
KIND_COLOR = {
    "exogenous": "#8da0cb", "actuator": "#66c2a5", "sensor": "#b3b3b3",
    "event": "#ffd92f", "state": "#e78ac3", "kpi": "#fc8d62",
}


@st.cache_resource(show_spinner=False)
def get_local(n: int, seed: int) -> LocalClient:
    return LocalClient(n=n, seed=seed)


def get_client():
    mode = st.session_state.get("mode", "In-process")
    if mode == "REST API":
        return ApiClient(st.session_state.get("api_url", "http://127.0.0.1:8000"))
    return get_local(st.session_state.get("n", 3000),
                     st.session_state.get("seed", 1))


# --------------------------------------------------------------- sidebar

st.sidebar.title("Fulcrum")
st.sidebar.caption("Causal digital twin: why a system is failing, and the "
                   "smallest change that fixes it.")

st.session_state.setdefault("mode", "In-process")
st.sidebar.radio("Backend", ["In-process", "REST API"], key="mode",
                 help="In-process runs the engine here. REST API calls the "
                      "FastAPI service (start it with `fulcrum serve`).")
if st.session_state["mode"] == "REST API":
    st.sidebar.text_input("API URL", "http://127.0.0.1:8000", key="api_url")
else:
    st.sidebar.slider("History length (samples)", 1500, 6000, 3000, 500, key="n")
    st.sidebar.number_input("Seed", 0, 9999, 1, key="seed")

client = get_client()

try:
    scenarios = client.scenarios()
except Exception as exc:
    st.error(f"Cannot reach backend: {exc}")
    st.stop()

keys = [s["key"] for s in scenarios]
labels = {s["key"]: f"{s['title']} ({s['domain']})" for s in scenarios}
scenario_key = st.sidebar.selectbox("System", keys,
                                    format_func=lambda k: labels[k])
meta = next(s for s in scenarios if s["key"] == scenario_key)

st.sidebar.markdown("---")
st.sidebar.markdown(f"**KPI** `{meta['kpi']}` {meta['direction']} "
                    f"{meta['threshold']}")
st.sidebar.caption(meta["description"])

with st.sidebar.expander("Injected faults (ground truth)"):
    for f in meta["faults"]:
        st.markdown(f"**{f['name']}** → `{f['target']}`  \n{f['description']}")


def build_twin():
    with st.spinner("Ingesting, discovering structure and fitting the "
                    "structural model… (first run takes a minute)"):
        return client.summary(scenario_key)


summary = build_twin()

# ------------------------------------------------------------ header

st.title(meta["title"])
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Samples", f"{summary['n_samples']:,}")
c2.metric("Channels", summary["n_channels"])
c3.metric("Causal edges", summary.get("n_edges", "—"))
ts = summary.get("truth_score")
c4.metric("Graph F1 vs truth", f"{ts['f1']:.2f}" if ts else "—",
          help="Edges recovered, scored against the generator's known DAG.")
scm_rep = summary.get("scm", {})
c5.metric("Mean node R²", f"{scm_rep.get('mean_r2', 0):.2f}")

tabs = st.tabs([
    "Overview", "Causal graph", "Correlation vs causation",
    "Root cause", "What-if", "Recommendation", "Diagnostics",
])

# =============================================================== OVERVIEW
with tabs[0]:
    kpi, threshold, direction = client.kpi_info(scenario_key)
    st.subheader(f"KPI: `{kpi}`")

    series = client.series(scenario_key, [kpi], last=3000)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=series.index, y=series[kpi], name=kpi,
                             line=dict(color="#2b6cb0", width=1.2)))
    fig.add_hline(y=threshold, line_dash="dash", line_color="#d73027",
                  annotation_text=f"failure threshold ({threshold})")
    bad = series[series[kpi] > threshold] if direction == "above" \
        else series[series[kpi] < threshold]
    if len(bad):
        fig.add_trace(go.Scatter(x=bad.index, y=bad[kpi], mode="markers",
                                 name="in violation",
                                 marker=dict(color="#d73027", size=3)))
    fig.update_layout(height=330, margin=dict(l=10, r=10, t=30, b=10),
                      yaxis_title=kpi, legend=dict(orientation="h"))
    st.plotly_chart(fig, width='stretch')

    st.markdown("#### The problem this system poses")
    st.info(meta["narrative"]["story"])

    st.markdown("#### Pipeline log")
    st.code("\n".join(summary["log"]), language="text")

# ========================================================== CAUSAL GRAPH
with tabs[1]:
    st.subheader("Discovered causal structure")
    st.caption(
        "Learned from observational data by an ensemble of four methods "
        "(order-constrained sparse regression, PC, DirectLiNGAM, Granger), "
        "with stability selection across block-bootstrap resamples. Edge "
        "opacity encodes confidence."
    )

    payload = client.graph(scenario_key)
    G = nx.DiGraph()
    for nd in payload["nodes"]:
        G.add_node(nd["id"], **nd)
    for e in payload["edges"]:
        G.add_edge(e["source"], e["target"], **e)

    colL, colR = st.columns([3, 1])
    with colR:
        min_conf = st.slider("Minimum edge confidence", 0.0, 1.0, 0.45, 0.05)
        only_kpi = st.checkbox("Only show ancestors of the KPI", False)
        show_labels = st.checkbox("Show node labels", True)

    H = nx.DiGraph()
    H.add_nodes_from((n, d) for n, d in G.nodes(data=True))
    for u, v, d in G.edges(data=True):
        if d.get("confidence", 0) >= min_conf:
            H.add_edge(u, v, **d)
    if only_kpi:
        kpi_node = next((n for n, d in G.nodes(data=True) if d["is_kpi"]), None)
        if kpi_node:
            keep = {kpi_node} | nx.ancestors(H, kpi_node)
            H = H.subgraph(keep).copy()

    # Layered layout: depth from the roots reads like a process flow.
    try:
        gens = list(nx.topological_generations(H))
    except nx.NetworkXUnfeasible:
        gens = [list(H.nodes)]
    pos = {}
    for depth, layer in enumerate(gens):
        layer = sorted(layer)
        for i, node in enumerate(layer):
            pos[node] = (depth, i - (len(layer) - 1) / 2.0)
    for n in H.nodes:
        pos.setdefault(n, (0.0, 0.0))

    edge_traces = []
    for u, v, d in H.edges(data=True):
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        conf = float(d.get("confidence", 0.5))
        edge_traces.append(go.Scatter(
            x=[x0, x1, None], y=[y0, y1, None], mode="lines",
            line=dict(width=0.6 + 2.6 * conf,
                      color=f"rgba(90,90,90,{0.18 + 0.62 * conf})"),
            hoverinfo="text",
            text=f"{u} → {v}<br>confidence {conf:.2f}<br>lag {d.get('lag',0)}",
            showlegend=False))

    nx_, ny_, labels_, colors, sizes, hovers = [], [], [], [], [], []
    for n, d in H.nodes(data=True):
        x, y = pos[n]
        nx_.append(x)
        ny_.append(y)
        labels_.append(n)
        kind = "kpi" if d["is_kpi"] else d.get("kind", "sensor")
        colors.append(KIND_COLOR.get(kind, "#b3b3b3"))
        sizes.append(30 if d["is_kpi"] else (22 if d.get("actionable") else 15))
        hovers.append(
            f"<b>{n}</b><br>{d.get('description','')}<br>"
            f"kind: {d.get('kind')}<br>actionable: {d.get('actionable')}<br>"
            f"parents: {H.in_degree(n)} · children: {H.out_degree(n)}")

    fig = go.Figure(edge_traces + [go.Scatter(
        x=nx_, y=ny_, mode="markers+text" if show_labels else "markers",
        text=labels_, textposition="top center",
        textfont=dict(size=9),
        marker=dict(size=sizes, color=colors,
                    line=dict(width=1.4, color="white")),
        hovertext=hovers, hoverinfo="text", showlegend=False)])
    fig.update_layout(height=620, margin=dict(l=10, r=10, t=10, b=10),
                      xaxis=dict(visible=False), yaxis=dict(visible=False),
                      plot_bgcolor="white")
    with colL:
        st.plotly_chart(fig, width='stretch')

    legend = "  ".join(
        f"<span style='color:{c}'>●</span> {k}" for k, c in KIND_COLOR.items())
    st.markdown(legend, unsafe_allow_html=True)

    if ts:
        st.markdown("#### Honest scoring against the generator's true DAG")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Precision", f"{ts['precision']:.2f}")
        m2.metric("Recall", f"{ts['recall']:.2f}")
        m3.metric("F1", f"{ts['f1']:.2f}")
        m4.metric("Structural Hamming", ts["shd"])
        with st.expander("Which edges were missed or invented"):
            cc1, cc2 = st.columns(2)
            cc1.markdown("**Missed (false negatives)**")
            cc1.write(pd.DataFrame(ts["missing"], columns=["from", "to"])
                      if ts["missing"] else "none")
            cc2.markdown("**Invented (false positives)**")
            cc2.write(pd.DataFrame(ts["spurious"], columns=["from", "to"])
                      if ts["spurious"] else "none")

    st.dataframe(pd.DataFrame(payload["edges"]).sort_values(
        "confidence", ascending=False), width='stretch', height=260)

# ============================================= CORRELATION VS CAUSATION
with tabs[2]:
    st.subheader("Does changing it actually help?")
    st.caption(
        "Each variable gets two numbers on the same scale: its observational "
        "correlation with the KPI, and the effect of intervening on it, "
        "`E[Y | do(X = x + σ)] − E[Y | do(X = x)]`, estimated by back-door "
        "adjustment. Points far from the diagonal are where a "
        "correlation-driven model would send you to fix the wrong thing."
    )

    eff = client.effects(scenario_key)
    if not len(eff):
        st.warning("No effects computed.")
    else:
        eff = eff.copy()
        eff["ate_plot"] = eff["ate_per_sigma"].fillna(0.0)
        fig = go.Figure()
        lim = float(max(eff["correlation"].abs().max(),
                        eff["ate_plot"].abs().max())) * 1.15 + 0.05
        fig.add_trace(go.Scatter(x=[-lim, lim], y=[-lim, lim], mode="lines",
                                 line=dict(dash="dot", color="#bbb"),
                                 name="correlation = causation",
                                 hoverinfo="skip"))
        fig.add_hline(y=0, line_color="#ddd")
        fig.add_vline(x=0, line_color="#ddd")
        for verdict, grp in eff.groupby("verdict"):
            fig.add_trace(go.Scatter(
                x=grp["correlation"], y=grp["ate_plot"], mode="markers+text",
                text=grp["variable"], textposition="top center",
                textfont=dict(size=9), name=verdict,
                marker=dict(size=12, color=VERDICT_COLOR.get(verdict, "#777"),
                            line=dict(width=1, color="white")),
                hovertext=[f"<b>{r.variable}</b><br>corr {r.correlation:+.3f}"
                           f"<br>do()-effect {r.ate_plot:+.3f}<br>{r.detail}"
                           for r in grp.itertuples()],
                hoverinfo="text"))
        fig.update_layout(
            height=540, margin=dict(l=10, r=10, t=30, b=10),
            xaxis_title="observational correlation with KPI",
            yaxis_title="interventional effect per σ (do-operator)",
            legend=dict(orientation="h", y=-0.17), plot_bgcolor="white")
        st.plotly_chart(fig, width='stretch')

        traps = eff[eff["verdict"].isin(["SPURIOUS", "SIGN FLIP", "INERT"])]
        traps = traps.reindex(traps["correlation"].abs().sort_values(
            ascending=False).index)
        if len(traps):
            st.markdown("#### Traps: high correlation, no usable effect")
            for r in traps.head(3).itertuples():
                st.warning(
                    f"**{r.variable}** — correlation **{r.correlation:+.2f}** "
                    f"with `{meta['kpi']}`, but intervening moves it by "
                    f"**{r.ate_per_sigma:+.3f}σ**. {r.detail}")

        st.dataframe(
            eff[["variable", "correlation", "ate_per_sigma", "ci_low",
                 "ci_high", "overlap_r2", "verdict", "adjustment_set",
                 "confounders"]],
            width='stretch', height=380)
        st.caption(
            "`overlap_r2` is a positivity check: how much of the variable is "
            "already explained by its own adjustment set. Above ~0.93 there "
            "is no natural experiment left in the data and no effect can be "
            "credibly separated out, so the tool declines to claim one."
        )

# ============================================================ ROOT CAUSE
with tabs[3]:
    st.subheader("Why is it failing right now?")
    diag = client.diagnose(scenario_key)
    causes = pd.DataFrame(diag["causes"])

    m1, m2 = st.columns(2)
    m1.metric("Failure rate, current episode", f"{diag['episode_risk']:.1%}")
    m2.metric("Failure rate, healthy reference", f"{diag['reference_risk']:.1%}")
    st.success(diag["narrative"])

    st.caption(
        "The horizontal axis is how abnormal a channel looks; the vertical "
        "axis is how far it sits from what its own parents predict. "
        "Symptoms drift right. Faults climb. The distinction is the whole "
        "point: in a connected system everything downstream of a fault "
        "looks abnormal, but only the broken component violates its own "
        "structural equation."
    )

    if len(causes):
        fig = go.Figure()
        fig.add_hline(y=2.5, line_dash="dash", line_color="#d73027",
                      annotation_text="intrinsic-fault threshold")
        fig.add_hline(y=-2.5, line_dash="dash", line_color="#d73027")
        for is_root, grp in causes.groupby("is_root"):
            fig.add_trace(go.Scatter(
                x=grp["deviation_sigma"], y=grp["residual_sigma"],
                mode="markers+text", text=grp["variable"],
                textposition="top center", textfont=dict(size=9),
                name="root cause" if is_root else "symptom / normal",
                marker=dict(size=10 + 26 * grp["attribution"],
                            color="#d73027" if is_root else "#4575b4",
                            opacity=0.85, line=dict(width=1, color="white")),
                hovertext=[
                    f"<b>{r.variable}</b><br>deviation {r.deviation_sigma:+.1f}σ"
                    f"<br>residual {r.residual_sigma:+.1f}σ"
                    f"<br>necessity {r.necessity:.0%}"
                    f"<br>sufficiency {r.sufficiency:.0%}"
                    for r in grp.itertuples()],
                hoverinfo="text"))
        fig.update_layout(
            height=500, margin=dict(l=10, r=10, t=30, b=10),
            xaxis_title="deviation from normal (σ)  →  looks abnormal",
            yaxis_title="structural residual (σ)  →  is abnormal",
            legend=dict(orientation="h", y=-0.17), plot_bgcolor="white")
        st.plotly_chart(fig, width='stretch')

        st.dataframe(
            causes[["variable", "deviation_sigma", "residual_sigma",
                    "necessity", "sufficiency", "attribution", "is_root",
                    "observed_value", "nominal_value"]],
            width='stretch', height=330)
        st.caption(
            "**necessity** = share of the failure removed when this variable "
            "is held at its healthy value, with every other noise term "
            "unchanged.  **sufficiency** = failure created by pushing this "
            "variable alone to its observed value from a healthy baseline."
        )

        truth = [f["target"] for f in meta["faults"]]
        found = causes[causes["is_root"]]["variable"].tolist()
        hit = [t for t in truth if t in found]
        st.markdown(
            f"**Ground truth check** — injected faults: `{truth}` · "
            f"flagged intrinsic: `{found}` · correctly identified: "
            f"**{len(hit)}/{len(truth)}**")

# ================================================================ WHAT-IF
with tabs[4]:
    st.subheader("Simulate an intervention")
    st.caption(
        "This applies the do-operator: the chosen variables are cut loose "
        "from their own causes and forced to the value you set, then the "
        "twin is replayed over the same episode holding every other noise "
        "term exactly as it was. The difference you see is attributable to "
        "the change, not to a different day."
    )

    gpayload = client.graph(scenario_key)
    actionable = [n["id"] for n in gpayload["nodes"] if n.get("actionable")]
    if not actionable:
        st.warning("This system exposes no actionable knobs.")
    else:
        hist = client.series(scenario_key, actionable, last=3000)
        picked = st.multiselect("Variables to intervene on", actionable,
                                default=actionable[:1])
        assignments = {}
        cols = st.columns(max(len(picked), 1)) if picked else []
        for col, name in zip(cols, picked):
            s = hist[name]
            lo, hi = float(s.quantile(0.01)), float(s.quantile(0.99))
            cur = float(s.iloc[-320:].mean())
            if hi <= lo:
                hi = lo + 1.0
            with col:
                assignments[name] = st.slider(
                    name, lo, hi, cur,
                    step=max((hi - lo) / 100.0, 1e-6),
                    help=f"current episode mean {cur:.4g}")

        if st.button("Run what-if", type="primary") and assignments:
            with st.spinner("Replaying the twin under do()…"):
                out = client.simulate(scenario_key, assignments)
            a, b, c = st.columns(3)
            a.metric("Risk before", f"{out['baseline_risk']:.1%}")
            b.metric("Risk after", f"{out['post_risk']:.1%}")
            c.metric("Change", f"{-out['risk_reduction']:+.1%}",
                     delta=f"{-out['risk_reduction']:.1%}",
                     delta_color="inverse")

            kpi, threshold, _ = client.kpi_info(scenario_key)
            fig = go.Figure()
            fig.add_trace(go.Scatter(y=out["kpi_before"], name="observed",
                                     line=dict(color="#d73027", width=1.3)))
            fig.add_trace(go.Scatter(y=out["kpi_after"], name="counterfactual",
                                     line=dict(color="#1a9850", width=1.3)))
            fig.add_hline(y=threshold, line_dash="dash", line_color="#666")
            fig.update_layout(height=320, yaxis_title=kpi,
                              margin=dict(l=10, r=10, t=30, b=10),
                              legend=dict(orientation="h"))
            st.plotly_chart(fig, width='stretch')

            ch = pd.DataFrame(out["channels"]).T.reset_index()
            ch.columns = ["variable", "before", "after", "delta_sigma"]
            ch = ch[~ch["variable"].isin(assignments)]
            ch = ch.reindex(ch["delta_sigma"].abs().sort_values(
                ascending=False).index).head(12)
            st.markdown("#### Predicted downstream consequences")
            fig2 = go.Figure(go.Bar(
                x=ch["delta_sigma"], y=ch["variable"], orientation="h",
                marker_color=["#d73027" if v > 0 else "#1a9850"
                              for v in ch["delta_sigma"]]))
            fig2.update_layout(height=360, xaxis_title="change (σ)",
                               margin=dict(l=10, r=10, t=10, b=10),
                               yaxis=dict(autorange="reversed"))
            st.plotly_chart(fig2, width='stretch')

# ========================================================= RECOMMENDATION
with tabs[5]:
    st.subheader("Smallest intervention that prevents the failure")
    st.caption(
        "A constrained search, not a ranking: minimise the number of knobs "
        "and the total movement, subject to the simulated failure rate "
        "falling below the tolerance. Only genuinely actionable variables "
        "with a causal path to the KPI are eligible, and every candidate is "
        "scored by re-simulating the twin under do()."
    )

    c1, c2, c3 = st.columns([1, 1, 2])
    tol = c1.slider("Tolerated failure rate", 0.0, 0.5, 0.10, 0.01)
    maxk = c2.slider("Max simultaneous knobs", 1, 4, 3)
    if c3.button("Search for the minimal fix", type="primary"):
        with st.spinner("Searching intervention space…"):
            res = client.recommend(scenario_key, tol, maxk)
        st.session_state["recs"] = res

    res = st.session_state.get("recs")
    if res:
        recs = res["recommendations"]
        if not recs:
            st.warning("No actionable knob reaches the KPI in this graph.")
        else:
            best = recs[0]
            if best["feasible"]:
                st.success(f"**Recommended:** {best['rationale']}")
            else:
                st.warning(
                    f"No intervention reaches the {tol:.0%} target. Best "
                    f"available: {best['rationale']}")

            m = st.columns(4)
            m[0].metric("Knobs", best["n_knobs"])
            m[1].metric("Effort", f"{best['effort_sigma']:.2f} σ")
            m[2].metric("Risk", f"{best['baseline_risk']:.0%} → "
                                f"{best['post_risk']:.0%}")
            m[3].metric("Operational cost", f"{best['cost']:.1f}")

            rows = []
            for r in recs:
                rows.append({
                    "action": r["intervention"]["label"],
                    "knobs": r["n_knobs"],
                    "effort σ": round(r["effort_sigma"], 2),
                    "cost": round(r["cost"], 2),
                    "risk after": r["post_risk"],
                    "risk removed": r["risk_reduction"],
                    "meets target": r["feasible"],
                })
            st.dataframe(pd.DataFrame(rows), width='stretch')

            if best["side_effects"]:
                st.markdown("#### Predicted side effects of the recommendation")
                se = pd.Series(best["side_effects"]).sort_values()
                fig = go.Figure(go.Bar(
                    x=se.values, y=se.index, orientation="h",
                    marker_color=["#d73027" if v > 0 else "#1a9850"
                                  for v in se.values]))
                fig.update_layout(height=300, xaxis_title="change (σ)",
                                  margin=dict(l=10, r=10, t=10, b=10))
                st.plotly_chart(fig, width='stretch')

            with st.expander("Search trace"):
                st.dataframe(pd.DataFrame(res["search_trace"]),
                             width='stretch')
    else:
        st.info("Set a tolerance and run the search.")

# ============================================================ DIAGNOSTICS
with tabs[6]:
    st.subheader("Engine diagnostics")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Stage timings (s)")
        st.dataframe(pd.Series(summary["timings"], name="seconds").to_frame(),
                     width='stretch')
        st.markdown("#### Structural model")
        st.json(summary.get("scm", {}))
    with c2:
        st.markdown("#### Discovery report")
        st.json(summary.get("discovery", {}))

    st.markdown("#### Continuous update")
    st.caption(
        "New telemetry is folded in continuously. Structure is only "
        "relearned when enough channels have genuinely drifted — a graph "
        "re-estimated from scratch on every batch flickers between "
        "near-equivalent structures and destroys operator trust."
    )
    cu1, cu2, _ = st.columns([1, 1, 2])
    n_new = cu1.number_input("New samples", 100, 3000, 600, 100)
    seed_new = cu2.number_input("Generator seed", 0, 9999, 99)
    if st.button("Stream in new data"):
        with st.spinner("Updating twin…"):
            info = client.update(scenario_key, int(n_new), int(seed_new))
        st.json(info)
        st.cache_resource.clear()
        st.rerun()
