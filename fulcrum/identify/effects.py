"""Identification and effect estimation: the correlation/causation split.

This is the module that answers the question in the brief. For every
candidate variable we compute two numbers on the same scale:

* the **observational association** with the outcome - what a correlation
  based model sees, and
* the **interventional effect** `E[Y | do(T = t + s)] - E[Y | do(T = t)]`,
  obtained by adjusting for a back-door set read off the causal graph.

When those two numbers disagree, the variable is a trap. A sensor can be the
single most predictive signal on the asset and still be worth nothing as a
control knob, because it is a symptom, a proxy for a shared driver, or
scheduled in response to the very thing it appears to cause.
"""

from __future__ import annotations

from itertools import combinations

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV

from fulcrum.core.types import EffectEstimate


# --------------------------------------------------------------------------
# graph-side: identification
# --------------------------------------------------------------------------

def _d_separated(G: nx.DiGraph, x: set[str], y: set[str], z: set[str]) -> bool:
    """networkx renamed this between versions; support both."""
    if hasattr(nx, "is_d_separator"):
        return bool(nx.is_d_separator(G, x, y, z))
    return bool(nx.d_separated(G, x, y, z))  # type: ignore[attr-defined]


def to_dag(G: nx.DiGraph) -> nx.DiGraph:
    """Collapse a dynamic graph to an acyclic summary graph.

    The twin deliberately allows feedback loops as long as they are resolved
    by a time lag (tool wear triggers maintenance; maintenance resets tool
    wear one step later). D-separation is only defined on a DAG, so for
    identification we unroll that preference: contemporaneous edges are kept
    first, and any lagged edge that would close a loop is dropped. The
    dropped edge is the "return leg" of the feedback, which is the right one
    to lose when summarising a dynamic system as a static graph.
    """
    if nx.is_directed_acyclic_graph(G):
        return G
    H = nx.DiGraph()
    H.add_nodes_from(G.nodes(data=True))
    edges = sorted(
        G.edges(data=True),
        key=lambda e: (e[2].get("lag", 0) != 0, -float(e[2].get("confidence", 0.5))),
    )
    for u, v, d in edges:
        H.add_edge(u, v, **d)
        if not nx.is_directed_acyclic_graph(H):
            H.remove_edge(u, v)
    return H


def backdoor_graph(G: nx.DiGraph, treatment: str) -> nx.DiGraph:
    """G with every edge *out of* the treatment deleted.

    Blocking association that flows along this graph is exactly the
    back-door criterion: it leaves the causal path intact and closes
    everything else.
    """
    H = G.copy()
    H.remove_edges_from(list(G.out_edges(treatment)))
    return H


def is_valid_adjustment(G: nx.DiGraph, treatment: str, outcome: str,
                        z: set[str]) -> bool:
    if treatment in z or outcome in z:
        return False
    # Never adjust for anything the treatment causes: that would either
    # block the effect we are trying to measure or open a collider path.
    if z & set(nx.descendants(G, treatment)):
        return False
    return _d_separated(backdoor_graph(G, treatment), {treatment}, {outcome}, z)


def find_adjustment_set(G: nx.DiGraph, treatment: str, outcome: str,
                        max_search: int = 400) -> tuple[list[str], bool]:
    """Return a minimal valid back-door set, and whether one was found.

    The parents of the treatment are the natural first candidate: in a DAG
    with no latent confounders they always suffice. We then strip the set
    down greedily, because a smaller adjustment set means less variance and
    fewer positivity problems.
    """
    if treatment not in G or outcome not in G:
        return [], False
    if treatment == outcome:
        return [], False

    if not nx.has_path(G, treatment, outcome):
        return [], False  # nothing to identify: no causal path at all

    candidate = set(G.predecessors(treatment))
    candidate -= {outcome}
    candidate -= set(nx.descendants(G, treatment))

    if not is_valid_adjustment(G, treatment, outcome, candidate):
        # Widen to parents of both, then give up gracefully.
        wider = candidate | (set(G.predecessors(outcome))
                             - set(nx.descendants(G, treatment)) - {treatment})
        if is_valid_adjustment(G, treatment, outcome, wider):
            candidate = wider
        elif is_valid_adjustment(G, treatment, outcome, set()):
            candidate = set()
        else:
            return sorted(candidate), False

    # Greedy minimisation: drop any member we can do without.
    minimal = set(candidate)
    for node in sorted(candidate):
        trial = minimal - {node}
        if is_valid_adjustment(G, treatment, outcome, trial):
            minimal = trial

    # Exhaustive sweep for very small sets, to prefer the smallest.
    if len(minimal) <= 3 and len(candidate) <= 12:
        best = minimal
        checked = 0
        for k in range(0, len(minimal)):
            for combo in combinations(sorted(candidate), k):
                checked += 1
                if checked > max_search:
                    break
                if is_valid_adjustment(G, treatment, outcome, set(combo)):
                    best = set(combo)
                    break
            else:
                continue
            break
        minimal = best

    return sorted(minimal), True


def classify_relationship(G: nx.DiGraph, treatment: str, outcome: str) -> dict:
    """Describe *how* the two variables are related, structurally."""
    if treatment not in G or outcome not in G:
        return {"role": "unknown", "confounders": [], "mediators": []}

    desc_t = set(nx.descendants(G, treatment))
    anc_t = set(nx.ancestors(G, treatment))
    anc_y = set(nx.ancestors(G, outcome))
    desc_y = set(nx.descendants(G, outcome))

    has_path = outcome in desc_t
    reverse = treatment in desc_y
    confounders = sorted(anc_t & anc_y - {treatment, outcome})
    mediators = sorted(desc_t & anc_y - {treatment, outcome})

    if reverse:
        role = "reverse"          # the outcome causes the treatment
    elif not has_path and confounders:
        role = "confounded_only"  # shares a driver, causes nothing
    elif not has_path:
        role = "unrelated"
    elif G.has_edge(treatment, outcome) and not mediators:
        role = "direct_cause"
    elif mediators:
        role = "indirect_cause"
    else:
        role = "cause"

    return {"role": role, "confounders": confounders, "mediators": mediators,
            "has_causal_path": has_path, "reverse_path": reverse}


# --------------------------------------------------------------------------
# data-side: estimation
# --------------------------------------------------------------------------

def overlap_score(frame: pd.DataFrame, treatment: str,
                  adjustment: list[str], seed: int = 0) -> float:
    """How much independent variation the treatment has, given the adjusters.

    Back-door adjustment silently assumes positivity: at any setting of the
    covariates, the treatment could still have taken a different value. When
    a variable is nearly a deterministic function of the things we adjust
    for, that assumption fails -- there is no natural experiment left in the
    data, and the estimator starts reporting noise with a confident sign.

    Returns R^2 of T on Z. Values near 1 mean the effect is not credibly
    identifiable from observational data, no matter how clean the graph is.
    """
    if not adjustment:
        return 0.0
    X = frame[list(adjustment)].to_numpy(dtype=float)
    t = frame[treatment].to_numpy(dtype=float)
    ok = np.isfinite(X).all(axis=1) & np.isfinite(t)
    X, t = X[ok], t[ok]
    if len(t) < 100 or np.std(t) < 1e-12:
        return 0.0
    # Shuffle before splitting. A chronological split would measure
    # forecasting skill across a drifting process and report ~0 overlap for
    # variables that are in fact fully determined by their adjusters.
    rng = np.random.default_rng(seed + 13)
    perm = rng.permutation(len(t))
    X, t = X[perm], t[perm]
    cut = int(len(t) * 0.7)
    model = HistGradientBoostingRegressor(
        max_iter=150, learning_rate=0.08, min_samples_leaf=25,
        random_state=seed).fit(X[:cut], t[:cut])
    return float(np.clip(model.score(X[cut:], t[cut:]), 0.0, 1.0))


def _fit_outcome_model(X: np.ndarray, y: np.ndarray, nonlinear: bool,
                       seed: int = 0):
    if nonlinear and len(y) > 300:
        return HistGradientBoostingRegressor(
            max_iter=200, learning_rate=0.08, min_samples_leaf=25,
            l2_regularization=1.0, random_state=seed).fit(X, y)
    return RidgeCV(alphas=np.logspace(-3, 3, 13)).fit(X, y)


def g_computation(frame: pd.DataFrame, treatment: str, outcome: str,
                  adjustment: list[str], shift: float | None = None,
                  nonlinear: bool = True, seed: int = 0,
                  clip_to_support: bool = True) -> float:
    """E[Y | do(T = t + shift)] - E[Y | do(T = t)] by the g-formula.

    We fit E[Y | T, Z], then average the modelled response over the observed
    distribution of Z rather than over a single "typical" unit. Averaging
    over the real covariate mix is what makes this an interventional
    quantity instead of a conditional one.
    """
    cols = [treatment] + list(adjustment)
    X = frame[cols].to_numpy(dtype=float)
    y = frame[outcome].to_numpy(dtype=float)
    ok = np.isfinite(X).all(axis=1) & np.isfinite(y)
    X, y = X[ok], y[ok]
    if len(y) < 50:
        return float("nan")

    s = float(np.std(X[:, 0]))
    if s < 1e-12:
        return 0.0
    delta = shift if shift is not None else s

    model = _fit_outcome_model(X, y, nonlinear, seed)
    lo, hi = np.quantile(X[:, 0], [0.01, 0.99])

    Xa = X.copy()
    Xb = X.copy()
    Xb[:, 0] = Xb[:, 0] + delta
    if clip_to_support:
        Xb[:, 0] = np.clip(Xb[:, 0], lo, hi)
    # Only count rows where the shifted value stays inside observed support;
    # extrapolating past it is model fantasy, not evidence.
    moved = np.abs(Xb[:, 0] - Xa[:, 0]) > 1e-9
    if moved.sum() < 30:
        return float("nan")
    return float(np.mean(model.predict(Xb[moved]) - model.predict(Xa[moved])))


def estimate_effect(frame: pd.DataFrame, G: nx.DiGraph, treatment: str,
                    outcome: str, n_boot: int = 24, nonlinear: bool = True,
                    seed: int = 0, run_refutations: bool = True) -> EffectEstimate:
    """Full comparison of association against intervention for one variable."""
    rng = np.random.default_rng(seed)
    G = to_dag(G)
    structure = classify_relationship(G, treatment, outcome)
    adjustment, identified = find_adjustment_set(G, treatment, outcome)

    t = frame[treatment].to_numpy(dtype=float)
    y = frame[outcome].to_numpy(dtype=float)
    sd_t, sd_y = float(np.std(t)), float(np.std(y))

    # Observational association, expressed as the change in Y (in Y's sigma)
    # per one-sigma change in T, so it is directly comparable to the ATE.
    corr = float(np.corrcoef(t, y)[0, 1]) if sd_t > 0 and sd_y > 0 else 0.0

    # A variable with no directed path to the outcome has an interventional
    # effect of exactly zero. That is a successful identification, not a
    # failure, and it is the single most useful answer this tool gives: the
    # sensor is a symptom, so acting on it cannot help. This covers pure
    # descendants of the outcome too -- clamping a downstream reading
    # cannot reach back and change what produced it.
    if not structure["has_causal_path"]:
        return EffectEstimate(
            treatment, outcome, corr, 0.0, 0.0, 0.0, [], True,
            _verdict(corr, 0.0, structure, True),
            structure["confounders"], structure["mediators"], {})

    if not identified or sd_t <= 0:
        return EffectEstimate(
            treatment, outcome, corr, float("nan"), float("nan"), float("nan"),
            adjustment, False, _verdict(corr, float("nan"), structure, False),
            structure["confounders"], structure["mediators"], {})

    # Binary and event channels get a 0 -> 1 contrast; shifting a flag by one
    # standard deviation is meaningless.
    uniq = np.unique(t[np.isfinite(t)])
    binary = len(uniq) <= 2
    shift = (float(uniq.max() - uniq.min()) if binary and len(uniq) == 2 else sd_t)
    scale_y = sd_y if sd_y > 0 else 1.0

    ate_raw = g_computation(frame, treatment, outcome, adjustment,
                            shift=shift, nonlinear=nonlinear, seed=seed,
                            clip_to_support=not binary)
    ate = ate_raw / sd_y if sd_y > 0 else 0.0

    # Bootstrap for uncertainty.
    boots = []
    n = len(frame)
    for b in range(max(0, n_boot)):
        idx = rng.integers(0, n, n)
        sub = frame.iloc[idx]
        v = g_computation(sub, treatment, outcome, adjustment, shift=shift,
                          nonlinear=False, seed=seed + b,
                          clip_to_support=not binary)
        if np.isfinite(v):
            boots.append(v / sd_y if sd_y > 0 else 0.0)
    lo, hi = (float(np.quantile(boots, 0.05)), float(np.quantile(boots, 0.95))) \
        if len(boots) >= 8 else (float("nan"), float("nan"))

    ov = overlap_score(frame, treatment, adjustment, seed)

    refutations = {}
    if run_refutations:
        refutations = refute(frame, treatment, outcome, adjustment, ate, shift,
                             sd_y, seed)
    refutations["overlap_r2"] = round(ov, 4)

    return EffectEstimate(
        treatment, outcome, corr, ate, lo, hi, adjustment, True,
        _verdict(corr, ate, structure, True, overlap=ov, ci=(lo, hi)),
        structure["confounders"], structure["mediators"], refutations)


def _verdict(corr: float, ate: float, structure: dict, identified: bool,
             overlap: float = 0.0, overlap_limit: float = 0.93,
             ci: tuple[float, float] = (float("nan"), float("nan"))) -> str:
    role = structure["role"]
    if role == "reverse":
        return "REVERSE: the outcome drives this variable, not the other way round"
    if not structure["has_causal_path"]:
        if abs(corr) > 0.4:
            return ("SPURIOUS: strongly correlated but causally inert - "
                    "a shared driver explains the association")
        return "INERT: no causal path to the outcome"
    if not identified:
        return "NOT IDENTIFIED: no valid back-door set in the current graph"
    if not np.isfinite(ate):
        return "UNSTABLE: effect could not be estimated inside observed support"
    if overlap > overlap_limit:
        return (f"WEAK OVERLAP: {overlap:.0%} of this variable is explained by its "
                "own adjustment set, so no effect can be credibly separated out")
    lo, hi = ci
    if np.isfinite(lo) and np.isfinite(hi) and lo <= 0.0 <= hi and abs(ate) < 0.25:
        return ("UNCERTAIN: the confidence interval spans zero - direction of "
                "effect is not established")
    if abs(ate) < 0.02:
        return "NEGLIGIBLE: causally connected but intervening barely moves the outcome"
    if abs(corr) > 0.15 and np.sign(corr) != np.sign(ate):
        return ("SIGN FLIP: correlation points the opposite way to the true "
                "effect - acting on the correlation would make things worse")
    if abs(corr) > 3 * abs(ate):
        return "INFLATED: real but much weaker than the correlation suggests"
    if abs(ate) > 1.5 * abs(corr):
        return "MASKED: correlation understates a genuine, actionable effect"
    return "GENUINE: intervention effect agrees with the observed association"


# --------------------------------------------------------------------------
# refutation
# --------------------------------------------------------------------------

def refute(frame: pd.DataFrame, treatment: str, outcome: str,
           adjustment: list[str], ate: float, sd_t: float, sd_y: float,
           seed: int = 0) -> dict[str, float]:
    """Sanity checks that a reported effect should survive.

    An estimate that passes none of these is a number, not a finding.
    """
    rng = np.random.default_rng(seed + 77)
    out: dict[str, float] = {}

    # 1. Placebo: scramble the treatment. A real effect must collapse.
    f2 = frame.copy()
    f2[treatment] = rng.permutation(f2[treatment].to_numpy())
    placebo = g_computation(f2, treatment, outcome, adjustment, shift=sd_t,
                            nonlinear=False, seed=seed)
    out["placebo_ate"] = float(placebo / sd_y) if sd_y > 0 else 0.0

    # 2. Random common cause: adding an irrelevant covariate must not move it.
    f3 = frame.copy()
    f3["__noise"] = rng.normal(size=len(f3))
    rcc = g_computation(f3, treatment, outcome, list(adjustment) + ["__noise"],
                        shift=sd_t, nonlinear=False, seed=seed)
    rcc = float(rcc / sd_y) if sd_y > 0 else 0.0
    out["random_common_cause_ate"] = rcc
    out["rcc_deviation"] = float(abs(rcc - ate))

    # 3. Subset stability: re-estimate on a random 60% of the data.
    idx = rng.choice(len(frame), size=int(len(frame) * 0.6), replace=False)
    sub = g_computation(frame.iloc[np.sort(idx)], treatment, outcome,
                        adjustment, shift=sd_t, nonlinear=False, seed=seed)
    sub = float(sub / sd_y) if sd_y > 0 else 0.0
    out["subset_ate"] = sub
    out["subset_deviation"] = float(abs(sub - ate))

    passed = (abs(out["placebo_ate"]) < max(0.1 * abs(ate), 0.02)
              and out["rcc_deviation"] < max(0.25 * abs(ate), 0.02)
              and out["subset_deviation"] < max(0.35 * abs(ate), 0.03))
    out["passed"] = float(bool(passed))
    return out


# --------------------------------------------------------------------------

def effect_table(frame: pd.DataFrame, G: nx.DiGraph, outcome: str,
                 candidates: list[str] | None = None, n_boot: int = 16,
                 seed: int = 0, run_refutations: bool = False) -> pd.DataFrame:
    """Correlation vs causation, for every candidate variable at once."""
    G = to_dag(G)
    cands = candidates or [c for c in G.nodes if c != outcome]
    rows = []
    for c in cands:
        if c not in frame.columns:
            continue
        est = estimate_effect(frame, G, c, outcome, n_boot=n_boot, seed=seed,
                              run_refutations=run_refutations)
        d = est.to_dict()
        rows.append({
            "variable": c,
            "correlation": d["correlation"],
            "ate_per_sigma": d["ate"],
            "ci_low": d["ci"][0],
            "ci_high": d["ci"][1],
            "gap": round(abs(d["correlation"]) - abs(d["ate"] if np.isfinite(d["ate"]) else 0.0), 4),
            "overlap_r2": d["refutations"].get("overlap_r2", 0.0),
            "identified": d["identified"],
            "verdict": d["verdict"].split(":")[0],
            "detail": d["verdict"],
            "adjustment_set": ", ".join(d["adjustment_set"]) or "(none needed)",
            "confounders": ", ".join(d["confounders"][:4]),
        })
    df = pd.DataFrame(rows)
    if len(df):
        df = df.sort_values("correlation", key=np.abs, ascending=False)
    return df.reset_index(drop=True)
