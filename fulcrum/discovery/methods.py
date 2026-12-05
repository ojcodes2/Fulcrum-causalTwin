"""Individual causal-discovery methods.

Each method answers the same question in a different language and returns
`{(source, target): score in [0, 1]}`. They have complementary blind spots,
which is exactly why the ensemble is worth building:

* **PC** (constraint-based) reads conditional independencies. It is good at
  removing edges, but leaves many orientations undetermined.
* **DirectLiNGAM** (functional) exploits non-Gaussian noise to orient edges
  that PC must leave as a question mark. Useless if noise is Gaussian.
* **Granger** (temporal) uses the arrow of time. Strong on lagged effects,
  blind to contemporaneous ones, and fooled by unobserved common drivers.
* **Correlation** is included only as the strawman baseline the UI compares
  against; it is never given a vote in the ensemble.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore", category=RuntimeWarning)

EdgeScores = dict[tuple[str, str], float]


# --------------------------------------------------------------------------
# preprocessing
# --------------------------------------------------------------------------

def stationarity_report(frame: pd.DataFrame, window_frac: float = 0.4
                        ) -> dict[str, bool]:
    """Flag channels that behave like integrators.

    Accumulators (tool wear, cycle count, state of charge) share a common
    trend, and a trend makes everything look connected to everything. We
    difference them for structure learning only.

    The verdict is taken from an early window rather than the whole series,
    because a developing fault also produces a long one-way ramp. Judged
    over the full record, a heap leak makes heap occupancy look exactly
    like an accumulator; differencing it would then throw away the level,
    which is precisely the quantity that drives the failure. A channel's
    character should be read from its healthy behaviour.
    """
    flags: dict[str, bool] = {}
    cut = max(int(len(frame) * window_frac), 200)
    early = frame.iloc[:cut] if len(frame) > cut else frame
    for c in frame.columns:
        x = early[c].to_numpy(dtype=float)
        if np.std(x) < 1e-12:
            flags[c] = False
            continue
        # Lag-1 autocorrelation close to 1 is the practical signature.
        x0, x1 = x[:-1], x[1:]
        denom = np.std(x0) * np.std(x1)
        rho = float(np.mean((x0 - x0.mean()) * (x1 - x1.mean())) / denom) if denom > 0 else 0.0
        # Compare variance of the series against variance of its difference.
        ratio = float(np.var(np.diff(x)) / (np.var(x) + 1e-12))
        flags[c] = bool(rho > 0.995 and ratio < 0.02)
    return flags


def gaussian_rank(x: np.ndarray) -> np.ndarray:
    """Van der Waerden normal-score transform.

    Most of the physics here is monotone but curved (a GC pause grows like
    the eighth power of heap occupancy). Linear independence tests read that
    curvature as leftover dependence and hallucinate direct edges that are
    really long chains. Ranking first straightens monotone links without
    touching the conditional-independence structure, which is a large and
    very cheap accuracy win.
    """
    n = len(x)
    if n < 3:
        return np.zeros(n)
    ranks = stats.rankdata(x, method="average")
    return stats.norm.ppf(ranks / (n + 1.0))


def prepare(frame: pd.DataFrame, difference: dict[str, bool] | None = None,
            gaussianize: bool = True) -> tuple[pd.DataFrame, dict[str, bool]]:
    """Difference integrator channels, then standardise (optionally by rank)."""
    diff = difference if difference is not None else stationarity_report(frame)
    out = {}
    for c in frame.columns:
        x = frame[c].to_numpy(dtype=float)
        if diff.get(c):
            x = np.concatenate([[0.0], np.diff(x)])
        if gaussianize and len(np.unique(x)) > 12:
            x = gaussian_rank(x)
        s = x.std()
        out[c] = (x - x.mean()) / (s if s > 1e-12 else 1.0)
    return pd.DataFrame(out, index=frame.index), diff


# --------------------------------------------------------------------------
# correlation baseline (strawman)
# --------------------------------------------------------------------------

def correlation_scores(data: pd.DataFrame) -> EdgeScores:
    cols = list(data.columns)
    C = np.corrcoef(data.to_numpy().T)
    out: EdgeScores = {}
    for i, a in enumerate(cols):
        for j, b in enumerate(cols):
            if i == j:
                continue
            out[(a, b)] = float(abs(C[i, j]))
    return out


# --------------------------------------------------------------------------
# PC / constraint-based
# --------------------------------------------------------------------------

def pc_scores(data: pd.DataFrame, alpha: float = 0.01,
              max_samples: int = 2500) -> EdgeScores:
    """Run the PC algorithm and translate its CPDAG into edge scores.

    A confidently oriented arrow scores 1.0; an edge PC found but could not
    orient splits its vote across both directions, so the ensemble lets
    another method break the tie.
    """
    from causallearn.search.ConstraintBased.PC import pc
    from causallearn.utils.cit import fisherz

    cols = list(data.columns)
    X = data.to_numpy(dtype=float)
    if len(X) > max_samples:
        idx = np.linspace(0, len(X) - 1, max_samples).astype(int)
        X = X[idx]
    X = X + np.random.default_rng(0).normal(0, 1e-8, X.shape)  # break ties

    cg = pc(X, alpha=alpha, indep_test=fisherz, stable=True, show_progress=False)
    A = cg.G.graph  # causal-learn encoding
    out: EdgeScores = {}
    n = len(cols)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            # A[j, i] == 1 and A[i, j] == -1  =>  i --> j
            if A[j, i] == 1 and A[i, j] == -1:
                out[(cols[i], cols[j])] = 1.0
            # undirected edge: -1 / -1
            elif A[i, j] == -1 and A[j, i] == -1:
                out[(cols[i], cols[j])] = max(out.get((cols[i], cols[j]), 0.0), 0.45)
    return out


# --------------------------------------------------------------------------
# DirectLiNGAM / functional
# --------------------------------------------------------------------------

def lingam_scores(data: pd.DataFrame, max_samples: int = 1500,
                  min_rel_weight: float = 0.20) -> EdgeScores:
    """DirectLiNGAM adjacency magnitudes, normalised per target.

    Normalising each row by its own strongest coefficient asks "which
    parents matter *for this variable*", which is the right question. A
    global normalisation would let one high-variance relationship drown out
    every weaker but genuine parent elsewhere in the graph.
    """
    import lingam

    cols = list(data.columns)
    X = data.to_numpy(dtype=float)
    if len(X) > max_samples:
        idx = np.linspace(0, len(X) - 1, max_samples).astype(int)
        X = X[idx]

    model = lingam.DirectLiNGAM()
    model.fit(X)
    B = np.abs(np.nan_to_num(model.adjacency_matrix_))

    out: EdgeScores = {}
    for j, tgt in enumerate(cols):
        row = B[j]
        peak = row.max()
        if peak <= 1e-9:
            continue
        for i, src in enumerate(cols):
            if i == j:
                continue
            rel = float(row[i] / peak)
            if rel >= min_rel_weight:
                out[(src, tgt)] = rel
    return out


# --------------------------------------------------------------------------
# Granger / temporal
# --------------------------------------------------------------------------

def granger_scores(data: pd.DataFrame, max_lag: int = 3, max_samples: int = 3000,
                   min_partial_r2: float = 0.004
                   ) -> tuple[EdgeScores, dict[tuple[str, str], int]]:
    """Multivariate Granger causality via nested OLS.

    For each target we fit one unrestricted model on the lags of *every*
    channel, then refit without each candidate's lags. Conditioning on all
    other channels is what separates this from naive pairwise Granger, which
    would report a shared driver as a cause.

    Scoring is driven by **effect size**, not the p-value. With thousands of
    autocorrelated samples an F-test calls almost everything significant, so
    a p-value gate alone yields a hairball. We require the candidate's lags
    to explain a real share of the residual variance, and apply a Bonferroni
    gate on top.

    Returns the scores and the best-fitting lag per surviving edge.
    """
    cols = list(data.columns)
    X = data.to_numpy(dtype=float)
    if len(X) > max_samples:
        X = X[-max_samples:]
    T, N = X.shape
    L = max_lag
    if T <= N * L + 10:
        return {}, {}

    # Design matrix of stacked lags: [x_{t-1}, x_{t-2}, ..., x_{t-L}]
    rows = T - L
    Z = np.empty((rows, N * L))
    for lag in range(1, L + 1):
        Z[:, (lag - 1) * N:lag * N] = X[L - lag:T - lag, :]
    Z = np.hstack([Z, np.ones((rows, 1))])

    def rss(design: np.ndarray, y: np.ndarray) -> float:
        beta, *_ = np.linalg.lstsq(design, y, rcond=None)
        r = y - design @ beta
        return float(r @ r)

    scores: EdgeScores = {}
    lags: dict[tuple[str, str], int] = {}
    k_full = Z.shape[1]
    n_tests = max(N * (N - 1), 1)
    alpha = 0.05 / n_tests  # Bonferroni across every candidate edge

    for j, tgt in enumerate(cols):
        y = X[L:, j]
        tss = float(((y - y.mean()) ** 2).sum())
        rss_full = rss(Z, y)
        if rss_full <= 0 or tss <= 0:
            continue
        for i, src in enumerate(cols):
            if i == j:
                continue
            drop = [(lag - 1) * N + i for lag in range(1, L + 1)]
            keep = [c for c in range(Z.shape[1]) if c not in drop]
            rss_r = rss(Z[:, keep], y)
            df1, df2 = L, rows - k_full
            if df2 <= 0:
                continue
            gain = rss_r - rss_full
            # Share of the outcome's total variance uniquely attributable to
            # this candidate's lags, having conditioned on everything else.
            partial_r2 = gain / tss
            if partial_r2 < min_partial_r2:
                continue
            F = (gain / df1) / (rss_full / df2)
            if not np.isfinite(F) or F <= 0:
                continue
            if float(stats.f.sf(F, df1, df2)) >= alpha:
                continue

            scores[(src, tgt)] = float(np.clip(partial_r2 / 0.02, 0.0, 1.0))

            # Best single lag, by individual contribution. Only computed for
            # edges that survived, which keeps this affordable.
            best_lag, best_gain = 1, -np.inf
            for lag in range(1, L + 1):
                col = (lag - 1) * N + i
                keep1 = [c for c in range(Z.shape[1]) if c != col]
                g = rss(Z[:, keep1], y) - rss_full
                if g > best_gain:
                    best_gain, best_lag = g, lag
            lags[(src, tgt)] = best_lag

    return scores, lags


# --------------------------------------------------------------------------
# sparse parent regression (order-constrained)
# --------------------------------------------------------------------------

def parent_regression_scores(data: pd.DataFrame, allows, max_lag: int = 2,
                             min_partial_r2: float = 0.003,
                             scale_partial_r2: float = 0.006,
                             max_samples: int = 4000
                             ) -> tuple[EdgeScores, dict[tuple[str, str], int]]:
    """Order-constrained parent selection by unique variance explained.

    Constraint-based search struggles on this kind of data: the graph is
    dense, the channels are collinear, and conditioning sets get large
    enough that genuine edges test independent. But a plant engineer always
    knows the rough *layering* of their system (ambient temperature is
    upstream of coolant temperature, never the reverse), and the scenario
    ships that as tier metadata.

    Given a partial order, orientation stops being the problem and the task
    reduces to selecting parents, which is far easier statistically. For
    each target we regress it on every admissible predecessor -- both
    contemporaneous and lagged -- then measure how much variance each
    candidate uniquely explains. A variable that only acts through a
    mediator contributes nothing once the mediator is in the model, so
    indirect links fall away on their own.

    Note this does *not* hand the algorithm the answer: the tier prior still
    admits an order of magnitude more candidate edges than actually exist.
    """
    cols = list(data.columns)
    X = data.to_numpy(dtype=float)
    if len(X) > max_samples:
        X = X[-max_samples:]
    T, N = X.shape
    L = max(0, max_lag)
    if T < 4 * (N + 1):
        return {}, {}

    rows = T - L
    cur = X[L:, :]
    lagged = [X[L - lag:T - lag, :] for lag in range(1, L + 1)]

    def rss(design: np.ndarray, y: np.ndarray) -> float:
        beta, *_ = np.linalg.lstsq(design, y, rcond=None)
        r = y - design @ beta
        return float(r @ r)

    scores: EdgeScores = {}
    lags: dict[tuple[str, str], int] = {}

    for j, tgt in enumerate(cols):
        cand = [i for i, src in enumerate(cols) if i != j and allows(src, tgt)]
        if not cand:
            continue

        blocks, owner = [], []
        for i in cand:  # contemporaneous term
            blocks.append(cur[:, [i]])
            owner.append((i, 0))
        for lag_i, Lm in enumerate(lagged, start=1):
            for i in cand + [j]:  # the target's own history too
                blocks.append(Lm[:, [i]])
                owner.append((i, lag_i))
        blocks.append(np.ones((rows, 1)))
        owner.append((-1, -1))

        design = np.hstack(blocks)
        y = cur[:, j]
        tss = float(((y - y.mean()) ** 2).sum())
        if tss <= 0 or design.shape[1] >= rows:
            continue
        rss_full = rss(design, y)
        if rss_full <= 0:
            continue

        for i in cand:
            own = [k for k, (src_i, _) in enumerate(owner) if src_i == i]
            if not own:
                continue
            keep = [k for k in range(design.shape[1]) if k not in own]
            partial_r2 = (rss(design[:, keep], y) - rss_full) / tss
            if partial_r2 < min_partial_r2:
                continue
            scores[(cols[i], tgt)] = float(
                np.clip(partial_r2 / scale_partial_r2, 0.0, 1.0))

            best_lag, best_gain = 0, -np.inf
            for k in own:
                keep1 = [c for c in range(design.shape[1]) if c != k]
                g = rss(design[:, keep1], y) - rss_full
                if g > best_gain:
                    best_gain, best_lag = g, owner[k][1]
            lags[(cols[i], tgt)] = best_lag

    return scores, lags


# --------------------------------------------------------------------------

@dataclass
class MethodResult:
    name: str
    scores: EdgeScores
    lags: dict[tuple[str, str], int] = field(default_factory=dict)
    weight: float = 1.0
    error: str | None = None
    seconds: float = 0.0
